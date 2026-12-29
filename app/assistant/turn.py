"""一轮对话怎么跑：用户说一句，助手想一步、做一步、看结果，再想下一步，直到把话说完。

先后不写死在代码里：要不要读技能卡、先写剧本还是先问一句、核对出毛病改不改，都由大模型看着结果自己定。
代码管三件事：把该让它看到的摆好，替它跑工具，每办完一样就记下来。

摆给它看的有三层：
- 以前的几轮，照原来的先后。读过的技能卡只留个名字，几千字的正文不必每一轮都带着。
- 现在的样子，跟着这句话一起交：稿子的最新版、他自己动手改了哪儿、出好的图、他正对着哪一处说、记住的习惯。
  稿子不靠它从以前的话里拼：改过几轮、人又动过手以后，拼出来的多半是错的。
- 这一轮已经做了什么。平台写到一半关掉，回来从这里接着，读过的不用再读。
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from itertools import takewhile

from app.assistant.minds import ClaudeMind, GPTMind, Step, can_open, minds_for
from app.assistant.papers import to_text, what_changed
from app.assistant.prompt import system_prompt
from app.assistant.tools import BY_NAME, PAPER_NAMES, Desk, ToolError, results_of, tool_specs, use
from app.intent.brains import reasons_of
from app.intent.claude import IntentError
from app.intent.routes import plan_for
from app.intent.scoring import cost_usd
from app.providers.openai_images import YUAN_PER_USD
from app.tasks.models import TaskStatus

logger = logging.getLogger("aigc")
MAX_STEPS = 16  # 一轮最多想这么多步。平常两到六步，到这个数多半是在原地打转
PAPERS_IN_FULL = 3  # 稿子最多摆几份全文，别的只写名字，要看它自己去翻
MAX_CHOICES = 4
CHOICES = re.compile(r"<choices>(.*?)(?:</choices>|$)", re.DOTALL)
CHOICES_TAG = "<choices>"
RESULT_WORDS = {TaskStatus.SUCCEEDED: "出好了", TaskStatus.FAILED: "没出成", TaskStatus.TIMEOUT: "太久没出来", TaskStatus.SUBMIT_UNKNOWN: "不知道交没交成"}
LONG_READS = ("read_skill", "read_paper")
LOCK = ' locked="他亲手改过，要改得他点同意"'
PUT_AWAY = "（读过了，正文已经收起来。还要用，就再读一遍。）"
OLD_DRAFT_CHARS = 60000  # 以前几轮写过的稿子，最多原样带这么多字。最新版反正每次都摆着，不能聊得越久背得越重


class Stopped(Exception):
    """用户点了停。"""


def split_choices(text: str) -> tuple[str, list[str]]:
    """「话<choices>甲|乙</choices>」→（话，[甲, 乙]）。还没写完的半个标签也收起来，不让人看到。"""
    found = CHOICES.search(text)
    choices = [choice for part in found[1].split("|") if (choice := part.strip())][:MAX_CHOICES] if found else []
    said = CHOICES.sub("", text)
    opened = said.rfind("<")
    if opened >= 0 and CHOICES_TAG.startswith(said[opened:]):
        said = said[:opened]
    return said.strip(), choices if len(choices) > 1 else []


# ---- 摆给大模型看的 ----

def turns_of(items: list[dict], picture_path=lambda picture: None) -> tuple[list[dict], int]:
    """记录 → 一条条的话。回（全部，其中前几条是以前的轮次）。最后一轮读过的正文留着，以前的只留名字。"""
    latest = max(index for index, item in enumerate(items) if item["type"] == "said")
    turns: list[dict] = []
    events: list[str] = []  # 两句话之间发生的事，跟着下一句一起说
    newest, group = None, None
    for index, item in enumerate(items):
        kind = item["type"]
        if kind == "said":
            path = picture_path(item["picture"]) if item.get("picture") else None
            turns.append({"role": "user", "text": "\n".join([*(f"<event>{event}</event>" for event in events), item["text"]]), "pictures": [path] if path else []})
            newest, events, group = turns[-1], [], None
        elif kind in ("note", "step"):
            if group != item["_round"]:
                group = item["_round"]
                turns += [{"role": "assistant", "text": "", "calls": []}, {"role": "tools", "results": []}]
            asked, answered = turns[-2:]
            if kind == "note":
                asked["text"] = item["text"]
                continue
            put_away = index < latest and item["tool"] in LONG_READS and item["ok"]
            asked["calls"].append(dict(item["_call"]))
            answered["results"].append({"id": item["_call"]["id"], "text": PUT_AWAY if put_away else item["_result"], "error": not item["ok"], "picture": None})
        elif kind == "reply":
            turns.append({"role": "assistant", "text": item["_said"], "calls": []})
        elif kind == "problem" and index < latest:
            events.append(f"上一句没办成：{item['text']}")
        elif kind == "dropped":
            if item.get("text"):
                turns.append({"role": "assistant", "text": item["text"], "calls": []})
            events.append("上一句办到一半，他点了停")
        elif kind == "plan":  # 早先存下的对话，平台当时回的是一份方案
            turns.append({"role": "assistant", "text": item["plan"].get("memo") or "摆了一份方案。", "calls": []})
        elif kind == "submitted":
            events.append("他照方案点了开始生成")
        elif kind == "decided":
            events.append(f"他{'同意了' if item['agreed'] else '没同意'}你对《{item['title']}》的改法，稿子{'已经照着改好' if item['agreed'] else '一个字没动'}")
    turns = [turn for turn in turns if turn["role"] != "tools" or turn["results"]]  # 说了半句就被叫停的，没有结果可摆
    before = next(index for index, turn in enumerate(turns) if turn is newest)
    _put_away_old_drafts(turns[:before])
    return turns, before


def _put_away_old_drafts(turns: list[dict]) -> None:
    """从近到远，带满了就只留名字。"""
    room = OLD_DRAFT_CHARS
    for turn in reversed(turns):
        for call in turn.get("calls", []):
            room -= len(json.dumps(call["input"], ensure_ascii=False))
            if room < 0:
                call["input"] = {key: call["input"][key] for key in ("paper_id", "title", "change_note") if key in call["input"]}


def _papers_now(state, conversation_id: str, said: dict) -> str:
    """现在的稿子。他正对着说的、最近动过的剧本和分镜写全文，别的只写名字。"""
    listed = state.papers.list(conversation_id)
    if not listed:
        return ""
    pointed = (said.get("quote") or {}).get("paper") or (said.get("view") or {}).get("paper")
    in_order = sorted(listed, key=lambda paper: paper["id"] != pointed)  # 排序是稳的：指着的那份提到最前，别的还照最近动过的排
    in_full: list[str] = []
    for paper in in_order:
        same_type = sum(paper_id.startswith(paper["type"]) for paper_id in in_full)
        if len(in_full) < PAPERS_IN_FULL and (same_type == 0 or paper["id"] == pointed):
            in_full.append(paper["id"])
    parts = []
    for paper in listed:
        versions = "；".join(f"{one['n']} {one['note'] or '没写'}{'（他自己改的）' if one['by'] == 'user' else ''}" for one in paper["versions"])
        head = f'<paper id="{paper["id"]}" type="{PAPER_NAMES[paper["type"]]}" title="{paper["title"]}" version="{paper["version"]}" versions="{versions}"{LOCK if paper["locked"] else ""}>'
        if paper["id"] in in_full:
            content = state.papers.get(conversation_id, paper["id"])["content"]
            parts.append(f"{head}\n{to_text(paper['type'], content)}\n</paper>")
        else:
            parts.append(f"{head}（没写全文，要看用 read_paper）</paper>")
    return "<papers>\n" + "\n".join(parts) + "\n</papers>"


def _hand_edits(state, conversation_id: str, items: list[dict]) -> list[str]:
    """从他上一句话到现在，他自己动手改了稿子的哪几处。"""
    last_said = next((item["at"] for item in reversed(items[:-1]) if item["type"] == "said"), 0.0)
    edits = []
    for paper in state.papers.list(conversation_id):
        since_agent = list(takewhile(lambda version: version["by"] == "user", reversed(paper["versions"])))  # 助手最后写的那版以后，他接着改的
        mine = [version["n"] for version in reversed(since_agent) if version["at"] > last_said]
        if not mine or mine[0] == 1:
            continue
        before = state.papers.get(conversation_id, paper["id"], mine[0] - 1)
        now = state.papers.get(conversation_id, paper["id"])
        if words := what_changed(paper["type"], before["content"], now["content"]):
            edits.append(f"《{paper['title']}》（{paper['id']}）：{words}")
    return edits


def _results_now(state, conversation_id: str, items: list[dict]) -> str:
    lines = []
    for result in results_of(state, conversation_id, items):
        task = result["task"]
        words = RESULT_WORDS.get(task.status, "还在出")
        lines.append(f"{result['id']} {result['what']}：{words}{f'，{task.error_message}' if task.error_message and words != '出好了' else ''}")
    return "<results>\n" + "\n".join(lines) + "\n</results>" if lines else ""


def _looking_at(state, conversation_id: str, said: dict) -> str:
    quote, view = said.get("quote") or {}, said.get("view") or {}
    try:
        if quote.get("paper"):
            paper = state.papers.get(conversation_id, quote["paper"])
            unit = "镜" if paper["type"] == "storyboard" else "格"
            where = f"《{paper['title']}》（{paper['id']}）" + (f"第 {quote['row']} {unit}" if quote.get("row") else "")
            return f"<looking_at>这句话是对着{where}说的</looking_at>"
    except KeyError:
        return ""
    if view.get("tab") == "storyboard" and view.get("project"):
        project = next((one for one in state.storyboard_workflow.list_projects() if one["id"] == view["project"]), None)
        return f"<looking_at>他正在分镜工坊里看《{project['title']}》</looking_at>" if project else ""
    return ""


def now_of(state, conversation_id: str, items: list[dict]) -> str:
    """跟着用户这句话一起交的「现在的样子」。"""
    said = items[-1]
    remembered = "\n".join(f"{item['id']}. {item['text']}" for item in state.memory.list())
    edits = _hand_edits(state, conversation_id, items)
    parts = [
        f"<remembered>\n{remembered}\n</remembered>" if remembered else "",
        _papers_now(state, conversation_id, said),
        "<hand_edits>他自己动手改了稿子，改完的样子已经在上面：\n" + "\n".join(edits) + "\n</hand_edits>" if edits else "",
        _results_now(state, conversation_id, items),
        _looking_at(state, conversation_id, said),
    ]
    return "\n".join(part for part in parts if part)


# ---- 跑起来 ----

def _think(minds: list[ClaudeMind | GPTMind], system: str, turns: list[dict], before: int, job) -> tuple[Step, list, list[str]]:
    """走一步。前一家没成，换后一家接着办；只有一家的，再给它一次机会。回（这一步，接下来用哪几家，没成的原因）。"""
    problems: list[str] = []
    for number, mind in enumerate(minds if len(minds) > 1 else minds * 2):
        job.show(text="", status="", thought="", tool="", written="")
        try:
            return mind.step(system, tool_specs(), turns, job.show, keep=before), minds[number:] or minds, problems
        except IntentError as error:
            problems.append(str(error))
    raise IntentError(reasons_of(list(dict.fromkeys(problems))))


def run_turn(state, conversation_id: str, job) -> None:
    """把用户最后那句话办完。每办完一样就存一条（job.record），记不进去就是不用办了。"""
    started = time.perf_counter()
    items = job.items()
    latest = max(index for index, item in enumerate(items) if item["type"] == "said")
    said = items[latest]
    minds = minds_for(state, said.get("who", "auto"))
    if not minds:
        return _without_a_mind(state, said, job)

    def picture_path(picture: dict):
        try:
            path = state.conversations.picture(conversation_id, picture["file"])
        except KeyError:
            return None
        return path if can_open(path.read_bytes()) else None

    turns, before = turns_of(items, picture_path)
    if now := now_of(state, conversation_id, items[: latest + 1]):
        turns[before]["text"] = f"{now}\n\n{turns[before]['text']}"
    if turns[-1]["role"] == "assistant":  # 上次断在「说了半句、还没动手」：最后一句得是用户的，接口才肯接着写
        turns.append({"role": "user", "text": "（平台刚才断了一下，接着办。）", "pictures": []})
    system = system_prompt(state.skills)
    desk = Desk(state, conversation_id, items, {paper["id"]: paper["revision"] for paper in state.papers.list(conversation_id)})
    usages, problems = [], []
    first = max((item["_round"] for item in items[latest:] if "_round" in item), default=0) + 1
    for number in range(first, first + MAX_STEPS):
        step, minds, failed = _think(minds, system, turns, before, job)
        problems += failed
        usages.append((step.model, step.usage))
        if not step.calls:
            text, choices = split_choices(step.text)
            job.record(
                "reply", text=text or "好了。", choices=choices, model=step.model, seconds=round(time.perf_counter() - started, 1), yuan=_yuan(usages),
                aside=f"{reasons_of(list(dict.fromkeys(problems)))}这次由 {minds[0].name} 接着办的。" if problems else "", _said=step.text or "好了。",
            )
            return
        if step.text and not job.record("note", text=split_choices(step.text)[0], _round=number):
            return
        results = []
        for call in step.calls:
            result = _use(desk, call, number, job)
            if result is None:
                return
            results.append(result)
        desk.items = job.items()
        turns += [
            {"role": "assistant", "text": step.text, "calls": [{"id": call.id, "name": call.name, "input": call.input or {}} for call in step.calls], "raw": step.raw},
            {"role": "tools", "results": results},
        ]
    job.record("problem", text="想了好多步还没办完，先停在这里。换个说法，或者一次只说一件事再试。")


def _use(desk: Desk, call, number: int, job) -> dict | None:
    """用一样工具，记一条。回交给大模型的结果；记不进去（人点了停、对话删了）回 None。"""
    tool = BY_NAME.get(call.name)
    job.show(tool=call.name)
    started = time.perf_counter()
    try:
        done = use(desk, call.name, call.input)
        text, label, shown, picture, ok = done.text, done.label, done.shown, done.picture, True
    except ToolError as error:
        text, label, shown, picture, ok = str(error), f"{tool.doing if tool else call.name}：没成，重来", {}, None, False
    except Exception:  # 后台跑的，出错要让它知道、让人看得到，不能停在半路
        logger.exception("用工具 %s 时出了没想到的错", call.name)
        text, label, shown, picture, ok = "平台自己出了错，这一下没办成。换个办法，或者告诉用户。", f"{tool.doing if tool else call.name}：平台出了错", {}, None, False
    kept = job.record(
        "step", tool=call.name, label=label, ok=ok, seconds=round(time.perf_counter() - started, 1), **shown,
        _round=number, _call={"id": call.id, "name": call.name, "input": call.input or {}}, _result=text,
    )
    return {"id": call.id, "text": text, "error": not ok, "picture": picture} if kept else None


def _yuan(usages: list[tuple[str, dict]]) -> float | None:
    """这一轮花了多少元。有型号不在价目表里就不说，不瞎估。"""
    costs = [cost_usd(model, usage) for model, usage in usages]
    return None if None in costs else round(sum(costs) * YUAN_PER_USD, 3)


def _without_a_mind(state, said: dict, job) -> None:
    """一把密钥都没填：聊不了天，写不了稿。要一张图、一段视频的，还能照关键词猜一次，把表单填好，写明是猜的。"""
    note = "还没接上大模型，聊天和写稿都用不了。在 .env 里填 DEEPSEEK_API_KEY、ANTHROPIC_API_KEY 或 OPENAI_API_KEY，重开平台就好。"
    guessed = plan_for(state, said["text"], "auto", [], 1 if said.get("picture") else 0)
    if guessed["route"].get("tab") == "tasks":
        job.record("step", tool="prepare_generation", label=f"按关键词猜的：{guessed['label']}", ok=True, seconds=0.0,
                   plan={**guessed, "start_now": False, "picture": said.get("picture")}, _round=1,
                   _call={"id": f"guess-{uuid.uuid4().hex}", "name": "prepare_generation", "input": {}}, _result="按关键词猜了一次，方案摆出来了。")
    job.record("reply", text=note, choices=[], model="", seconds=0.0, yuan=0.0, aside="", _said=note)
