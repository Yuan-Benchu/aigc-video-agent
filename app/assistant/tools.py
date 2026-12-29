"""助手手上的工具：每样工具叫什么、什么时候用、要填哪几格，和真去办的那段代码。

规矩：
- 会花钱的那一下不在这里。出图、出视频只摆出方案，等人点「开始生成」；写稿、改稿、送进工坊都不花生成的钱。
- 填错了不算事故：把哪一格不对、该怎么写告诉它，它自己改了再来。
- 每样工具回两样东西：给大模型看的结果，和给人看的一句话（页面上那一行小字）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException

from app.assistant.papers import LockedPaper, PaperError, StalePaper, apply_changes, clean, to_text
from app.assistant.paper_checks import not_his_words
from app.assistant.workshop import open_project
from app.evaluation.media import MediaReadError, read_clip
from app.intent.claude import IntentError
from app.intent.routes import judge_automatically, plan
from app.tasks.models import TaskStatus

RESULTS_SHOWN = 12  # 出过的图和视频，最多告诉大模型最近这么多件
PAPER_NAMES = {"script": "剧本", "storyboard": "分镜", "note": "文字稿"}


@dataclass(frozen=True)
class Done:
    """办完一样。text 回给大模型，label 是页面上那一行，shown 是跟着这条记录给页面的东西，picture 是要让大模型看的图。"""

    text: str
    label: str
    shown: dict = field(default_factory=dict)
    picture: Path | None = None


class ToolError(Exception):
    """这一下没办成，原因写给大模型看，它好改了再来。"""


@dataclass
class Desk:
    """这一轮办事要用到的：平台的各样东西、哪次对话、用户这句话和之前的记录、现在是哪个型号在想。"""

    state: object
    conversation_id: str
    items: list[dict]
    seen: dict[str, int] = field(default_factory=dict)  # 每份稿子，它看到的是第几次存的。人这期间又改过，就不能照着旧的写

    @property
    def said(self) -> dict:
        return next(item for item in reversed(self.items) if item["type"] == "said")

    @property
    def picture(self) -> dict | None:
        """用户最近传的那张图。不一定是这句话带来的：「用刚才那张」也算。"""
        return next((item["picture"] for item in reversed(self.items) if item["type"] == "said" and item.get("picture")), None)

    @property
    def plans(self) -> list[dict]:
        return [item["plan"] for item in self.items if item["type"] == "step" and item.get("plan")]


# ---- 要填的格子怎么写（JSON Schema） ----

def _text(about: str = "", **more) -> dict:
    return {"type": "string", **({"description": about} if about else {}), **more}


def _number(about: str = "") -> dict:
    return {"type": "number", **({"description": about} if about else {})}


def _yes(about: str) -> dict:
    return {"type": "boolean", "description": about}


def _list(item: dict, about: str = "") -> dict:
    return {"type": "array", "items": item, **({"description": about} if about else {})}


def _object(fields: dict, optional: tuple[str, ...] = (), about: str = "") -> dict:
    return {
        "type": "object", "properties": fields, "required": [name for name in fields if name not in optional], "additionalProperties": False,
        **({"description": about} if about else {}),
    }


_LINE = _object({"who": _text("谁说的。旁白写「旁白」"), "text": _text("他说出口的话，一个字一个字照念"), "manner": _text("怎么说：语气、表情、小动作，十个字以内")})
_MUST_HAVE = _list(
    _object({"said": _text("他点名要有的一样，照他的原话"), "rows": _list({"type": "integer"}, "放在第几格（第几镜），从 1 数")}),
    "用户点名要拍到、要写上的，一样一条。没点名就是空列表",
)
_KIND = _text("short_drama 短剧（有角色有情节），ad_video 广告和宣传，film 讲解、教程、记录、音乐短片", enum=["short_drama", "ad_video", "film"])
_RATIO = _text("画面比例，比如 9:16")
_PAPER_ID = _text("要整份重写哪一份，填它的编号。新写一份就不填")
_NOTE = _text("这一版是什么、改了什么，十五个字以内，比如「初稿」「换了结尾」")

_SCRIPT = {
    "paper_id": _PAPER_ID, "change_note": _NOTE, "kind": _KIND,
    "title": _text("片名，十个字以内"),
    "logline": _text("一句话把这条片子讲完，讲得出意外在哪"),
    "audience": _text("给谁看，他在什么情况下刷到，凭什么停下来看完"),
    "seconds": _number("全片多少秒"), "aspect_ratio": _RATIO,
    "style": _text("画风和调子，一句话"),
    "characters": _list(_object({
        "name": _text("名字，稿子里从头到尾用这一个叫法"), "look": _text("年纪、发型、衣着和颜色，画图的人照着画得出来"),
        "want": _text("他眼下想要的一件具体的东西"), "voice": _text("说话的样子：长短、快慢、口头禅"),
    })),
    "beats": _list(_object({
        "seconds": _number("这一格几秒"), "place": _text("在哪，白天还是夜里"),
        "picture": _text("看得见的画面和动作，按先后写"), "lines": _list(_LINE, "这一格里的台词，没有就是空列表"),
        "sound": _text("有什么声音：动作声、物件声。没有就空着"),
    }), "一格一件事，按先后排"),
    "must_have": _MUST_HAVE,
}
_STORYBOARD = {
    "paper_id": _PAPER_ID, "change_note": _NOTE,
    "script_id": _text("照哪份剧本拆的，填剧本的编号；没有剧本就填空字符串"), "kind": _KIND,
    "title": _text("片名，和剧本一样"), "seconds": _number("全片多少秒"), "aspect_ratio": _RATIO,
    "style": _text("画面风格，每一镜出图都会带上：画法、光线、色调，一句话"),
    "characters": _list(_object({
        "name": _text("名字"), "look": _text("长相、发型、衣着和颜色，写全：每一镜出图都照这一段画"),
    }), "人物，和反复出现的商品、道具"),
    "shots": _list(_object({
        "seconds": _number("这一镜几秒，2 到 8 最好用，最长 15"), "size": _text("景别", enum=["远景", "全景", "中景", "近景", "特写"]),
        "camera": _text("机位、角度、镜头怎么动"),
        "scene": _text("定格的那一刻看得到什么：谁、在哪、姿势表情、手里的东西、背景。单独拿去出图，要写全"),
        "motion": _text("从这张画面开始，谁怎么动，动到哪停"),
        "in_frame": _list({"type": "string"}, "画面里有哪几个角色，写 characters 里的名字"),
        "lines": _list(_LINE, "这一镜里说的话，照剧本一字不改"), "sound": _text("有什么声音，没有就空着"),
        "link": _text("和上一镜靠什么接上"), "beats": _list({"type": "integer"}, "拍的是剧本第几格"),
    }), "一镜一个画面，按先后排"),
    "must_have": _MUST_HAVE,
}


# ---- 技能库 ----

def _read_skill(desk: Desk, skill: str, file: str = "", part: int = 1) -> Done:
    card = desk.state.skills.read(skill, file, int(part or 1))
    more = f"\n\n（共 {card['parts']} 段，这是第 {card['part']} 段。要接着看，part 填 {card['part'] + 1}）" if card["part"] < card["parts"] else ""
    others = f"\n\n这个技能里还能读的文件：{'、'.join(card['files'])}" if not file and card["files"] else ""
    title = card["title"].split("（")[0].strip()  # 标题后面括号里多半是日期，给人看用不着
    return Done(
        f"【{card['title']}】\n{card['text']}{more}{others}", f"{'读参考卡' if file else '读技能'}：{title}",
        {"skill": {"id": card["skill"], "title": title, "library": card["library"], "file": card["file"]}},
    )


def _search_skills(desk: Desk, query: str) -> Done:
    found = desk.state.skills.search(query)
    lines = "\n".join(f"- {skill.id}（{skill.title}，{skill.library}）：{skill.about[:160]}" for skill in found)
    return Done(f"找到这几张：\n{lines}" if found else "没有对得上的，换个说法再找，或者照自己的本事写。", f"翻技能库：{query}")


# ---- 稿子 ----

def _save(desk: Desk, paper_type: str, content: dict, note: str, paper_id: str) -> Done:
    before = desk.state.papers.get(desk.conversation_id, paper_id) if paper_id else None
    if before and before["type"] != paper_type:
        raise ToolError(f"{paper_id} 是{PAPER_NAMES[before['type']]}，不是{PAPER_NAMES[paper_type]}。新写一份就别填 paper_id。")
    if paper_type == "storyboard":
        _keep_his_lines(desk, content)
    if not before:
        _no_second_copy(desk, paper_type, content)
    try:
        paper = desk.state.papers.save(desk.conversation_id, paper_type, content, by="agent", note=note, paper_id=paper_id, base=desk.seen.get(paper_id, 0))
    except StalePaper as error:
        raise ToolError("他刚刚自己动手改了这份稿子，这一下没存。先用 read_paper 看最新的，在他改过的上面接着写，别把他改的盖掉。") from error
    except LockedPaper:
        return _propose(desk, paper_type, content, note, paper_id)
    desk.seen[paper["id"]] = paper["revision"]
    facts = paper["facts"]
    size = f"{facts['rows']} {'格' if paper_type == 'script' else '镜'}，合计 {facts['seconds']:g} 秒。" if paper_type != "note" else ""
    checks = "核对出这几处：\n" + "\n".join(f"- {words}" for words in paper["checks"]) if paper["checks"] else "核对过了，没有毛病。"
    if paper_type == "note":
        checks = ""
    did = "改" if before else "写"
    return Done(
        f"存好了：{paper['id']}《{paper['title']}》第 {paper['version']} 版。{size}{checks}",
        f"{did}{PAPER_NAMES[paper_type]}《{paper['title']}》" + (f"：{note}" if before and note else ""),
        {"paper": {key: value for key, value in paper.items() if key != "content"}},
    )


def _propose(desk: Desk, paper_type: str, content: dict, note: str, paper_id: str) -> Done:
    """他亲手改过的稿子：摆出改法等他点，稿子先不动。"""
    try:
        proposal = desk.state.papers.propose(desk.conversation_id, paper_id, content, note=note, base=desk.seen.get(paper_id, 0))
    except StalePaper as error:
        raise ToolError("他刚刚又动手改了这份稿子。先用 read_paper 看最新的，再照新的写改法。") from error
    return Done(
        f"《{proposal['title']}》他亲手改过，没有存。改法已经摆给他看，上面有「同意修改」和「不改」两个按钮，他点了同意才会改。"
        "现在稿子还是他的原文：别说成已经改好了，也别接着改，用一两句话说清想改哪里、为什么，等他点。",
        f"想改{PAPER_NAMES[paper_type]}《{proposal['title']}》，等你同意", {"proposal": proposal},
    )


def _his_papers(desk: Desk, paper_type: str) -> list[dict]:
    """他亲手改过的这一种稿子。"""
    return [paper for paper in desk.state.papers.list(desk.conversation_id) if paper["type"] == paper_type and paper["locked"]]


def _no_second_copy(desk: Desk, paper_type: str, content: dict) -> None:
    """不许绕开他改过的那份，另起一份同名的重写。"""
    if same := next((paper for paper in _his_papers(desk, paper_type) if paper["title"] == content["title"]), None):
        raise ToolError(f"《{same['title']}》（{same['id']}）他亲手改过，不能另写一份同名的顶替。他要你改，就填 paper_id={same['id']}，平台会先问他；他没说要改，就用他的原文。")


def _keep_his_lines(desk: Desk, board: dict) -> None:
    """照他改过的剧本拆分镜：台词一个字不能多、不能少、不能改。"""
    script_id = board["script_id"]
    if not any(paper["id"] == script_id for paper in _his_papers(desk, "script")):
        return
    script = desk.state.papers.get(desk.conversation_id, script_id)["content"]
    if wrong := not_his_words(board["shots"], script["beats"]):
        raise ToolError("剧本是他亲手改过的，台词只能用他的原文，分镜没有存。这几处不对：\n" + "\n".join(f"- {words}" for words in wrong[:12]))


def _write_script(desk: Desk, change_note: str = "", paper_id: str = "", **content) -> Done:
    return _save(desk, "script", clean("script", content), change_note, paper_id)


def _write_storyboard(desk: Desk, change_note: str = "", paper_id: str = "", **content) -> Done:
    return _save(desk, "storyboard", clean("storyboard", content), change_note, paper_id)


def _write_note(desk: Desk, change_note: str = "", paper_id: str = "", **content) -> Done:
    return _save(desk, "note", clean("note", content), change_note, paper_id)


def _edit_paper(desk: Desk, paper_id: str, changes: list, change_note: str = "") -> Done:
    paper = desk.state.papers.get(desk.conversation_id, paper_id)
    return _save(desk, paper["type"], apply_changes(paper["type"], paper["content"], changes), change_note, paper_id)


def _read_paper(desk: Desk, paper_id: str, version: int = 0) -> Done:
    paper = desk.state.papers.get(desk.conversation_id, paper_id, int(version or 0))
    if not version:
        desk.seen[paper_id] = paper["revision"]
    return Done(f"{paper['id']}《{paper['title']}》第 {paper['version']} 版：\n{to_text(paper['type'], paper['content'])}", f"翻看《{paper['title']}》第 {paper['version']} 版")


def _open_workshop(desk: Desk, paper_id: str) -> Done:
    project = open_project(desk.state, desk.conversation_id, paper_id, picture_file(desk))
    return Done(
        f"《{project['title']}》已经在分镜工坊里了，{len(project['shots'])} 镜。接下来他在那边先定主角的样子，再一镜一镜出图、挑图、出视频，每一步花多少钱点之前都看得到。",
        f"送进分镜工坊：《{project['title']}》", {"project": {"id": project["id"], "title": project["title"], "shots": len(project["shots"])}},
    )


def picture_file(desk: Desk) -> tuple[bytes, str] | None:
    """用户最近传的那张图：（内容，后缀）。没传过、文件不在了，回 None。"""
    if not desk.picture:
        return None
    try:
        path = desk.state.conversations.picture(desk.conversation_id, desk.picture["file"])
    except KeyError:
        return None
    return path.read_bytes(), path.suffix.lstrip(".")


# ---- 出图、出一段视频 ----

_GENERATION = {
    "kind": _text("poster_image 要写上指定的字的图，image 别的一张图，video_clip 一段从头到尾一个画面的视频", enum=["poster_image", "image", "video_clip"]),
    "request": _text(
        "把他要的整个写成一段话，连同前面聊定的：做的是什么、给谁家的什么做的、画面里每一样细节，要写在图上的字放进引号、一个字不改；"
        "他说过的画风、横竖比例、几秒、要用或不要用哪个型号，也写进来。后面挑型号、写提示词的人只看得到这一段。他没说的，不替他编"
    ),
    "uses_picture": _yes("要不要拿他传的那张图来做"),
    "start_now": _yes("他明说了「直接生成」「不用问我」才填 true"),
}


def _prepare_generation(desk: Desk, kind: str, request: str, uses_picture: bool = False, start_now: bool = False) -> Done:
    """贴标签、挑型号、写提示词，走的是考过很多遍的那几步（intent/routes.py）。要办哪件事由助手定，不再猜一遍。"""
    if not request.strip():
        raise ToolError("request 是空的：把他要什么写全。")
    attachments = 1 if desk.picture else 0
    judged, brain, note = judge_automatically(desk.state, request, [], attachments, corrected=kind)
    made = plan(desk.state, desk.said["text"], {
        **judged, "intent": kind, "brief": judged["brief"] or request, "uses_reference_image": bool(uses_picture), "question": "",
        "follows": desk.plans[-1]["plan_id"] if desk.plans else "", "picked": False,
    }, attachments, note=note, brain=brain)
    route = made["route"]
    if made["intent"] == "clarify":  # 他不要的型号排除完，一个都不剩
        raise ToolError(route["say"])
    model = route.get("model") or {}
    notes = [*route.get("adjustments", []), made["note"], "他还没传图，请他点输入框左边的图片按钮传上来。" if route.get("needs_upload") else ""]
    return Done(
        f"方案摆出来了，他点「开始生成」才会出。型号：{model.get('label', '现在没有能用的，要他先在 .env 里填生图或生视频的密钥、重开平台，才点得了开始')}。{model.get('headline', '')}\n提示词：{route['prompt']}\n{''.join(note for note in notes if note)}",
        f"准备{made['label'].removesuffix('生成')}的方案",
        {"plan": {**made, "start_now": bool(start_now), "picture": desk.picture if uses_picture else None}},
    )


def results_of(state, conversation_id: str, items: list[dict]) -> list[dict]:
    """这次对话里点出来的图和视频，按先后编号：[{"id": "r1", "what", "task"}]。方案里直接点的、送进工坊以后一镜镜出的都算。"""
    plans = {item["plan"]["plan_id"]: item["plan"] for item in items if item["type"] == "step" and item.get("plan")}
    made = [(task, plans[task.plan_id]["label"].removesuffix("生成")) for task in state.task_store.list_from_plans() if task.plan_id in plans]
    for project in state.storyboard_workflow.list_projects():
        if (project.get("paper") or {}).get("conversation") != conversation_id:
            continue
        tasks = state.storyboard_workflow.tasks_of(project)
        for shot in project["shots"]:
            made += [(tasks[one], f"《{project['title']}》第 {shot['index']} 镜的{what}") for what, ids in (("图", shot["candidates"]), ("视频", shot["videos"])) for one in ids if one in tasks]
    made.sort(key=lambda pair: pair[0].created_at)
    return [{"id": f"r{number}", "what": what, "task": task} for number, (task, what) in enumerate(made, start=1)][-RESULTS_SHOWN:]


def _look_at_result(desk: Desk, result_id: str) -> Done:
    found = next((result for result in results_of(desk.state, desk.conversation_id, desk.items) if result["id"] == result_id), None)
    if found is None:
        raise ToolError(f"没有 {result_id} 这一件，编号写在 <results> 里。")
    task = found["task"]
    if task.status is not TaskStatus.SUCCEEDED or not task.result_path:
        raise ToolError(f"{found['what']}还没出好，或者没出成，看不了。")
    try:
        clip = read_clip(Path(task.result_path), max_frames=4)
    except MediaReadError as error:
        raise ToolError(f"这个文件打不开：{error}") from error
    path = _four_frames(desk, clip.frames) if clip.is_video else Path(task.result_path)
    seen = "这是从头到尾抽的四格，先左右后上下" if clip.is_video else "这是那张图"
    return Done(f"{seen}。当时的提示词：{task.prompt}", f"看{found['what']}", picture=path)


def _four_frames(desk: Desk, frames: tuple[np.ndarray, ...]) -> Path:
    """视频不能直接给大模型看，抽四格拼成一张。"""
    four = [frames[min(index, len(frames) - 1)] for index in range(4)]
    sheet = np.vstack([np.hstack(four[:2]), np.hstack(four[2:])])
    content = cv2.imencode(".jpg", sheet)[1].tobytes()
    return desk.state.conversations.picture(desk.conversation_id, desk.state.conversations.keep_picture(desk.conversation_id, content, "jpg"))


# ---- 别的 ----

_PAGES = {"recut": "改现成的片子", "evaluate": "评测中心"}


def _open_page(desk: Desk, page: str) -> Done:
    if page not in _PAGES:
        raise ToolError(f"只能打开这几页：{'、'.join(_PAGES)}")
    return Done(f"已经替他打开「{_PAGES[page]}」。", f"打开「{_PAGES[page]}」", {"page": page})


def _remember(desk: Desk, text: str) -> Done:
    kept = desk.state.memory.add(text)
    return Done(f"记下了，第 {kept['id']} 条。以后每次对话都会带上。", f"记住了：{kept['text']}", {"remembered": kept["text"]})


def _forget(desk: Desk, number: int) -> Done:
    try:
        gone = desk.state.memory.remove(int(number))
    except KeyError as error:
        raise ToolError("没有这一条，编号写在 <remembered> 里。") from error
    return Done("忘掉了。", f"忘掉了：{gone['text']}")


@dataclass(frozen=True)
class Tool:
    name: str
    doing: str  # 正在办的时候，页面上写什么
    about: str  # 写给大模型：什么时候用
    shape: dict
    run: Callable[..., Done]


TOOLS: tuple[Tool, ...] = (
    Tool("read_skill", "读技能", "读技能库里的一张卡。file 空着读它的正文；正文里提到的 references/某某.md，把这个路径填进 file 就能读那一张。",
         _object({"skill": _text("技能的编号"), "file": _text("要读的参考卡，读正文就空着"), "part": {"type": "integer", "description": "太长的卡分成几段，读第几段"}}, ("file", "part")), _read_skill),
    Tool("search_skills", "翻技能库", "上面列的卡没有对得上的，到大库里找。一次说一件事，写两三个最要紧的词。中文没搜到像样的，换英文再搜：很多卡是英文写的。", _object({"query": _text("找什么手艺")}), _search_skills),
    Tool("write_script", "写剧本", "把剧本写进稿纸，用户马上看得到。新写一份，或者整份重写；只改几处用 edit_paper。", _object(_SCRIPT, ("paper_id",)), _write_script),
    Tool("write_storyboard", "写分镜", "把分镜写进稿纸。新写一份，或者整份重写；只改几处用 edit_paper。", _object(_STORYBOARD, ("paper_id",)), _write_storyboard),
    Tool("write_note", "写稿子", "把别的长文字存成稿子：选题单、分集大纲、人物小传、旁白稿。",
         _object({"paper_id": _PAPER_ID, "change_note": _NOTE, "title": _text("稿子叫什么"), "text": _text("正文，用 Markdown")}, ("paper_id",)), _write_note),
    Tool("edit_paper", "改稿子", "只改稿子里的几处，没提到的一个字都不动。行号都按改之前的算。", _object({
        "paper_id": _text("改哪一份"), "change_note": _NOTE,
        "changes": _list({"type": "object", "properties": {
            "op": _text("replace 改这一行里写到的几格；insert 在 after 那一行后面插一行，0 是插在最前面；delete 删掉这一行；set 改表头（片名、总秒数、人物表这些）", enum=["replace", "insert", "delete", "set"]),
            "row": {"type": "integer", "description": "第几格、第几镜。replace 和 delete 要填"},
            "after": {"type": "integer", "description": "insert 要填"},
            "value": {"type": "object", "description": "格子的名字和写剧本、写分镜时一样。replace 只写要换的那几格，比如只写 lines；insert 要写完整的一行；文字稿用 set 换 title 或 text"},
        }, "required": ["op"]}),
    }), _edit_paper),
    Tool("read_paper", "翻稿子", "看一份稿子的全文，或者它以前的某一版。现在这一版如果就在 <papers> 里，不用再读。",
         _object({"paper_id": _text("哪一份"), "version": {"type": "integer", "description": "第几版，不填是最新的"}}, ("version",)), _read_paper),
    Tool("prepare_generation", "准备方案", "要一张图、一张海报、或者一段只有一个画面的视频时，摆出方案：平台挑好型号和参数，把 brief 写成提示词，标好价钱。他想改哪里，把改完以后的全部要求写进去，再摆一次。", _object(_GENERATION), _prepare_generation),
    Tool("look_at_result", "看出来的图", "亲眼看一件出好的图或视频，说得出哪里对、哪里不对。", _object({"result_id": _text("<results> 里的编号，比如 r1")}), _look_at_result),
    Tool("open_workshop", "送进分镜工坊", "分镜定稿了，送进分镜工坊开拍：在那里一镜一镜出图、挑图、出视频。他说可以了、要开拍了再用。", _object({"paper_id": _text("哪一份分镜")}), _open_workshop),
    Tool("open_page", "打开页面", "替他打开平台里的另一页：recut 是把一条现成的片子换掉其中一段，evaluate 是看成绩、给作品打分。", _object({"page": _text(enum=list(_PAGES))}), _open_page),
    Tool("remember", "记下来", "记住他的一个长期习惯，以后每次对话都带上。只记他说过「以后都」「我一般」这类的，不记只管这一条片子的要求。", _object({"text": _text("一句话，写成照着就能办的样子")}), _remember),
    Tool("forget", "忘掉", "他说以前记的某一条不要了。", _object({"number": {"type": "integer", "description": "<remembered> 里的编号"}}), _forget),
)
BY_NAME = {tool.name: tool for tool in TOOLS}


def tool_specs() -> list[dict]:
    """交给大模型的那份清单。"""
    return [{"name": tool.name, "description": tool.about, "input_schema": tool.shape} for tool in TOOLS]


def use(desk: Desk, name: str, given: dict | None) -> Done:
    """用一样工具。没办成抛 ToolError，原因写给大模型看。"""
    tool = BY_NAME.get(name)
    if tool is None:
        raise ToolError(f"没有 {name} 这样工具")
    if given is None:
        raise ToolError("填的内容读不出来，多半是引号没配对。重新填一遍。")
    known = {key: value for key, value in given.items() if key in tool.shape["properties"]}
    if missing := [key for key in tool.shape["required"] if key not in known]:
        raise ToolError(f"还缺这几格：{'、'.join(missing)}")
    try:
        return tool.run(desk, **known)
    except KeyError as error:  # 技能库说得清是怎么回事；别处的只有一个编号
        said = str(error.args[0])
        raise ToolError(said if said.endswith("。") else f"没有「{said}」，看看编号写对没有。") from error
    except (PaperError, IntentError, ValueError, TypeError) as error:
        raise ToolError(str(error)) from error
    except HTTPException as error:
        raise ToolError(str(error.detail)) from error
