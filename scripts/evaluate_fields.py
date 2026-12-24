"""判断那一步除了「哪一类」，还要填九格：用没用自己的图、秒数、镜头数、比例、画风、画风是不是用户说的、用途、需求、合起来的内容。
evaluate_intent.py 只考「哪一类」，这里考格子填得对不对。

    python scripts/evaluate_fields.py --paper blind        盲出的卷，几家每一格各对几句（不调接口）
    python scripts/evaluate_fields.py --paper practice     练习卷，「格子用谁的」是看它定的（不调接口）
    python scripts/evaluate_fields.py --paper flows        连着聊的卷：改了几次以后，类别、格子、内容还对不对（不调接口）
    python scripts/evaluate_fields.py --ask blind --model claude-opus-5-5    让一个型号把整份卷答一遍，格子全留下（收费，答过的不重问）
    python scripts/evaluate_fields.py --recheck gpt-6.1-terra    盲卷上几家不一样的格子，请没参加考试的型号当裁判再定一遍（收费）
    python scripts/evaluate_fields.py --recheck-table    标准答案换几种定法（一处都不放宽、换裁判来定），成绩变不变（不调接口）

标准答案在 docs/intent/fields/key.json，每一格写着哪几种填法算对、有争议的凭什么：
- 盲卷的 60 句：看任何一家的答案之前先标好。几家不一样的，再把填法打乱、不写是谁填的，逐条对着原话定。
  看完才放宽的那几格，first 里留着原来怎么标的。
- 练习卷：三家一致的直接算对，key.json 里只有不一致的格子。
只看三家类别都判对的句子：类别错了，格子没法单独说对错。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.benchmark.score import luck
from app.config import PROJECT_ROOT, load_settings
from app.intent.brains import RELAY, Brain, ask_json
from app.intent.catalog import FILM_IDS, GENERATING_IDS
from app.intent.claude import FIELD_RULES, IntentError, build_client
from app.intent.gpt import GPTClient
from app.intent.market import model_names
from app.intent.routes import recognize
from app.intent.tags import NEEDS, STYLES, USES, describe
from scripts.evaluate_intent import CELLS, PAPERS, PARALLEL_CALLS, RESULTS_DIR, SAID, read_rows

FIELDS_DIR = PROJECT_ROOT / "docs" / "intent" / "fields"
HAIKU, LUNA, OPUS = MODELS = ("claude-haiku-5-5", "gpt-6-luna", "claude-opus-5-5")
WHOLE = "whole"  # 九格全对
# 这三格是大模型替用户推荐、归类的，说得通的不止一种：标准答案里没写到，但两位裁判都说行的，也算对。
# 标准答案是大模型接手之前标的，里面有几条是当时写死的规矩（宠物一律毛茸茸、成片一律时长长）。其余几格照抄用户的话，只认标准答案
RECOMMENDED = ("style", "use", "needs")
UNUSED_NEEDS = frozenset({"multi_shot", "long"})  # 成片一镜一镜单独出，选型号时用不到这两样，贴不贴都不算错
LABELS = {
    "uses_reference_image": "用没用自己的图", "duration_seconds": "秒数", "shot_count": "镜头数", "aspect_ratio": "比例",
    "style": "画风", "style_stated": "画风是不是用户说的", "use": "用途", "needs": "需求", "brief": "内容（一样没丢）", WHOLE: "九格全对",
}


def client_of(model: str):
    settings = load_settings()
    if model.startswith("claude"):
        return build_client(settings.anthropic_api_key, settings.intent_base_url)
    return GPTClient(settings.openai_api_key)


def ask_all(paper: str, model: str) -> int:
    """让一个型号答完整份卷，格子全留下。中途断了接着来，不重复收钱。"""
    method, client = "claude" if model.startswith("claude") else "gpt", client_of(model)
    path = FIELDS_DIR / f"{model}+{paper}.jsonl"
    done = {row["id"] for row in read_rows(path)}
    lock = threading.Lock()

    def ask(case: dict) -> None:
        try:
            result = recognize(case["text"], method, client, model, case.get("history"), case.get("attachments", 0))
        except IntentError as error:
            print(f"{case['id']} 没答上：{error}", file=sys.stderr)
            return
        row = {"id": case["id"], "expected": case["expected"], **{key: result[key] for key in (*SAID, "model", "usage", "seconds")}}
        with lock, path.open("a", encoding="utf-8") as file:  # 答完一题存一题
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    cases = json.loads(PAPERS[paper].read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=PARALLEL_CALLS) as pool:
        list(pool.map(ask, [case for case in cases if case["id"] not in done]))
    return len(read_rows(path))


def sheets(paper: str) -> dict[str, dict[str, dict]]:
    """{谁: {题号: 它填的整份}}。盲卷和连着聊的卷上，便宜的两家不另外考：接力那一次里它们各自的原答案都留着。"""
    if paper == "practice":
        return {model: {row["id"]: row for part in ("single", "holdout") for row in read_rows(FIELDS_DIR / f"{model}+{part}.jsonl")} for model in MODELS}
    relay = {row["id"]: {**row, "intent": row["predicted"]} for row in read_rows(RESULTS_DIR / f"{RELAY}+{paper}.jsonl")}
    quick = {model: {} for model in (HAIKU, LUNA)}
    for key, row in relay.items():
        for call in row["calls"]:
            if call["model"] in quick:
                quick[call["model"]][key] = {**call, "expected": row["expected"]}
    return {**quick, OPUS: {row["id"]: row for row in read_rows(FIELDS_DIR / f"{OPUS}+{paper}.jsonl")}, RELAY: relay}


def is_right(rule: dict | None, cell: str, value, film: bool = False) -> bool:
    """这一格填得对不对。rule 是标准答案里这一格的写法，没有就是三家一致。film 是这句话要的是不是成片。"""
    if rule is None:
        return True
    if cell == "needs":  # 该贴的都贴了，也没贴多余的。may 是贴不贴都说得通的
        must, may = set(rule["must"]) - UNUSED_NEEDS if film else set(rule["must"]), {*rule["may"], *(UNUSED_NEEDS if film else ())}
        return must <= set(value) <= must | may
    if cell == "brief":  # 每一样内容都还在。一样有几种说法的，有一种就算
        text = "".join(value.split()).lower()
        return all(any("".join(word.split()).lower() in text for word in words) for words in rule["keep"])
    return value in rule["ok"]


def shared_sentences(said: dict[str, dict[str, dict]]) -> list[str]:
    """会出图出视频、三家类别又都判对的句子。"""
    return [
        id for id, row in said[OPUS].items()
        if row["expected"] in GENERATING_IDS and all(said[model][id]["intent"] == row["expected"] for model in MODELS)
    ]


def mark(paper: str, judge=None) -> dict[str, dict[str, dict[str, bool]]]:
    """{谁: {题号: {格子: 对不对}}}。judge（题号，格子，填的值）→ 对不对，平时照 key.json。"""
    key = json.loads((FIELDS_DIR / "key.json").read_text(encoding="utf-8"))[paper]
    both = [by_referee(path, disputed(), silent=False) for path in sorted(FIELDS_DIR.glob("recheck.*.jsonl"))] if paper == "blind" and judge is None else []
    films = films_of(paper)
    judge = judge or (lambda id, cell, value: is_right(key.get(id, {}).get(cell), cell, value, id in films)
                      or (cell in RECOMMENDED and bool(both) and all(accepts(id, cell, value) for accepts in both)))
    said = sheets(paper)
    shared, marks = shared_sentences(said), {}
    for who, answers in said.items():
        marks[who] = {id: {cell: judge(id, cell, answers[id][cell]) for cell in CELLS} for id in shared}
        for cells in marks[who].values():
            cells[WHOLE] = all(cells.values())
    return marks


def versus(before: dict, after: dict, cell: str) -> dict:
    """同一批句子两种做法比一格：多对几句、少对几句、像不像运气。"""
    gained = sum(after[id][cell] and not before[id][cell] for id in before)
    lost = sum(before[id][cell] and not after[id][cell] for id in before)
    return {"gained": gained, "lost": lost, "luck": luck(gained, lost)}


def summary(paper: str) -> dict:
    marks = mark(paper)
    pair = (OPUS, RELAY) if RELAY in marks else (LUNA, HAIKU)
    return {
        "sentences": len(marks[OPUS]),
        "right": {cell: {who: sum(cells[cell] for cells in rows.values()) for who, rows in marks.items()} for cell in LABELS},
        "versus": {"before": pair[0], "after": pair[1], **{cell: versus(marks[pair[0]], marks[pair[1]], cell) for cell in LABELS}},
        "wrong": {who: {id: [cell for cell in CELLS if not cells[cell]] for id, cells in rows.items() if not cells[WHOLE]} for who, rows in marks.items()},
    }


def flows() -> dict[str, dict[str, bool]]:
    """{谁: {题号: 对不对}}。连着聊的卷，答案写在题里：类别对、写明的格子都对、该留的内容都在、改掉的旧内容没带过来，才算对。"""
    marks = {}
    for who, answers in sheets("flows").items():
        marks[who] = {}
        for case in json.loads(PAPERS["flows"].read_text(encoding="utf-8")):
            said = answers[case["id"]]
            marks[who][case["id"]] = (
                said["intent"] == case["expected"]
                and all(said[cell] in fine for cell, fine in case["cells"].items())
                and is_right({"keep": case["keep"]}, "brief", said["brief"])
                and not any(old in said["brief"] for old in case.get("gone", []))
            )
    return marks


# ---- 请没参加考试的型号当裁判，再定一遍 ----

RECHECK_INSTRUCTIONS = """你是裁判。一个生图生视频平台让模型从用户的一句话里填几格表，下面 <rules> 是填表的规矩。同一格有几种不同的填法，你来定哪几种照规矩说得通。

- 只看用户的原话和规矩，不猜是谁填的，也不因为哪种填法详细就偏向它。
- 一格里说得通的可以不止一种，也可以一种都没有。
- needs 那一格：该贴的漏了、贴了句子里没依据的，都算说不通。
- brief 那一格：用户说过的内容丢了一样、改了要写在图上的字、加了他没说过的东西，都算说不通。「帮我」这类客套，和时长、比例、镜头数，留着、去掉都行；拿去干什么用、发在哪，丢了不算。

<rules>
{rules}
</rules>"""
RECHECK_SCHEMA = {
    "type": "object",
    "properties": {"cells": {"type": "array", "items": {
        "type": "object",
        "properties": {"cell": {"type": "string", "enum": list(CELLS)}, "fine": {"type": "array", "items": {"type": "integer"}}, "why": {"type": "string"}},
        "required": ["cell", "fine", "why"], "additionalProperties": False,
    }}},
    "required": ["cells"], "additionalProperties": False,
}


def disputed() -> dict[str, dict[str, list]]:
    """{题号: {格子: 几种不同的填法}}，盲卷上几家不一样的。先后打乱，看不出是谁填的；每次乱法一样，编号才对得上。"""
    said, found = sheets("blind"), {}
    for id in shared_sentences(said):
        for cell in CELLS:
            values = sorted({json.dumps(answers[id][cell], ensure_ascii=False) for answers in said.values()})
            if len(values) > 1:
                random.Random(f"{id}{cell}").shuffle(values)
                found.setdefault(id, {})[cell] = [json.loads(value) for value in values]
    return found


def opinions(path: Path) -> tuple[set[tuple], set[tuple]]:
    """这位裁判（看过的填法，说得通的填法）。存的是填法本身，答卷重考以后也不会对错号。"""
    seen, fine = set(), set()
    for row in read_rows(path):
        for cell, values in row["seen"].items():
            seen |= {(row["id"], cell, json.dumps(value, ensure_ascii=False)) for value in values}
            fine |= {(row["id"], cell, json.dumps(value, ensure_ascii=False)) for value in row["fine"].get(cell, [])}
    return seen, fine


def recheck(model: str) -> None:
    rules = FIELD_RULES.format(generating="、".join(GENERATING_IDS), styles=describe(STYLES), uses=describe(USES), needs=describe(NEEDS), models=model_names())
    texts = {case["id"]: case for case in json.loads(PAPERS["blind"].read_text(encoding="utf-8"))}
    judge = Brain("claude" if model.startswith("claude") else "gpt", model, "", client_of(model), model, None, None)
    path = FIELDS_DIR / f"recheck.{model}.jsonl"
    seen, lock = opinions(path)[0], threading.Lock()
    todo = {id: {cell: values for cell, values in cells.items() if any((id, cell, json.dumps(value, ensure_ascii=False)) not in seen for value in values)}
            for id, cells in disputed().items()}

    def ask(item: tuple[str, dict]) -> None:
        id, cells = item
        options = "\n".join(f"{cell}\n" + "\n".join(f"  {index}. {json.dumps(value, ensure_ascii=False)}" for index, value in enumerate(values))
                            for cell, values in cells.items())
        message = f"<user_input>\n{texts[id]['text']}\n</user_input>\n<intent>{texts[id]['expected']}</intent>\n<options>\n{options}\n</options>"
        answer = ask_json(judge, RECHECK_INSTRUCTIONS.format(rules=rules), message, RECHECK_SCHEMA)
        with lock, path.open("a", encoding="utf-8") as file:
            fine = {item["cell"]: [cells[item["cell"]][index] for index in item["fine"] if index < len(cells[item["cell"]])] for item in answer["cells"] if item["cell"] in cells}
            file.write(json.dumps({"id": id, "seen": cells, "fine": fine, "why": {item["cell"]: item["why"] for item in answer["cells"]}}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=PARALLEL_CALLS) as pool:
        list(pool.map(ask, [(id, cells) for id, cells in todo.items() if cells]))


def by_referee(path: Path, open_cells: dict[str, dict[str, list]], silent: bool = True):
    """换这位裁判来定：有出入的格子看他说哪几种说得通；几家填得一样的没请他看，算不算对由 silent 定。"""
    seen, fine = opinions(path)

    def judge(id: str, cell: str, value) -> bool:
        if value not in open_cells.get(id, {}).get(cell, []):
            return silent
        if (one := (id, cell, json.dumps(value, ensure_ascii=False))) not in seen:
            sys.exit(f"{path.name} 里没有 {id} 的 {cell} 这种填法，先跑 --recheck 补上")
        return one in fine

    return judge


def films_of(paper: str) -> set[str]:
    """要的是成片的那几句。"""
    parts = ("single", "holdout") if paper == "practice" else (paper,)
    return {case["id"] for part in parts for case in json.loads(PAPERS[part].read_text(encoding="utf-8")) if case["expected"] in FILM_IDS}


def recheck_table() -> str:
    """标准答案换几种定法，几家九格全对各几句：结论不能靠某一种定法才成立。"""
    key, open_cells, films = json.loads((FIELDS_DIR / "key.json").read_text(encoding="utf-8"))["blind"], disputed(), films_of("blind")

    def final(id: str, cell: str, value) -> bool:
        return is_right(key[id][cell], cell, value, id in films)

    def before_loosening(id: str, cell: str, value) -> bool:
        return is_right(key[id][cell].get("first", key[id][cell]), cell, value, id in films)

    ways = {"正式成绩：标准答案，加上两位裁判都说行的": None, "只认标准答案": final, "看答案之前先标的，一处都不放宽": before_loosening,
            **{f"裁判 {path.stem.removeprefix('recheck.')}": by_referee(path, open_cells) for path in sorted(FIELDS_DIR.glob("recheck.*.jsonl"))}}
    answers = [(id, cell, value) for id, cells in open_cells.items() for cell, values in cells.items() for value in values]
    lines = ["| 谁定的 | 和标准答案一致的填法 | 九格全对：opus | 九格全对：接力 | 多对 / 少对 | p |", "|---|---|---|---|---|---|"]
    for name, judge in ways.items():
        marks = mark("blind", judge)
        whole = {who: sum(cells[WHOLE] for cells in rows.values()) for who, rows in marks.items()}
        change = versus(marks[OPUS], marks[RELAY], WHOLE)
        same = sum(final(*one) == judge(*one) for one in answers) if judge else None
        lines.append(f"| {name} | {f'{same} / {len(answers)}（{same / len(answers):.0%}）' if judge else '—'} | {whole[OPUS]} | {whole[RELAY]} "
                     f"| {change['gained']} / {change['lost']} | {change['luck'] or 1} |")
    return "\n".join(lines)


def report(numbers: dict) -> str:
    who = list(numbers["right"][WHOLE])
    against = numbers["versus"]
    lines = [
        f"三家类别都判对的 {numbers['sentences']} 句，每一格对几句。最后两列：{against['before']} → {against['after']}",
        "| 格子 | " + " | ".join(who) + " | 多对 / 少对 | p |", "|---|" + "---|" * (len(who) + 2),
    ]
    for cell, label in LABELS.items():
        change = against[cell]
        lines.append(f"| {label} | " + " | ".join(str(numbers["right"][cell][name]) for name in who)
                     + f" | {change['gained']} / {change['lost']} | {1 if change['luck'] is None else change['luck']} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="考判断那一步填的格子")
    parser.add_argument("--paper", choices=("blind", "practice", "flows"), default="blind", help="看哪份卷的成绩")
    parser.add_argument("--ask", choices=list(PAPERS), default="", help="让 --model 把这份卷答一遍（收费）")
    parser.add_argument("--model", default=OPUS)
    parser.add_argument("--recheck", default="", help="请这个型号当裁判，把几家不一样的格子再定一遍（收费）")
    parser.add_argument("--recheck-table", action="store_true", help="标准答案换几种定法，成绩变不变")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    if args.ask:
        print(f"{args.model} 答了 {ask_all(args.ask, args.model)} 题")
        return
    if args.recheck:
        recheck(args.recheck)
    if args.recheck or args.recheck_table:
        print(recheck_table())
        return
    if args.paper == "flows":
        for who, marks in flows().items():
            print(f"{who}：{sum(marks.values())} / {len(marks)}" + "".join(f"　{id} 错了" for id, right in marks.items() if not right))
        return
    numbers = summary(args.paper)
    (FIELDS_DIR / f"{args.paper}.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(report(numbers))


if __name__ == "__main__":
    main()
