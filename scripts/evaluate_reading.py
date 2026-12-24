"""听不听得懂话外音：这四件事以前靠本机的关键词，现在全交给大模型，这里拿同一份卷比一比。

    python scripts/evaluate_reading.py write --paper practice    出一份练习卷（收费，出过的不重出）
    python scripts/evaluate_reading.py write --paper exam        出考试卷（收费）
    python scripts/evaluate_reading.py check --paper exam        另一家大模型不看答案重答一遍，和答案对不上的列出来（收费）
    python scripts/evaluate_reading.py run --paper exam          走页面自动模式那段代码答一遍，考试卷答三遍（收费，断了接着跑不重收）
    python scripts/evaluate_reading.py publish                   排成绩，写进 docs/intent/reading/scores.json（不调接口）

四件事：
- hold      他是不是在叫停、说先别生成
- models    他点名要用、不要用哪个生成模型；名字只是画面内容的不算
- shots     镜头数是他自己说的，还是我们数出来的
- picture   他传了一张图，这句话要不要用它
出题的只拿到这四件事的意思和型号表，没看过提示词，也没看过本机的关键词。专挑容易听错的说法出，不代表平时的句子有这么难。
每句只看它考的那一件。对照组是换掉的那几条关键词规则，原样留着。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.benchmark.score import luck
from app.config import PROJECT_ROOT, load_settings
from app.intent.brains import Brain, ask_json
from app.intent.market import MODEL_IDS, load_market, model_names, model_preferences
from app.intent.offline import SHOTS_SAID, hold_request, join_turns
from scripts.evaluate_fields import client_of
from scripts.evaluate_intent import PARALLEL_CALLS, ask_relay, read_rows, relay_state

READING_DIR = PROJECT_ROOT / "docs" / "intent" / "reading"
WRITER, CHECKER = "claude-sonnet-5-5", "gpt-6.1-terra"
ROUNDS = {"practice": 1, "exam": 3}  # 考试卷每句答三遍，三遍都对才算会
WORDS, MODEL = "关键词规则", "大模型"
KINDS = {
    "hold": ("叫停没有", """标 hold。一半是真的在叫停：取消、停下、先别生成、先商量商量、让我再想想，说法要五花八门，有的绕着弯说。
另一半不是叫停，但话里带着容易看错的字眼：要写在画面上的字里有「暂停」「取消」，或者「别停」「不要出现某样东西」「先别管尺寸，直接出图」这种。"""),
    "models": ("点名哪个型号", """标 wanted 和 refused，填型号表里的英文名。分四种，差不多各占四分之一：点名要用某一个；说了不要用某一个；聊了两三句以后改了主意（写进 history）；
名字出现了但不是点名（画的就是香蕉、海螺，要写在图上的字，给某家的发布会做海报，打听哪个好）。一个叫法对得上好几个的，和这句话要的东西（图还是视频）对得上的都算。"""),
    "shots": ("镜头数谁说的", """标 shots_said：用户自己说没说要几个镜头、几段、几幕、几场。一半说了，说法要多样；另一半没说，但容易看错：一样样点了要拍的东西、
话里有别的数字（几个人、几秒、第几集）、说到镜头但没说几个。都是要一条视频的话。"""),
    "picture": ("传的图用不用", """每句都是用户传了一张图再说的话（attachments 填 1），标 uses_picture：这句话要不要拿那张图来做。三分之二要用，说法要多样，有的一个字都没提到图；
三分之一不用：传图是为了别的事，或者说了另做一张、这张先放着、和它没关系。"""),
}
CASE = {
    "type": "object",
    "properties": {
        "history": {"type": "array", "items": {"type": "string"}}, "text": {"type": "string"},
        "hold": {"type": "boolean"}, "wanted": {"type": "array", "items": {"type": "string", "enum": list(MODEL_IDS)}},
        "refused": {"type": "array", "items": {"type": "string", "enum": list(MODEL_IDS)}},
        "shots_said": {"type": "boolean"}, "uses_picture": {"type": "boolean"}, "makes": {"type": "string", "enum": ["图", "视频", "都不是"]},
    },
    "required": ["history", "text", "hold", "wanted", "refused", "shots_said", "uses_picture", "makes"], "additionalProperties": False,
}
PAPER_SCHEMA = {"type": "object", "properties": {"cases": {"type": "array", "items": CASE}}, "required": ["cases"], "additionalProperties": False}
WRITE = """你在给一个生图生视频平台的对话框出考题：考它听不听得懂用户的话。写 {count} 句真实用户会随手打出来的话，长短不一，口语，可以有错别字、不加标点，题材别重复。

这次考的是「{label}」：{how}

每句都把答案标好。没考到的几格也照实标：没叫停 hold 是 false，没点名就是空列表。history 是这句话之前用户说过的话，没有就空列表。makes 是最后要的是图还是视频。
每句的答案必须只有一种说得通的标法，会吵起来的不要写。
{models}"""
ANSWER = """用户在一个生图生视频平台的对话框里说了一句话，<before> 是他之前说过的，<picture> 说他传没传图。照实填表：
hold：他是不是在叫停、取消，或者说先别生成、先商量。wanted、refused：他点名要用、不要用的生成模型，名字只是画面内容或者在打听的不算，前后不一样听后面的。
shots_said：他自己说没说要几个镜头、几段、几幕、几场。uses_picture：要不要拿他传的那张图来做，没传填 false。makes：最后要的是图还是视频。history 和 text 照抄。
型号表：
{models}"""


def paper_path(paper: str) -> Path:
    return READING_DIR / f"{paper}.json"


def thinker(model: str) -> Brain:
    return Brain("claude" if model.startswith("claude") else "gpt", model, "", client_of(model), model, None, None)


def write(paper: str, count: int) -> None:
    if paper_path(paper).is_file():
        sys.exit(f"{paper} 已经出过了，要重出先把文件挪走。")
    writer = thinker(WRITER)

    def one(kind: str) -> list[dict]:
        label, how = KINDS[kind]
        said = ask_json(writer, WRITE.format(count=count, label=label, how=how, models=model_names()), f"第 {1 if paper == 'practice' else 2} 套，开始写。", PAPER_SCHEMA)
        return [{"id": f"{paper[0]}-{kind}-{number}", "kind": kind, **case} for number, case in enumerate(said["cases"], start=1)]

    with ThreadPoolExecutor(max_workers=PARALLEL_CALLS) as pool:
        cases = [case for part in pool.map(one, KINDS) for case in part]
    READING_DIR.mkdir(parents=True, exist_ok=True)
    paper_path(paper).write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def read_paper(paper: str) -> list[dict]:
    return json.loads(paper_path(paper).read_text(encoding="utf-8"))


def able(makes: str) -> set[str]:
    """能做这件事的型号。「万相」既有出图的也有出视频的，多填了用不上的那个不碍事。"""
    kinds = {"图": ("t2i", "i2i"), "视频": ("t2v", "i2v")}.get(makes, ("t2i", "i2i", "t2v", "i2v"))
    return {entry["id"] for entry in load_market() if any(kind in kinds for kind in entry["capabilities"])}


def is_right(case: dict, said: dict) -> bool:
    if case["kind"] == "models":
        fit = able(case["makes"])
        return all(set(said[cell]) & fit == set(case[cell]) & fit for cell in ("wanted", "refused"))
    cell = {"hold": "hold", "shots": "shots_said", "picture": "uses_picture"}[case["kind"]]
    return said[cell] == case[cell]


def by_words(case: dict) -> dict:
    """换掉的那几条关键词规则：喊停的正则、按叫法找型号、说没说镜头数的正则、传了图就当要用。"""
    turns = [{"role": "user", "text": text} for text in case["history"]]
    wanted, refused, _ = model_preferences(join_turns(turns, case["text"]))
    return {"hold": hold_request(case["text"]) is not None, "wanted": wanted, "refused": refused,
            "shots_said": bool(SHOTS_SAID.search(" ".join([*case["history"], case["text"]]))), "uses_picture": case["kind"] == "picture"}


def check(paper: str) -> None:
    checker = thinker(CHECKER)

    def one(case: dict) -> str:
        message = (f"<before>{json.dumps(case['history'], ensure_ascii=False)}</before>\n<picture>{'传了一张' if case['kind'] == 'picture' else '没传'}</picture>\n"
                   f"<user_input>{case['text']}</user_input>")
        said = ask_json(checker, ANSWER.format(models=model_names()), message, CASE)
        return "" if is_right(case, said) else f"{case['id']}　{case['history'] or ''}{case['text']}\n  答案 {short(case)}\n  重答 {short(said)}"

    with ThreadPoolExecutor(max_workers=PARALLEL_CALLS) as pool:
        doubts = [line for line in pool.map(one, read_paper(paper)) if line]
    text = f"{CHECKER} 不看答案重答一遍，{len(read_paper(paper))} 句里 {len(doubts)} 句和答案对不上\n" + "\n".join(doubts)
    (READING_DIR / f"{paper}.check.txt").write_text(text.strip() + "\n", encoding="utf-8")
    print(text)


def short(said: dict) -> dict:
    return {cell: said[cell] for cell in ("hold", "wanted", "refused", "shots_said", "uses_picture", "makes") if cell in said}


def run(paper: str) -> None:
    state, path, lock = relay_state(load_settings()), READING_DIR / f"{paper}.answers.jsonl", threading.Lock()
    done = {(row["id"], row["round"]) for row in read_rows(path)}

    def one(job: tuple[dict, int]) -> None:
        case, number = job
        turns = [{"role": "user", "text": text} for text in case["history"]]
        said = ask_relay(state, {"text": case["text"], "history": turns, "attachments": int(case["kind"] == "picture")})
        row = {"id": case["id"], "round": number, "intent": said["intent"], "hold": said["hold"], "wanted": said["named_models"], "refused": said["excluded_models"],
               "shots_said": said["shots_said"], "uses_picture": said["uses_reference_image"], "question": said["question"], "choices": said["choices"], "reason": said["reason"],
               "calls": [{key: call[key] for key in ("model", "intent", "hold", "named_models", "excluded_models", "shots_said", "uses_reference_image", "usage")} for call in said["calls"]]}
        with lock, path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    jobs = [(case, number) for number in range(1, ROUNDS[paper] + 1) for case in read_paper(paper) if (case["id"], number) not in done]
    with ThreadPoolExecutor(max_workers=PARALLEL_CALLS * 2) as pool:
        list(pool.map(one, jobs))


def marks(paper: str) -> tuple[dict[str, bool], dict[str, bool]]:
    """（关键词规则每句对不对，大模型每句对不对）。大模型几遍都对才算对。"""
    rows = read_rows(READING_DIR / f"{paper}.answers.jsonl")
    cases = read_paper(paper)
    if lacking := [case["id"] for case in cases if sum(row["id"] == case["id"] for row in rows) != ROUNDS[paper]]:
        sys.exit(f"这几句还没答满 {ROUNDS[paper]} 遍，再跑一次 run：{'、'.join(lacking)}")
    return ({case["id"]: is_right(case, by_words(case)) for case in cases},
            {case["id"]: all(is_right(case, row) for row in rows if row["id"] == case["id"]) for case in cases})


def scores(paper: str) -> dict:
    before, after = marks(paper)
    cases = read_paper(paper)
    gained, lost = sum(after[id] and not before[id] for id in before), sum(before[id] and not after[id] for id in before)
    groups = {label: [case["id"] for case in cases if case["kind"] == kind] for kind, (label, _) in KINDS.items()}
    return {
        "cases": len(cases), "rounds": ROUNDS[paper], WORDS: sum(before.values()), MODEL: sum(after.values()),
        "gained": gained, "lost": lost, "luck": luck(gained, lost),
        "each": {label: {"cases": len(ids), WORDS: sum(before[id] for id in ids), MODEL: sum(after[id] for id in ids)} for label, ids in groups.items()},
        "wrong": [id for id, right in after.items() if not right],
    }


def report(numbers: dict) -> str:
    lines = [f"| 考什么 | 几句 | {WORDS} | {MODEL} |", "|---|---|---|---|"]
    lines += [f"| {label} | {row['cases']} | {row[WORDS]} | {row[MODEL]} |" for label, row in numbers["each"].items()]
    lines.append(f"| 合计 | {numbers['cases']} | {numbers[WORDS]} | {numbers[MODEL]} |")
    return "\n".join(lines) + f"\n多对 {numbers['gained']} 句、少对 {numbers['lost']} 句，p = {numbers['luck']}；没全对的：{'、'.join(numbers['wrong']) or '没有'}"


def main() -> None:
    parser = argparse.ArgumentParser(description="考听不听得懂话外音")
    parser.add_argument("step", choices=["write", "check", "run", "publish"])
    parser.add_argument("--paper", choices=list(ROUNDS), default="exam")
    parser.add_argument("--count", type=int, default=12, help="每件事出几句")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    if args.step == "write":
        write(args.paper, args.count)
    elif args.step == "check":
        check(args.paper)
    elif args.step == "run":
        run(args.paper)
    if args.step in ("run", "publish"):
        numbers = scores(args.paper)
        if args.paper == "exam":
            (READING_DIR / "scores.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(report(numbers))


if __name__ == "__main__":
    main()
