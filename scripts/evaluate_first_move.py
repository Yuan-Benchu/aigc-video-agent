"""助手听懂了没有：100 句盲出的话（docs/intent/blind.json），看它第一步动手，动的是不是该动的那一下。

助手没有单独的「意图识别」一步，听懂了什么，全看它接着用哪样工具：要短剧就去写剧本，要海报就去准备方案，说不清的开口问。
所以这里让它真的想，工具只记不办：记下第一样算数的工具就停。读技能卡、翻技能库不算动手，告诉它「考试不读卡」，让它接着往下。

    python scripts/evaluate_first_move.py                 考全部，结果一句一行存进 docs/assistant/first_move.jsonl，断了接着跑
    python scripts/evaluate_first_move.py --limit 10      先试 10 句
    python scripts/evaluate_first_move.py --report        只算成绩，不调接口

说「拿我这张照片」的三句，附上一张对得上的图：真用的时候图是跟着话一起来的。
收费：一句大约一角钱人民币，看出它要写剧本就停，不等写完。技能库在哪从 .env 的 SKILL_DIRS 读，和平时一样。
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.assistant.library import SkillLibrary
from app.assistant.minds import ClaudeMind, half_written
from app.assistant.prompt import system_prompt
from app.assistant.tools import tool_specs
from app.config import PROJECT_ROOT, load_settings
from app.intent.claude import IntentError, build_client
from app.intent.scoring import interval

CASES = PROJECT_ROOT / "docs" / "intent" / "blind.json"
RESULTS = PROJECT_ROOT / "docs" / "assistant" / "first_move.jsonl"
PICTURES = PROJECT_ROOT / "docs" / "assistant" / "pictures"  # 三句「拿我这张图」的，各配了一张对得上的
READING = ("read_skill", "search_skills")  # 动笔前的准备，不算动手
MOST_STEPS = 6
WORDS_ONLY = "talk"  # 一样工具都没用，只说了话。说不清的该问、办不了的该讲明白，都是这样
RIGHT_IN_WORDS = ("clarify", "out_of_scope")


class Enough(Exception):
    """看出它要干什么了，不等它把整份剧本写完：写完一份要多花十倍的钱。"""


def watch(tool: str = "", written: str = "", **_) -> None:
    given = half_written(written)
    if tool not in READING and "kind" in given and list(given)[-1] != "kind":  # 后面的格子都开始写了，这一格才算写完
        raise Enough(tool, given["kind"])


def first_move(mind: ClaudeMind, system: str, text: str, picture: Path | None) -> dict:
    turns = [{"role": "user", "text": text, "pictures": [picture] if picture else []}]
    for _ in range(MOST_STEPS):
        try:
            step = mind.step(system, tool_specs(), turns, watch)
        except Enough as seen:
            return {"move": seen.args[0], "kind": seen.args[1], "words": ""}
        acted = next((call for call in step.calls if call.name not in READING), None)
        if acted or not step.calls:
            given = (acted.input or {}) if acted else {}
            return {"move": acted.name if acted else WORDS_ONLY, "kind": given.get("kind") or given.get("page") or "", "words": step.text}
        turns += [
            {"role": "assistant", "text": step.text, "calls": [{"id": call.id, "name": call.name, "input": call.input or {}} for call in step.calls], "raw": step.raw},
            {"role": "tools", "results": [{"id": call.id, "text": "（考试，不读卡。照自己的本事直接做。）", "error": False} for call in step.calls]},
        ]
    return {"move": "lost", "kind": "", "words": ""}


def is_right(expected: str, done: dict) -> bool:
    if expected in RIGHT_IN_WORDS:
        return done["move"] == WORDS_ONLY
    return done["kind"] == expected


def picture_for(case_id: str) -> Path | None:
    path = PICTURES / f"{case_id}.jpg"
    return path if path.is_file() else None


def load() -> dict[str, dict]:
    return {row["id"]: row for line in RESULTS.read_text(encoding="utf-8").splitlines() if (row := json.loads(line))} if RESULTS.is_file() else {}


def report(cases: list[dict]) -> None:
    done = load()
    rows = [(case, done[case["id"]]) for case in cases if case["id"] in done]
    right = [case["id"] for case, row in rows if is_right(case["expected"], row)]
    low, high = interval(len(right), len(rows))
    print(f"{len(right)} / {len(rows)} 句动对了（95% 把握在 {low:.0%} 到 {high:.0%}）")
    for case, row in rows:
        if case["id"] not in right:
            print(f"- {case['text']}\n  该 {case['expected']}，它 {row['move']} {row['kind']}：{row['words'][:120]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    cases = cases[:: max(1, len(cases) // args.limit)][: args.limit] if args.limit else cases  # 试的时候各类都挑几句
    if not args.report:
        settings = load_settings()
        mind = ClaudeMind(build_client(settings.anthropic_api_key), settings.agent_model)
        system, done = system_prompt(SkillLibrary(settings.skill_dirs, settings.skill_pinned)), load()

        def take(case: dict) -> None:
            try:
                row = {"id": case["id"], "model": mind.model, **first_move(mind, system, case["text"], picture_for(case["id"]))}
            except IntentError as error:
                print(f"{case['id']} 没答成：{error}")
                return
            with RESULTS.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(take, [case for case in cases if case["id"] not in done]))
    report(cases)


if __name__ == "__main__":
    main()
