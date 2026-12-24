"""页面上问一句要等几秒、花多少钱：两级接力，和以前的做法（每句都问 claude-opus-5-5），同一批句子各量一遍。

    python scripts/time_intent.py --warm 50 --cold 20    收费。一句一句来，不并发
    python scripts/time_intent.py                        只看存下来的结果（docs/intent/timing.jsonl）

两种情况分开量：
- 连着问：几千个 token 的提示词还在对方的缓存里。
- 隔很久才问一句：缓存过期了，连接也断了。真等太慢，所以每一句都新开连接，再在提示词最前面加一串不重样的字，
  对方认不出读过的那份，就得从头读。
新旧两种做法轮流先问，免得哪一会儿网慢都算在一家头上。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from uuid import uuid4

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PROJECT_ROOT, load_settings
from app.intent import claude, gpt
from app.intent.brains import RELAY
from app.intent.claude import system_prompt
from app.intent.routes import recognize
from app.intent.scoring import cost_usd, spend
from scripts.evaluate_intent import PAPERS, ask_relay, money, read_rows, relay_state, take_spread

ROWS_PATH = PROJECT_ROOT / "docs" / "intent" / "timing.jsonl"
ONLY_SENIOR = "only_senior"
WAYS = {ONLY_SENIOR: "每句都问 claude-opus-5-5", RELAY: "两级接力"}
MOODS = {"warm": "连着问", "cold": "隔很久才问一句"}


def ask(way: str, state, case: dict) -> dict:
    """问一句，回（判成哪一类、从发出到拿到判断等了几秒、花多少美元、问了几次）。"""
    started = time.perf_counter()
    if way == RELAY:
        result = ask_relay(state, case)
    else:
        result = recognize(case["text"], "claude", state.intent_client, state.intent_model)
    seconds = time.perf_counter() - started
    calls = result.get("calls") or [result]
    return {
        "id": case["id"], "expected": case["expected"], "predicted": result["intent"], "seconds": round(seconds, 2),
        "usd": round(sum(cost_usd(call["model"], call["usage"]) or 0 for call in calls), 6), "calls": len(calls),
        "read_from_cache": sum(call["usage"]["cache_read_input_tokens"] for call in calls),
    }


def forget() -> None:
    """让对方认不出读过的提示词。只在这个脚本里换，不动平台的代码。"""
    claude.system_prompt = gpt.system_prompt = lambda few_shot: f"（{uuid4().hex}）\n{system_prompt(few_shot)}"


def measure(mood: str, count: int) -> None:
    settings = load_settings()
    cases = take_spread(json.loads(PAPERS["blind"].read_text(encoding="utf-8")), count)
    state = relay_state(settings)
    if mood == "cold":
        forget()
    else:  # 先各问一句，把提示词放进对方的缓存，这一句不记
        for way in WAYS:
            ask(way, state, cases[0])
    with ROWS_PATH.open("a", encoding="utf-8") as file:
        for index, case in enumerate(cases):
            for way in sorted(WAYS, reverse=index % 2 == 1):
                if mood == "cold":
                    state = relay_state(settings)
                row = {"mood": mood, "way": way, **ask(way, state, case)}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()


def table() -> str:
    lines = ["| 情况 | 做法 | 句数 | 等多久，中位数（秒） | 最慢的一成（秒） | 平均（秒） | 每句（美元） | 类别对 |", "|---|---|---|---|---|---|---|---|"]
    rows = read_rows(ROWS_PATH)
    for mood, mood_label in MOODS.items():
        for way, label in WAYS.items():
            mine = [row for row in rows if (row["mood"], row["way"]) == (mood, way)]
            if not mine:
                continue
            waits = spend(mine)
            average = sum(row["seconds"] for row in mine) / len(mine)
            lines.append(
                f"| {mood_label} | {label} | {len(mine)} | {waits['seconds_median']} | {waits['seconds_p90']} | {average:.2f} "
                f"| {money(sum(row['usd'] for row in mine) / len(mine))} | {sum(row['predicted'] == row['expected'] for row in mine)} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="量新旧两种做法每句等多久、花多少")
    parser.add_argument("--warm", type=int, default=0, help="连着问几句（收费）")
    parser.add_argument("--cold", type=int, default=0, help="每次都从头读，问几句（收费，贵好几倍）")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    for mood, count in (("warm", args.warm), ("cold", args.cold)):  # 冷的放后面：它会换掉提示词
        if count:
            measure(mood, count)
    print(table())


if __name__ == "__main__":
    main()
