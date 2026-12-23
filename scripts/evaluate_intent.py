"""拿考卷（docs/intent/cases.json）考一种意图识别的做法，把成绩存到 docs/intent/results/。

    python scripts/evaluate_intent.py --method rules          现在的本机规则（本机算）
    python scripts/evaluate_intent.py --method keywords       最早的关键词表，冻结的对照组（本机算）
    python scripts/evaluate_intent.py --method nearest        和例句比字面（本机算）
    python scripts/evaluate_intent.py --method claude --limit 8      Claude，先试 8 句看用量（收费）
    python scripts/evaluate_intent.py --method claude                Claude，清单加例句，全卷（收费）
    python scripts/evaluate_intent.py --method claude-zero           Claude，只给清单，全卷（收费）
    python scripts/evaluate_intent.py --method claude --model claude-haiku-5-5   换个型号再考
    python scripts/evaluate_intent.py --method claude --paper blind   换成盲出的那份卷，比高低看它
    python scripts/evaluate_intent.py --method claude --paper turns   换成多轮和传图的那份小考卷
    python scripts/evaluate_intent.py --method gpt                   GPT，清单加例句，全卷（收费）
    python scripts/evaluate_intent.py --method gpt --model gpt-6-luna   GPT 换个型号再考
    python scripts/evaluate_intent.py --method gemini --limit 1   Gemini，先试一题（可能收费）
    python scripts/evaluate_intent.py --table                 把存下来的成绩排成一张对比表
    python scripts/evaluate_intent.py --compare               同一份盲出的卷：加例句、换贵的型号、两级接力各有没有用（不调接口）

Claude 的两种做法要在 .env 里填 ANTHROPIC_API_KEY，GPT 要填 OPENAI_API_KEY，Gemini 要填 GEMINI_API_KEY。三家用的是同一份提示词，
成绩可以直接比。答过的题存在 .jsonl 里，中途断了再跑不会重问、
不会重复收钱；想从头再考加 --fresh。接口出错的题记在 .errors.jsonl 里，不算成答错。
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
from app.intent import baseline
from app.intent.catalog import BY_ID, REFERENCE_IDS
from app.intent.claude import IntentError, build_client
from app.intent.gpt import GPTClient
from app.intent.gemini import GeminiClient
from app.intent.routes import METHOD_LABELS, recognize
from app.intent.scoring import cost_usd, score, spend

CASES_PATH = PROJECT_ROOT / "docs" / "intent" / "cases.json"
# 五份考卷。blind（100 题）是 2026-12-23 类别加到 10 类以后盲出的：出题的一方只拿到类别定义，没看过提示词、规则、例句和旧题。
# 比高低只看它，出完以后不照着它改任何东西。另外四份开发时都看过，只用来查有没有改坏。
PAPERS = {
    "blind": PROJECT_ROOT / "docs" / "intent" / "blind.json",
    "single": CASES_PATH,
    "turns": PROJECT_ROOT / "docs" / "intent" / "turns.json",
    "holdout": PROJECT_ROOT / "docs" / "intent" / "holdout.json",
    "holdout-turns": PROJECT_ROOT / "docs" / "intent" / "holdout_turns.json",
}
PAPER_LABELS = {"blind": "盲出的 100 题", "single": "练习卷 70 题", "turns": "练习卷多轮 12 题", "holdout": "练习卷二 56 题", "holdout-turns": "练习卷二多轮 12 题"}
# 冻结的对照组只在这里考，页面上没有这个选项
LABELS = {**METHOD_LABELS, "rules": "现在的本机规则", "keywords": "最早的关键词表（对照组）"}
RESULTS_DIR = PROJECT_ROOT / "docs" / "intent" / "results"
PARALLEL_CALLS = 4
PAID_PREFIXES = ("claude", "gpt", "gemini")  # 云端识别可能计费


def run_name(method: str, model: str, paper: str = "single") -> str:
    name = f"{method}@{model}" if method.startswith(PAID_PREFIXES) else method
    return name if paper == "single" else f"{name}+{paper}"


def answer_row(case: dict, result: dict) -> dict:
    row = {
        "id": case["id"], "text": case["text"], "expected": case["expected"],
        "predicted": result["intent"], "reason": result["reason"],
    }
    if "uses_reference_image" in case:
        row["expected_reference"] = case["uses_reference_image"]
        row["predicted_reference"] = result["uses_reference_image"]
    for key in ("model", "usage", "seconds"):
        if key in result:
            row[key] = result[key]
    return row


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def take_spread(cases: list[dict], limit: int) -> list[dict]:
    """试跑时每一类都抽到，不是只取开头几题。"""
    if not limit or limit >= len(cases):
        return cases
    step = len(cases) / limit
    return [cases[int(index * step)] for index in range(limit)]


def examine(method: str, model: str, limit: int, fresh: bool, paper: str = "single") -> dict:
    cases = take_spread(json.loads(PAPERS[paper].read_text(encoding="utf-8")), limit)
    name = run_name(method, model, paper)
    rows_path = RESULTS_DIR / f"{name}.jsonl"
    errors_path = RESULTS_DIR / f"{name}.errors.jsonl"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paid = method.startswith(PAID_PREFIXES)

    client = None
    if method.startswith("gemini"):
        settings = load_settings()
        if not settings.gemini_api_key:
            sys.exit("请先在 .env 中配置 GEMINI_API_KEY。")
        client = GeminiClient(settings.gemini_api_key)
    elif method.startswith("gpt"):
        settings = load_settings()
        if not settings.openai_api_key:
            sys.exit("还没填 OpenAI 的密钥：在 .env 里加一行 OPENAI_API_KEY=你的密钥，再跑。")
        client = GPTClient(settings.openai_api_key)
    elif paid:
        settings = load_settings()
        if not settings.anthropic_api_key:
            sys.exit("还没填 Claude 的密钥：在 .env 里加一行 ANTHROPIC_API_KEY=你的密钥，再跑。")
        client = build_client(settings.anthropic_api_key, settings.intent_base_url)
    if fresh or not paid:
        rows_path.unlink(missing_ok=True)
    errors_path.unlink(missing_ok=True)  # 上次出错的题这次会重问，旧的出错记录不留

    done = {row["id"]: row for row in read_rows(rows_path)}
    todo = [case for case in cases if case["id"] not in done]
    lock = threading.Lock()
    errors = []

    def answer(case: dict) -> dict:
        if method != "keywords":
            return recognize(case["text"], method, client, model, case.get("history"), case.get("attachments", 0))
        result = baseline.classify_by_keywords(baseline.join_turns(case.get("history") or [], case["text"]))
        if case.get("attachments", 0) > 0 and result["intent"] in REFERENCE_IDS:
            result["uses_reference_image"] = True  # 图已经传上来了，这是事实
        return result

    def ask(case: dict) -> None:
        try:
            row = answer_row(case, answer(case))
        except IntentError as error:
            with lock:
                errors.append({"id": case["id"], "error": str(error)})
                with errors_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(errors[-1], ensure_ascii=False) + "\n")
            return
        with lock:  # 答完一题存一题，中途断了不白跑
            done[case["id"]] = row
            with rows_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    try:
        with ThreadPoolExecutor(max_workers=PARALLEL_CALLS if paid else 1) as pool:
            list(pool.map(ask, todo))
    finally:
        if isinstance(client, GeminiClient):
            client.close()

    rows = [done[case["id"]] for case in cases if case["id"] in done]
    summary = {
        "method": method, "method_label": LABELS[method], "model": model if paid else None, "paper": paper,
        "asked_now": len(todo), "errors": len(errors), **score(rows),
    }
    if paid:
        summary["spend"] = spend(rows)
        # 回话的型号和点名的不一样：多半是安全规则触发后换了型号，这几题单独记数
        summary["answered_by_other_model"] = sum(not row["model"].startswith(model) for row in rows if row.get("model"))
    if not limit:  # 试跑的成绩不存成正式成绩
        (RESULTS_DIR / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def answers_of(name: str) -> dict[str, dict]:
    return {row["id"]: row for row in read_rows(RESULTS_DIR / f"{name}+blind.jsonl")}


def head_to_head(label: str, before: dict[str, dict], after: dict[str, dict]) -> str:
    """同一份卷两种做法，只看答得不一样的题：哪边多对几道，像不像运气。"""
    right = lambda row: row["predicted"] == row["expected"]  # noqa: E731
    gained = sum(right(after[key]) and not right(row) for key, row in before.items())
    lost = sum(right(row) and not right(after[key]) for key, row in before.items())
    chance = luck(gained, lost)
    verdict = "没有差别" if chance is None else "差别不像运气" if chance < 0.05 else "差别可能是运气"
    return f"{label}：{sum(map(right, before.values()))} → {sum(map(right, after.values()))}，多对 {gained} 道、少对 {lost} 道，{verdict}（p = {chance if chance is not None else 1}）"


def relay(first: dict[str, dict], second: dict[str, dict], senior: dict[str, dict]) -> dict:
    """两级接力：两个便宜的型号先各判一遍，说法一样就用；不一样才去问贵的。"""
    asked = [key for key in first if first[key]["predicted"] != second[key]["predicted"]]
    final = {key: (senior if key in asked else first)[key]["predicted"] for key in first}
    result = {"correct": sum(final[key] == first[key]["expected"] for key in first), "cases": len(first), "asked": len(asked)}
    # 两种价都算。考卷是连着问的，提示词一直在缓存里；页面上隔很久才问一句，缓存早没了，要贵好几倍
    for ending, cold in (("", False), ("_cold", True)):
        each = [sum(cost_usd(row["model"], row["usage"], cold) or 0 for row in rows.values()) / len(rows) for rows in (first, second, senior)]
        result[f"usd_per_call{ending}"] = each[0] + each[1] + each[2] * len(asked) / len(first)
        result[f"senior_usd{ending}"] = each[2]
    return result


def compare() -> str:
    haiku, luna, opus, terra = (answers_of(name) for name in (
        "claude@claude-haiku-5-5", "gpt@gpt-6-luna", "claude@claude-opus-5-5", "gpt@gpt-6.1-terra"))
    team = relay(haiku, luna, opus)
    return "\n".join([
        head_to_head("加例句（claude-haiku-5-5）", answers_of("claude-zero@claude-haiku-5-5"), haiku),
        head_to_head("加例句（gpt-6-luna）", answers_of("gpt-zero@gpt-6-luna"), luna),
        head_to_head("换贵的（haiku → opus）", haiku, opus),
        head_to_head("换贵的（luna → terra）", luna, terra),
        f"两级接力（haiku 和 luna 先判，不一样再问 opus）：{team['correct']} / {team['cases']}，要请贵的 {team['asked']} 句",
        f"  连着问（提示词还在缓存里）：每句 {money(team['usd_per_call'])} 美元，只用 opus 是 {money(team['senior_usd'])} 美元",
        f"  隔很久才问一句（缓存没了，页面上多半是这种）：每句 {money(team['usd_per_call_cold'])} 美元，只用 opus 是 {money(team['senior_usd_cold'])} 美元",
    ])


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f}%"


def money(value: float | None) -> str:
    """一句话的钱数很小（便宜的型号不到万分之一美元），写成小数，不用 7e-05 这种写法。"""
    if value is None:
        return "待核实"
    return "0" if not value else f"{value:.5f}".rstrip("0").rstrip(".")


def report(summary: dict) -> str:
    low, high = summary["accuracy_range"]
    lines = [
        f"做法：{summary['method_label']}" + (f"（{summary['model']}）" if summary["model"] else ""),
        f"答对 {summary['correct']} / {summary['cases']}，准确率 {percent(summary['accuracy'])}"
        f"（题目少，真实水平大约在 {percent(low)} 到 {percent(high)} 之间）",
        f"能办的事被说成办不了：{percent(summary['wrongly_refused'])}　说清楚了还反问：{percent(summary['wrongly_asked'])}",
        f"有没有带图（只看类别判对的 {summary['reference']['cases']} 题）：{percent(summary['reference']['accuracy'])}",
        "每一类（该判对的判对几成 / 判成这类的有几成是真的）：",
    ]
    for intent, numbers in summary["per_intent"].items():
        lines.append(f"  {BY_ID[intent].label}：{percent(numbers['recall'])} / {percent(numbers['precision'])}")
    if summary["confusions"]:
        lines.append("错得最多的几种：")
        for item in summary["confusions"][:5]:
            lines.append(f"  {BY_ID[item['expected']].label} 被判成 {BY_ID[item['predicted']].label}：{item['count']} 题")
    if summary.get("spend"):
        cost = summary["spend"]
        lines.append(
            f"调了 {cost['calls']} 次，共 {money(cost['usd_total'])} 美元；连着问每句 {money(cost['usd_per_call'])} 美元，"
            f"隔很久才问一句是 {money(cost['usd_per_call_cold'])} 美元；"
            f"每句等 {cost['seconds_median']} 秒（慢的一成要 {cost['seconds_p90']} 秒）"
        )
        lines.append(f"token：{cost['tokens']}")
    if summary["errors"]:
        lines.append(f"有 {summary['errors']} 题接口出错没答上，不算在成绩里，再跑一次会重问。")
    return "\n".join(lines)


def table() -> str:
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(RESULTS_DIR.glob("*.json"))]
    order = list(PAPERS)
    summaries.sort(key=lambda item: (order.index(item.get("paper", "single")), item["accuracy"] or 0))
    lines = [
        "| 考卷 | 做法 | 型号 | 答对 | 准确率 | 误说办不了 | 多余反问 | 连着问，每句（美元） | 隔很久问一句（美元） | 每句等（秒） |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in summaries:
        # 花费从答卷现算：早先存的成绩里只有「连着问」一种价
        rows = read_rows(RESULTS_DIR / f"{run_name(item['method'], item['model'], item.get('paper', 'single'))}.jsonl")
        cost = spend(rows) if item.get("spend") else {}
        lines.append(
            f"| {PAPER_LABELS[item.get('paper', 'single')]} | {item['method_label']} | {item['model'] or '本机'} "
            f"| {item['correct']} / {item['cases']} | {percent(item['accuracy'])} "
            f"| {percent(item['wrongly_refused'])} | {percent(item['wrongly_asked'])} "
            f"| {money(cost.get('usd_per_call', 0))} | {money(cost.get('usd_per_call_cold', 0))} | {cost.get('seconds_median', '不到 0.01') or '不到 0.01'} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="考一种意图识别的做法")
    parser.add_argument("--method", choices=list(LABELS), help="考哪种做法")
    parser.add_argument("--model", default="", help="型号。默认用 .env 里的 INTENT_MODEL、OPENAI_INTENT_MODEL 或 GEMINI_INTENT_MODEL")
    parser.add_argument("--paper", choices=list(PAPERS), default="single", help="考哪份卷：blind 是盲出的，比高低看它；其余四份是练习卷")
    parser.add_argument("--limit", type=int, default=0, help="只试几句（每一类都抽到），成绩不存成正式的")
    parser.add_argument("--fresh", action="store_true", help="丢掉以前答过的，从头再考")
    parser.add_argument("--table", action="store_true", help="把存下来的成绩排成一张对比表")
    parser.add_argument("--compare", action="store_true", help="同一份盲出的卷上，几种提升办法各有没有用")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # Windows 的终端默认不是 UTF-8，不改会打出乱码
        stream.reconfigure(encoding="utf-8")
    if args.table:
        print(table())
        return
    if args.compare:
        print(compare())
        return
    if not args.method:
        parser.error("要写 --method，或者用 --table 看对比表")
    settings = load_settings()
    defaults = {"gemini": settings.gemini_intent_model, "gpt": settings.gpt_intent_model}
    model = args.model or defaults.get(args.method.split("-")[0], settings.intent_model)
    print(report(examine(args.method, model, args.limit, args.fresh, args.paper)))


if __name__ == "__main__":
    main()
