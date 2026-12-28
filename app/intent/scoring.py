"""给意图识别打分。输入是一行一题：标准答案 expected、识别结果 predicted。

只看总的准确率不够：一种做法可能靠「拿不准就说办不了」把准确率撑起来，
所以每一类单独算，拒绝和反问也单独算。
"""

from __future__ import annotations

import math
from collections import Counter

from app.intent.catalog import INTENT_IDS, REFERENCE_IDS

# 每 100 万 token 的美元价：（输入，输出，读缓存）。写缓存按输入价的 1.25 倍。
# 来源：Anthropic 公开价目（2026-11-03 抄的，5.6 两个是 2026-12-25）、OpenAI 公开价目（2026-12-09 抄的，6.3 astra 和 6.1 sol 是 2026-12-25）；型号不在表里就不算钱
PRICES_PER_MILLION = {
    "deepseek-flash": (0.30, 1.20, 0.006),  # DeepSeek 公开价目（2026-12-28 抄的），按忙时算；晚上和周末是半价
    "deepseek-v4-pro": (1.32, 3.96, 0.044),
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-opus-5-6": (4.0, 20.0, 0.20),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "gpt-6.3-astra": (8.0, 40.0, 0.40),
    "gpt-6.2-astra": (8.0, 40.0, 0.40),
    "gpt-6.2-sol": (2.0, 10.0, 0.10),
    "gpt-6.1-sol": (2.0, 10.0, 0.10),
    "gpt-6.1-terra": (1.0, 5.0, 0.05),
    "gpt-6-sol": (2.0, 10.0, 0.20),
    "gpt-6-luna": (0.10, 0.50, 0.01),
    "gpt-5.5": (5.0, 30.0, 0.50),
    "gpt-5.4-mini": (0.75, 4.50, 0.075),
    "gpt-5.4-nano": (0.20, 1.25, 0.02),
    "gpt-5.4": (2.50, 15.0, 0.25),
}
CACHE_WRITE_TIMES = 1.25
LONG_CACHE_WRITE_TIMES = 2.0  # 叫对方记一小时的，不是五分钟


def interval(correct: int, total: int) -> tuple[float, float]:
    """准确率的 95% 把握范围（Wilson 区间）。题目越少范围越宽：56 道题大约是上下十来个点。"""
    if not total:
        return 0.0, 0.0
    z = 1.96
    rate = correct / total
    middle = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    bottom = 1 + z * z / total
    return max(0.0, (middle - spread) / bottom), min(1.0, (middle + spread) / bottom)


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def score(rows: list[dict]) -> dict:
    """rows 里每行至少有 id、expected、predicted。"""
    total = len(rows)
    correct = sum(row["predicted"] == row["expected"] for row in rows)
    low, high = interval(correct, total)

    per_intent = {}
    for intent in INTENT_IDS:
        expected = [row for row in rows if row["expected"] == intent]
        predicted = [row for row in rows if row["predicted"] == intent]
        hits = sum(row["predicted"] == intent for row in expected)
        per_intent[intent] = {
            "cases": len(expected),
            "recall": _ratio(hits, len(expected)),  # 该判成这一类的，判对了几成
            "precision": _ratio(hits, len(predicted)),  # 判成这一类的，真是这一类的有几成
        }

    confusions = Counter((row["expected"], row["predicted"]) for row in rows if row["predicted"] != row["expected"])
    doable = [row for row in rows if row["expected"] not in ("clarify", "out_of_scope")]
    # 有没有图只在类别判对的题里看：类别都错了，这一项没法单独说对错
    reference_rows = [
        row for row in rows
        if row["expected"] in REFERENCE_IDS and row["predicted"] == row["expected"] and "expected_reference" in row
    ]
    return {
        "cases": total,
        "correct": correct,
        "accuracy": _ratio(correct, total),
        "accuracy_range": [round(low, 3), round(high, 3)],
        "per_intent": per_intent,
        "confusions": [
            {"expected": expected, "predicted": predicted, "count": count}
            for (expected, predicted), count in confusions.most_common()
        ],
        # 能办的事被说成「办不了」：最伤人的一种错
        "wrongly_refused": _ratio(sum(row["predicted"] == "out_of_scope" for row in doable), len(doable)),
        # 说得够清楚了还反问：烦人
        "wrongly_asked": _ratio(sum(row["predicted"] == "clarify" for row in doable), len(doable)),
        "reference": {
            "cases": len(reference_rows),
            "accuracy": _ratio(sum(row["predicted_reference"] == row["expected_reference"] for row in reference_rows), len(reference_rows)),
        },
        "wrong_ids": [row["id"] for row in rows if row["predicted"] != row["expected"]],
    }


def cost_usd(model: str, usage: dict, cold: bool = False) -> float | None:
    """这一次调用花了多少美元。型号不在价目表里返回 None，不瞎估。

    提示词有几千个 token，连着问的时候对方记着它（缓存），只按很低的读缓存价收；隔久了就忘了，要重新按全价收一遍。
    cold 是 True 时按「隔很久才问这一句」算：读缓存的那部分改按重新收的价。
    """
    # 接口回的型号名后面常带日期，所以按开头对；几个名字都对得上时取最长的（gpt-5.4-mini 不能算成 gpt-5.4）
    names = [name for name in PRICES_PER_MILLION if model.startswith(name)]
    if not names:
        return None
    price = PRICES_PER_MILLION[max(names, key=len)]
    input_price, output_price, cache_read_price = price
    if cold:
        # Claude 重新记一遍要按写缓存收，贵两成五；GPT 和 Gemini 就是普通输入价
        moved = "cache_creation_input_tokens" if model.startswith("claude") else "input_tokens"
        usage = {**usage, moved: usage.get(moved, 0) + usage.get("cache_read_input_tokens", 0), "cache_read_input_tokens": 0}
    return (
        usage.get("input_tokens", 0) * input_price
        + usage.get("output_tokens", 0) * output_price
        + usage.get("cache_read_input_tokens", 0) * cache_read_price
        + usage.get("cache_creation_input_tokens", 0) * input_price * CACHE_WRITE_TIMES
        + usage.get("cache_creation_1h_input_tokens", 0) * input_price * (LONG_CACHE_WRITE_TIMES - CACHE_WRITE_TIMES)  # 上一行已经按便宜的算过一遍
    ) / 1_000_000


def _percentile(values: list[float], share: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def spend(rows: list[dict]) -> dict:
    """调了收费接口的那几种做法：一共用了多少 token、多少钱、每句等多久。"""
    timed = [row["seconds"] for row in rows if row.get("seconds") is not None]
    costs = [cost_usd(row["model"], row["usage"]) for row in rows if row.get("usage")]
    known = [cost for cost in costs if cost is not None]
    cold = [cost for row in rows if row.get("usage") and (cost := cost_usd(row["model"], row["usage"], cold=True)) is not None]
    totals = Counter()
    for row in rows:
        totals.update(row.get("usage") or {})
    return {
        "calls": len(costs),
        "tokens": dict(totals),
        "usd_total": round(sum(known), 4) if known else None,
        "usd_per_call": round(sum(known) / len(known), 5) if known else None,  # 连着问，平均一句
        "usd_per_call_cold": round(sum(cold) / len(cold), 5) if cold else None,  # 隔很久才问一句
        "seconds_median": _percentile(timed, 0.5),
        "seconds_p90": _percentile(timed, 0.9),
    }
