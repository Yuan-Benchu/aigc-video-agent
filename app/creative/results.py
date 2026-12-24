"""第六步，投出去以后：把真实的展示、点击、下单填进来，和我们排的名次对账。

- 我们排第一的，是不是真的点得最多。瞎猜说中的机会是 1 ÷ 投了几条。
- 裁判两两比过、分出胜负的那些对，点击率是不是也这么说。
展示少的时候点击率会乱跳，所以每个点击率带 95% 把握范围（和考意图识别的准确率同一个算法），第一名和别的还重叠着，就说先看个大概。

这里只对账，不训练。对账的数攒多了，才知道裁判的标准往哪边偏，该往哪边调。
"""

from __future__ import annotations

from app.intent.scoring import interval


class InvalidNumbers(ValueError):
    """填的数说不通，消息是给人看的。"""


def clean_numbers(numbers: dict[str, dict]) -> dict[str, dict]:
    """没填展示的那条当没投。点击比展示多、下单比点击多，是填错了。"""
    cleaned = {}
    for side, row in numbers.items():
        try:
            shown, clicks, orders = (int(row.get(key) or 0) for key in ("shown", "clicks", "orders"))
        except (TypeError, ValueError, OverflowError) as error:
            raise InvalidNumbers("展示、点击、下单都要填整数") from error
        if min(shown, clicks, orders) < 0 or clicks > shown or orders > clicks:
            raise InvalidNumbers("点击不会比展示多，下单不会比点击多，检查一下是不是填反了")
        if shown:
            cleaned[side] = {"shown": shown, "clicks": clicks, "orders": orders}
    return cleaned


def reconcile(order: list[str], matches: list[dict], numbers: dict[str, dict]) -> dict | None:
    """名次和点击率对不对得上。投了不到两条，没得比，回 None。"""
    rates = {side: row["clicks"] / row["shown"] for side, row in numbers.items() if side in order}
    if len(rates) < 2:
        return None
    ours = next(side for side in order if side in rates)  # 第一名没投，就看投了的里面我们排得最前的
    best = max(rates, key=rates.get)
    ranges = {side: interval(numbers[side]["clicks"], numbers[side]["shown"]) for side in rates}
    judged = [match for match in matches if match["winner"] and all(side in rates for side in match["sides"])]
    others = [side for side in rates if side != best]
    return {
        "rates": {side: {"ctr": round(rate, 4), "range": [round(edge, 4) for edge in ranges[side]]} for side, rate in rates.items()},
        "ours": ours, "best": best, "hit": rates[ours] == rates[best], "by_luck": round(1 / len(rates), 3),
        "pairs": len(judged), "agreed": sum(rates[match["winner"]] > rates[next(side for side in match["sides"] if side != match["winner"])] for match in judged),
        "clear": all(ranges[best][0] > ranges[side][1] for side in others),
    }


def track_record(checks: list[dict]) -> dict | None:
    """几次投放加在一起：第一名说中了几次，瞎猜能中几次。"""
    if not checks:
        return None
    return {"rounds": len(checks), "hits": sum(check["hit"] for check in checks), "by_luck": round(sum(check["by_luck"] for check in checks), 1)}
