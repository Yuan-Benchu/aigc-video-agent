"""挑片对账。只比较同一人群中实际投放的素材，点击和下单都按展示次数计算。

保留观察到的第一名。推荐第一没投、第一并列或 Wilson 区间重叠时，不计命中或失手。
区间分开只作保守的显示条件，投放数据本身不能证明因果。
"""

from __future__ import annotations

from fractions import Fraction

from app.intent.scoring import interval


class InvalidNumbers(ValueError):
    """填的数说不通，消息是给人看的。"""


def _count(value) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if type(value) is not int or value < 0 or value > 2**53 - 1:
        raise InvalidNumbers("展示、点击、下单都要填非负整数")
    return value


def clean_numbers(numbers: dict[str, dict]) -> dict[str, dict]:
    """有展示须填写点击。下单留空表示未提供，填 0 表示确认没有订单。"""
    cleaned = {}
    for side, row in numbers.items():
        shown, clicks, orders = (_count(row.get(key)) for key in ("shown", "clicks", "orders"))
        if shown and clicks is None:
            raise InvalidNumbers("有展示时请填写点击次数，没有点击请填 0")
        if (clicks or 0) > (shown or 0) or (orders or 0) > (clicks or 0):
            raise InvalidNumbers("点击不会比展示多，下单不会比点击多，检查一下是不是填反了")
        if shown:
            cleaned[side] = {"shown": shown, "clicks": clicks, "orders": orders}
    return cleaned


def _compare(ours: str, rows: dict[str, dict], field: str) -> dict:
    """用分数比名次，避免按页面显示的舍入值判断并列。"""
    values = {side: Fraction(row[field], row["shown"]) for side, row in rows.items() if row.get(field) is not None}
    ranges = {side: interval(rows[side][field], rows[side]["shown"]) for side in values}
    best = max(values, key=values.get, default=None)
    if best is not None and sum(rate == values[best] for rate in values.values()) > 1:
        best = None
    if ours not in rows:
        status = "not_launched"
    elif len(values) < len(rows):
        status = "missing"
    elif best is None:
        status = "tie"
    elif any(ranges[best][0] <= bounds[1] for side, bounds in ranges.items() if side != best):
        status = "overlap"
    else:
        status = "clear"
    clear = status == "clear"
    return {
        "ours": ours, "best": best if len(values) == len(rows) else None,
        "status": status, "clear": clear, "hit": ours == best if clear else None,
        "by_luck": round(1 / len(rows), 3) if clear else None,
        "rates": {side: {"rate": float(value), "range": [round(edge, 6) for edge in ranges[side]]}
                  for side, value in values.items()},
    }


def reconcile(order: list[str], matches: list[dict], numbers: dict[str, dict]) -> dict | None:
    """保留顶层点击率字段。订单按每次展示计算，不拿缺报当 0。"""
    rows = {side: numbers[side] for side in order if side in numbers and numbers[side]["shown"] > 0}
    if len(rows) < 2:
        return None
    result = _compare(order[0], rows, "clicks")
    for item in result["rates"].values():
        item["ctr"] = item.pop("rate")
    result["orders"] = _compare(order[0], rows, "orders")
    # 两两胜负只描述观察值。裁判或实际点击率打平的对都跳过。
    outcomes = []
    for match in matches:
        first, second = match["sides"]
        if match["winner"] and first in rows and second in rows:
            a, b = rows[first], rows[second]
            left, right = a["clicks"] * b["shown"], b["clicks"] * a["shown"]
            if left != right:
                outcomes.append(match["winner"] == (first if left > right else second))
    return {**result, "pairs": len(outcomes), "agreed": sum(outcomes), "ranked": len(order), "launched": len(rows)}


def track_record(checks: list[dict]) -> dict | None:
    """只汇总推荐第一实际投过且有明确结果的组。"""
    counted = [check for check in checks if check["hit"] is not None]
    if not counted:
        return None
    return {"rounds": len(counted), "hits": sum(check["hit"] for check in counted),
            "by_luck": round(sum(check["by_luck"] for check in counted), 1)}
