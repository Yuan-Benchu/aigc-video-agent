"""型号优缺点表：市面上主流的生图、生视频型号各自长在哪、短在哪，按用户这句话的标签排出谁更合适。

数据在 market.json，每个型号一条，每条结论都带出处。表里有三种证据，分开记、分开说：
- 盲测榜（arena）：公开的两两盲选榜单上的名次。只说明「大家更爱看谁出的」，不分画风。
- 资料上的说法（styles、needs、pros、cons）：厂商文档和提示词教程里写的。不是实测。
- 本平台实测：主要在成绩表里，由 choose.py 拿来用。实测和资料冲突时听实测的。
  成绩表管不到的几格（比如「改图留不留得住原图里的人」）记在每条的 measured 里，写明试了几条。

没接进本平台的型号也在表里：这样能告诉用户「市面上最合适的是谁、平台里现在能用的最合适的是谁」。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from app.intent.tags import NEED_BY_ID, STYLE_BY_ID

MARKET_PATH = Path(__file__).resolve().parent / "market.json"

STRONG, MEDIUM, WEAK = "强", "中", "弱"  # market.json 里的三档；没写就是「没依据」
POINTS = {STRONG: 2, MEDIUM: 1, WEAK: -1}
STYLE_WEIGHT = 2  # 画风对不上，别的再好也白搭，所以画风这一项算两份
# 盲测榜只分三档，加的分很少：榜上前十几名的分差在误差范围内，不值得按名次细分。
# 它只用来在画风和需求都分不出先后时，给一个有出处的先后
ARENA_TIERS = ((10, 0.5), (20, 0.25))  # （名次不超过，加多少分）


@lru_cache(maxsize=1)
def load_market() -> tuple[dict, ...]:
    return tuple(json.loads(MARKET_PATH.read_text(encoding="utf-8"))["models"])


def market_id_of(provider_id: str) -> str:
    """本平台的型号 id → 优缺点表里的 id。表里没有就回空字符串。"""
    return next((entry["id"] for entry in load_market() if provider_id in entry.get("provider_ids", [])), "")


def _arena_bonus(entry: dict, capability: str) -> float:
    place = (entry.get("arena") or {}).get(capability)
    if not place:
        return 0.0
    return next((bonus for limit, bonus in ARENA_TIERS if place["rank"] <= limit), 0.0)


def _row(entry: dict, capability: str, style: str, needs: list[str]) -> dict:
    """一个型号对这句话的标签：哪几项强、哪几项弱、哪几项没依据，合起来多少分。"""
    good, fair, bad, unknown, measured = [], [], [], [], []
    score = 0.0
    checks = [("style", style, STYLE_BY_ID, STYLE_WEIGHT)] if style else []
    checks += [("need", need, NEED_BY_ID, 1) for need in needs]
    for group, tag_id, names, weight in checks:
        level = (entry.get("styles" if group == "style" else "needs") or {}).get(tag_id)
        label = names[tag_id].label
        if level not in POINTS:
            unknown.append(label)
            continue
        score += POINTS[level] * weight
        if tag_id in (entry.get("measured") or {}):
            measured.append(label)
        {STRONG: good, MEDIUM: fair, WEAK: bad}[level].append(label)
    place = (entry.get("arena") or {}).get(capability)
    return {
        "id": entry["id"],
        "name": entry["name"],
        "vendor": entry["vendor"],
        "provider_ids": entry.get("provider_ids", []),
        "score": round(score + _arena_bonus(entry, capability), 2),
        "good": good, "fair": fair, "bad": bad, "unknown": unknown,
        "measured": measured,  # 上面评了档的几项里，哪几项是本平台自己试出来的
        "arena": f"{place['board']}第 {place['rank']} 名" if place else "",
        "facts": entry.get("facts", ""),
        "pros": entry.get("pros", []),
        "cons": entry.get("cons", []),
    }


def rank(capability: str, style: str = "", needs: list[str] | None = None) -> list[dict]:
    """能做这个能力的型号，按合适程度从高到低排。分数一样的，保持表里的先后。"""
    rows = [
        _row(entry, capability, style, needs or [])
        for entry in load_market()
        if capability in entry["capabilities"]
    ]
    return sorted(rows, key=lambda row: -row["score"])


def why(row: dict) -> str:
    """把一个型号「为什么合适、哪里要小心」说成一句话。"""
    parts = []
    if row["good"]:
        parts.append("、".join(row["good"]) + "是它的强项")
    if row["fair"]:
        parts.append("、".join(row["fair"]) + "中等")
    if row["bad"]:
        parts.append("、".join(row["bad"]) + "偏弱")
    if row["unknown"]:
        parts.append("、".join(row["unknown"]) + "没查到可靠的对比")
    if row["arena"]:
        parts.append(row["arena"])
    return "；".join(parts) + "。" if parts else ""
