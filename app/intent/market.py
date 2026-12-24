"""型号优缺点表：市面上主流的生图、生视频型号各自长在哪、短在哪，按用户这句话的标签排出谁更合适。

数据在 market.json，每个型号一条，每条结论都带出处。表里有三种证据，分开记、分开说：
- 盲测榜（arena）：公开的两两盲选榜单上的名次。只说明「大家更爱看谁出的」，不分画风。
- 资料上的说法（styles、needs、pros、cons）：厂商文档和提示词教程里写的。不是实测。
- 本平台实测：主要在成绩表里，由 choose.py 拿来用。实测和资料冲突时听实测的。
  成绩表管不到的几格（比如「改图留不留得住原图里的人」）记在每条的 measured 里，写明试了几条。

没接进本平台的型号也在表里：这样能告诉用户「市面上最合适的是谁、平台里现在能用的最合适的是谁」。

每条还可以有 aliases：用户点名这个型号时的叫法。话里点了名的，choose.py 会优先用它。
点没点名由做判断的大模型看整段对话来定（model_names 把这张表写进它的提示词）；
下面按叫法去找的 model_preferences 只在大模型都没回来、改由本机兜底时用。
"""

from __future__ import annotations

import json
import re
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


MODEL_IDS: tuple[str, ...] = tuple(entry["id"] for entry in load_market())


def model_names() -> str:
    """写进提示词的型号表：英文名、正式名字、是出图还是出视频、平时怎么叫。"""
    lines = []
    for entry in load_market():
        makes = "出视频" if any(capability in ("t2v", "i2v") for capability in entry["capabilities"]) else "出图"
        called = f"，也叫 {'、'.join(entry['aliases'])}" if entry.get("aliases") else ""
        lines.append(f"  {entry['id']}：{entry['name']}，{makes}{called}")
    return "\n".join(lines)


def name_of(ids: list[str]) -> str:
    """几个型号的正式名字，连成一句。"""
    return "、".join(entry["name"] for entry in load_market() if entry["id"] in ids)


def market_id_of(provider_id: str) -> str:
    """本平台的型号 id → 优缺点表里的 id。表里没有就回空字符串。"""
    return next((entry["id"] for entry in load_market() if provider_id in entry.get("provider_ids", [])), "")


@lru_cache(maxsize=1)
def _model_aliases() -> tuple[re.Pattern, dict[str, list[str]]]:
    aliases: dict[str, list[str]] = {}
    for entry in load_market():
        for alias in entry.get("aliases", []):
            aliases.setdefault(alias.lower(), []).append(entry["id"])
    aliases["chatgpt"] = aliases["gpt"]
    aliases["gpt image 2"] = aliases["gpt"]
    aliases["gpt-image-2"] = aliases["gpt"]
    pattern = "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
    return re.compile(rf"(?<![a-z0-9])(?:{pattern})(?![a-z0-9])", re.I), aliases


_AVOID = re.compile(r"(?:不要|不用|别|不想|不要再|不许|禁止|排除|别再|不再|不选|不要选|不使用|换掉)(?:使用|用|选|拿|考虑)?\s*$")
_PICK = re.compile(r"(?:使用|改用|换用|换成|改成|用|拿|选|指定|首选|优先|交给|请|让|模型[是为：:]?)\s*$")
QUOTED = re.compile(r'「[^」]*」|“[^”]*”|‘[^’]*’|《[^》]*》|"[^"]*"')


def model_preferences(text: str) -> tuple[list[str], list[str], str]:
    """返回点选、排除的型号和去掉选型指令后的内容。一个别名可对应多个能力。

    只把有选型语境的称呼当作型号。后一次点选覆盖前一次，禁用持续到用户明确重新启用。
    """
    pattern, aliases = _model_aliases()
    visible = QUOTED.sub(lambda match: "#" * len(match[0]), text)
    picked, blocked, edits = [], [], []
    last_end = 0
    last_negative = False
    for match in pattern.finditer(visible):
        left, right = visible[last_end:match.start()], visible[match.end():].lstrip()
        alias = match[0].lower()
        reject = _AVOID.search(left)
        select = _PICK.search(left)
        linked = bool(edits and re.fullmatch(r"\s*(?:和|、|或者?|以及|/)\s*", left))
        suffix = re.match(r"(?:不要用|不用|别用|不要了|别选|排除)", right)
        negative = bool(reject or suffix or (linked and last_negative))
        if not negative:
            if re.match(r"(?:的)?(?:标志|商标|图标|名字|名称|字样|海报|logo|发布会|产品照|宣传图|照片)", right, re.I):
                continue
            if not select and not linked and not (
                re.search(r"(?:^|[；，,。])\s*$", left)
                and re.match(r"(?:帮我|给我|来)?(?:出图|画|生成|生图|做视频|出视频|模型)", right)
            ):
                continue
            if alias in ("香蕉", "banana", "海螺") and not linked and not re.match(
                r"(?:模型|来画|画|生图|出图|生成|出视频|跑|帮我画|$)", right
            ):
                continue
        ids = aliases[alias]
        if negative:
            picked = [item for item in picked if item not in ids]
            blocked.extend(item for item in ids if item not in blocked)
        else:
            blocked = [item for item in blocked if item not in ids]
            picked = list(dict.fromkeys([*(picked if linked else []), *ids]))
        prefix = reject or select
        start = last_end + prefix.start() if prefix else (last_end if linked else match.start())
        last_end = match.end()
        if suffix:
            last_end = len(visible) - len(right) + suffix.end()
        elif negative and visible[last_end:].startswith("了"):
            last_end += 1
        edits.append((start, last_end))
        last_negative = negative
    for start, end in reversed(edits):
        text = text[:start] + text[end:]
    return picked, blocked, text.strip(" ，,；;。")


def named_in(text: str) -> list[str]:
    return model_preferences(text)[0]


def _arena_bonus(entry: dict, capability: str) -> float:
    place = (entry.get("arena") or {}).get(capability)
    if not place:
        return 0.0
    return next((bonus for limit, bonus in ARENA_TIERS if place["rank"] <= limit), 0.0)


def _long_level(entry: dict, longest: dict[str, int]) -> str | None:
    """「时长长」这一项：平台里能选的，按平台真能选到几秒来定，不按厂商说的。没接进来的才看资料。"""
    seconds = max((longest.get(provider_id, 0) for provider_id in entry.get("provider_ids", [])), default=0)
    if not seconds:
        return (entry.get("needs") or {}).get("long")
    return STRONG if seconds > 10 else WEAK


def _row(entry: dict, capability: str, style: str, needs: list[str], longest: dict[str, int]) -> dict:
    """一个型号对这句话的标签：哪几项强、哪几项弱、哪几项没依据，合起来多少分。"""
    good, fair, bad, unknown, measured = [], [], [], [], []
    score = 0.0
    checks = [("style", style, STYLE_BY_ID, STYLE_WEIGHT)] if style else []
    checks += [("need", need, NEED_BY_ID, 1) for need in needs]
    for group, tag_id, names, weight in checks:
        level = _long_level(entry, longest) if tag_id == "long" else (entry.get("styles" if group == "style" else "needs") or {}).get(tag_id)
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


def rank(capability: str, style: str = "", needs: list[str] | None = None, longest: dict[str, int] | None = None) -> list[dict]:
    """能做这个能力的型号，按合适程度从高到低排。分数一样的，保持表里的先后。longest 是平台里每个型号一次最多能选几秒。"""
    rows = [
        _row(entry, capability, style, needs or [], longest or {})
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
