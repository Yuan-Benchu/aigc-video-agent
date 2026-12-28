"""场景评测的几个算法。只有算术，不读文件、不调接口。"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from math import comb

from app.evaluation.text import is_watermark
from app.intent.scenes import BY_ID as SCENE_BY_ID
from app.intent.scoring import interval

START_WORTH = 4  # 公开资料给的起点，顶自己测 4 张。测到第 4 张时两边各占一半，越测自己的数越重
START_MIDDLE, START_SPREAD = 0.5, 0.1  # 公开资料再好也只把起点抬到 0.6，再差只压到 0.4：它证明不了在这个场景里好用
CHECKLIST_LINE = 0.75  # 检查单至少对上七成五，才算照要求画了
SAME_MARK = str.maketrans("：，！？（）￥％–—－", ":,!?()¥%---", "「」『』“”\"")  # 全角半角、长短横线当一样；引号是排版用的，不算字


def _plain(text: str) -> str:
    return text.translate(SAME_MARK).lower()


def _appears(target: str, line: str) -> bool:
    """这一行里有没有连着写出 target。两头是数字时，外面不许再接着数字：
    「19.9元」里没有「9.9元」，「满100减200」里没有「满100减20」，这都是写错价格。"""
    left = r"(?<![0-9])(?<![0-9]\.)" if target[0].isdigit() else ""
    right = r"(?![0-9])(?!\.[0-9])" if target[-1].isdigit() else ""
    return re.search(left + re.escape(target) + right, line) is not None


def written(expected: str, lines: list[str]) -> bool:
    """要写的这串字，图上有没有一字不差地写出来。lines 是从图上抄下来的一行行字。

    一个标题常被排成两行，中间还夹着别的小字，抄下来就是断开的几截。所以不要求连着：
    能用抄到的几截首尾相接拼出来，就算写对了。每一截要整个用上，不许从一堆错字里挑字来凑。
    """
    target = "".join(_plain(expected).split())
    if any(_appears(target, "".join(_plain(line).split())) for line in lines):
        return True
    pieces = {piece for line in lines for piece in _plain(line).split()} | {"".join(_plain(line).split()) for line in lines}
    reachable = {0}  # target 的前几个字已经拼出来了
    for start in range(len(target)):
        if start in reachable:
            reachable |= {start + len(piece) for piece in pieces if piece and target.startswith(piece, start)}
    return len(target) in reachable


def most(votes: list[bool]) -> bool:
    """几票里过半才算「是」。"""
    return sum(votes) * 2 > len(votes)


def judge_dimensions(item: dict, rounds: list[dict], quality: bool | None) -> dict[str, bool]:
    """看图模型看了几遍，合成这张图每一项过没过。

    item 是题目（checklist、expected_texts）。rounds 里每一遍有 answers、broken、texts，每一条各自过半才算。
    quality 是本机算的画质。平台盖的「AI 生成」角标不是型号写的字，不算。
    """
    if not rounds:
        return {}
    answers = [most([votes["answers"][index] for votes in rounds]) for index in range(len(item["checklist"]))]
    dimensions = {
        "adherence": sum(answers) / len(answers) >= CHECKLIST_LINE,
        "defects": not most([votes["broken"] for votes in rounds]),
    }
    if quality is not None:
        dimensions["quality"] = quality
    if item["expected_texts"]:
        dimensions["text"] = all(most([written(text, votes["texts"]) for votes in rounds]) for text in item["expected_texts"])
    elif most([any(_plain(text).strip() and not is_watermark(text) for text in votes["texts"]) for votes in rounds]):  # 裁判有时回一个空串
        dimensions["adherence"] = False  # 要求画面里没有字，却冒出字来
    return dimensions


def usable(
    scene_id: str, dimensions: dict[str, bool], *, capability: str = "", expected_texts: list[str] | None = None,
) -> bool:
    """必过项缺结果就不能判可用。只根据任务和题目排除不适用项，不能从缺少的分数反推。"""
    needed = set(SCENE_BY_ID[scene_id].must_pass)
    if capability in ("t2i", "i2i"):
        needed.discard("stability")  # 单张分镜图没有前后帧
    if capability in ("t2i", "t2v"):
        needed.discard("input")  # 文生没有参考图
    if expected_texts == []:
        needed.discard("text")  # 没有指定文字。要求无字却冒出字，仍由 adherence 判错
    return bool(needed) and all(dimensions.get(key) is True for key in needed)


def starting_points(fits: dict[str, float]) -> dict[str, float]:
    """公开资料的分 → 每个型号的起点（0.4 到 0.6）。大家一样就都是 0.5。"""
    low, high = min(fits.values(), default=0.0), max(fits.values(), default=0.0)
    if high == low:
        return {key: START_MIDDLE for key in fits}
    return {key: START_MIDDLE + START_SPREAD * (2 * (fit - low) / (high - low) - 1) for key, fit in fits.items()}


def estimate(start: float, usable_count: int, total: int) -> float:
    """估计可用率 =（4 × 起点 + 自测可用的张数）÷（4 + 自测张数）。没测过就等于起点。"""
    return (START_WORTH * start + usable_count) / (START_WORTH + total)


def own_weight(total: int) -> float:
    """这个估计里，自己测的占几成。"""
    return total / (START_WORTH + total)


def gsb(good: int, same: int, bad: int) -> float | None:
    """(更好 − 更差) ÷ 总数。0 是打平，1 是全赢，−1 是全输。"""
    total = good + same + bad
    return round((good - bad) / total, 3) if total else None


def luck(good: int, bad: int) -> float | None:
    """假设两边其实一样好，靠运气也能赢到这么悬殊的概率（双侧符号检验，平局不算）。小于 0.05 才像是真有差别。"""
    total = good + bad
    if not total:
        return None
    tail = sum(comb(total, count) for count in range(max(good, bad), total + 1)) / 2**total
    return round(min(1.0, 2 * tail), 3)


def scoreboard(samples: Iterable[dict]) -> list[dict]:
    """一条样本一张图或一段视频，汇总成「场景 × 型号」一行。生成失败的也算一条，记成不可用。"""
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for sample in samples:
        groups[sample["scene"], sample["capability"], sample["model"]].append(sample)
    rows = []
    for (scene, capability, model), members in groups.items():
        good = [sample for sample in members if sample["usable"]]
        low, high = interval(len(good), len(members))
        checked: dict[str, int] = defaultdict(int)
        passed: dict[str, int] = defaultdict(int)
        for sample in members:
            for key, ok in sample["dimensions"].items():
                checked[key] += 1
                passed[key] += ok
        unit = "credits" if any("credits" in sample for sample in members) else "yuan"  # LibTV 的按积分收。积分不折成元，各写各的
        spent = sum(sample[unit] for sample in members)
        delivered = sum(sample["status"] == "succeeded" for sample in members)  # 失败的不收钱，算单价时不能拿来摊薄
        rows.append({
            "scene": scene, "capability": capability, "model": model,
            "samples": len(members), "usable": len(good), "failed": sum(sample["status"] != "succeeded" for sample in members),
            "usable_rate": round(len(good) / len(members), 3), "usable_range": [round(low, 3), round(high, 3)],
            "dimensions": {key: {"checked": checked[key], "passed": passed[key]} for key in checked},
            "yuan_each": None, "yuan_per_usable": None,
            f"{unit}_each": round(spent / delivered, 3) if delivered else None,  # 一张都没出来，就不知道多少钱，不是免费
            # 一张能用的图平均要花多少钱：便宜但十张只有一张能用的，未必真便宜
            f"{unit}_per_usable": round(spent / len(good), 3) if good else None,
            "seconds_each": round(sum(sample["seconds"] or 0 for sample in members) / len(members), 1),
        })
    return sorted(rows, key=lambda row: (row["scene"], row["capability"], -row["usable_rate"], row["yuan_each"] or row.get("credits_each") or 0.0, row["model"]))  # 都一样就按名字排：几条线程抢着存，先后不能当真
