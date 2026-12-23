"""分镜脚本（拆出来的文字）先查三件不用人看也知道的事：有没有两镜差不多一个样，相邻两镜的远近有没有变化，
大纲里要拍的每一格有没有镜头拍到。

最后一件看的是拆镜头的模型给每一镜标的 covers。它只能查到整格漏掉：一格里写了三件事只拍了两件，这里看不出来。

故事讲得好不好，这里判不了，要靠大纲的检查单（docs/outline）和人改没改（feedback/metrics.py）。
"""

from __future__ import annotations

from itertools import combinations

from app.intent.offline import likeness
from app.intent.outline import labels_to_shoot

# 两镜的画面描述像到这个程度，就当成重复。怎么定的：docs/outline/README.md「分镜重复的线」
REPEAT_LINE = 0.6
# 自己写的镜头没有单独标景别，远近有没有变化查不出来，就不说
NOTHING_WRONG = {True: "画面没有重复，相邻镜头的远近都有变化。", False: "画面没有重复。"}


def check_script(shots: list[dict], kind: str = "", outline: str = "") -> dict:
    """回：重复的镜头对、景别没变的相邻镜头对、没有镜头拍到的大纲格子，和给人看的一句话。"""
    scored = [
        (left["index"], right["index"], round(likeness(left["scene"], right["scene"]), 2))
        for left, right in combinations(shots, 2)
    ]
    repeats = [item for item in scored if item[2] >= REPEAT_LINE]
    same_size = [
        (left["index"], right["index"])
        for left, right in zip(shots, shots[1:])
        if left.get("shot_size") and left.get("shot_size") == right.get("shot_size")
    ]
    covered = {label for shot in shots for label in shot.get("covers", [])}
    # 一格都没标，是自己写的镜头或者早先拆的，没法拿来对，不乱报
    uncovered = [label for label in labels_to_shoot(kind, outline) if label not in covered] if covered else []
    words = [f"镜头 {left} 和 {right} 的画面差不多，可能重复。" for left, right, _ in repeats]
    words += [f"镜头 {left} 和 {right} 都是{_size(shots, left)}，接在一起会显得没变化。" for left, right in same_size]
    if uncovered:
        words.append(f"大纲里的「{'」「'.join(uncovered)}」没有镜头拍到。")
    return {
        "pairs": len(scored),
        "repeats": [{"shots": [left, right], "likeness": score} for left, right, score in repeats],
        "repeat_rate": round(len(repeats) / len(scored), 3) if scored else 0.0,
        "most_alike": max((score for _, _, score in scored), default=0.0),
        "same_size": [list(pair) for pair in same_size],
        "uncovered": uncovered,
        "passed": not repeats and not same_size and not uncovered,
        "words": words or ([NOTHING_WRONG[all(shot.get("shot_size") for shot in shots)]] if len(shots) > 1 else []),
    }


def _size(shots: list[dict], index: int) -> str:
    return next(shot["shot_size"] for shot in shots if shot["index"] == index)
