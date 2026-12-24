"""分镜脚本（拆出来的文字）先查四件不用人看也知道的事：有没有两镜差不多一个样，相邻两镜的远近有没有变化，
大纲里要拍的每一格、用户点名要拍的每一样，有没有镜头拍到。

后两件看的是每一镜标着的 covers 和 named。covers 是拆镜头的模型自己标的，只到整格：一格里写了三件事只拍了两件，要靠 named 一样样对。
named 另请一家照着原文核过（checker.py）；没核成的时候，也只是拆镜头的模型自己记的。

故事讲得好不好，这里判不了，要靠大纲的检查单（docs/outline）和人改没改（feedback/metrics.py）。
"""

from __future__ import annotations

from itertools import combinations

from app.intent.offline import likeness
from app.intent.outline import MENTION_LINE, labels_to_shoot, mentioned
from app.storyboard.checker import written_in

# 两镜的画面描述像到这个程度，就当成重复。怎么定的：docs/outline/README.md「分镜重复的线」
REPEAT_LINE = 0.6
# 自己写的镜头没有单独标景别，远近有没有变化查不出来，就不说
NOTHING_WRONG = {True: "画面没有重复，相邻镜头的远近都有变化。", False: "画面没有重复。"}


def filmed_in(shot: dict, named: list[str]) -> list[str]:
    """用户点名要拍的，这一镜拍到了哪几样：这一镜记着拍了它，或者原样写着这几个字（人后来自己补的）。

    人改这一镜时把它改没了的不算：刚拆出来那一版提到了，现在没提。
    """
    text, draft = shot["scene"] + shot["motion"], shot.get("draft") or {}
    drafted = draft.get("scene", "") + draft.get("motion", "")

    def filmed(item: str) -> bool:
        edited_out = mentioned(item, drafted) >= MENTION_LINE > mentioned(item, text)
        return written_in(item, shot) or (item in shot.get("named", []) and not edited_out)

    return [item for item in named if filmed(item)]


def check_script(shots: list[dict], kind: str = "", outline: str = "", named: list[str] | None = None, checked: bool = False) -> dict:
    """回：重复的镜头对、景别没变的相邻镜头对、没有镜头拍到的大纲格子和点名的东西，和给人看的几句话。

    named 是用户点名要拍的，拆镜头时定下来的（planner.py）。自己写的镜头、早先拆的项目没有这份清单，不查。
    checked 是点名的有没有另请人核过。核过、又都没毛病时写出来：不写，人分不清是核过没事，还是压根没人核。
    """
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
    filmed = {item for shot in shots for item in filmed_in(shot, named or [])}
    if missing := [item for item in named or [] if item not in filmed]:
        words.append(f"你点名的「{'」「'.join(missing)}」没有镜头拍到，在合适的那一镜里写上。")
    if not words:
        words = [NOTHING_WRONG[all(shot.get("shot_size") for shot in shots)]] if len(shots) > 1 else []
        if named and checked and not any(_edited(shot) for shot in shots):
            words.append(f"你点名的 {len(named)} 样，另请一家模型对着镜头原文核过，没有漏的。")
    return {
        "pairs": len(scored),
        "repeats": [{"shots": [left, right], "likeness": score} for left, right, score in repeats],
        "repeat_rate": round(len(repeats) / len(scored), 3) if scored else 0.0,
        "most_alike": max((score for _, _, score in scored), default=0.0),
        "same_size": [list(pair) for pair in same_size],
        "uncovered": uncovered,
        "named_missing": missing,
        "passed": not repeats and not same_size and not uncovered and not missing,
        "words": words,
    }


def _edited(shot: dict) -> bool:
    """刚拆出来以后，人改没改过这一镜。改过的字，核对的模型没看过。"""
    return any(shot[name] != text for name, text in (shot.get("draft") or {}).items())


def _size(shots: list[dict], index: int) -> str:
    return next(shot["shot_size"] for shot in shots if shot["index"] == index)
