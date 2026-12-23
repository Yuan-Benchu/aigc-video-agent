"""每个环节离线考了多少分。数都从仓库里存着的成绩文件读，页面和说明文档用的是同一份。"""

from __future__ import annotations

import json
from pathlib import Path

from app.benchmark.store import page_scoreboard
from app.config import PROJECT_ROOT
from app.intent.catalog import FILM_IDS
from app.intent.scenes import BY_ID as SCENE_BY_ID, label_of

INTENT_RESULT = PROJECT_ROOT / "docs" / "intent" / "results" / "claude@claude-opus-5-5+blind.json"
OUTLINE_RESULT = PROJECT_ROOT / "docs" / "outline" / "summary.json"


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _score(name: str, good: int, total: int, detail: str = "") -> dict:
    return {"name": name, "good": good, "total": total, "rate": round(good / total, 3) if total else None, "detail": detail}


def offline_scores() -> dict[str, dict]:
    """{环节: {name 考的是什么, good, total, rate, detail}}。没考过的环节不写。"""
    scores: dict[str, dict] = {}
    if intent := _read(INTENT_RESULT):
        low, high = intent["accuracy_range"]
        scores["intent"] = _score("盲出的考卷，判对的比例", intent["correct"], intent["cases"],
                                  f"95% 把握在 {low:.0%} 到 {high:.0%} 之间")
    if outline := _read(OUTLINE_RESULT):
        now = outline["versions"][outline["current"]]
        before = outline["versions"][outline["before"]]
        scores["outline"] = _score("检查单全过的大纲", now["good"], now["total"],
                                   f"改写法之前是 {before['good']}/{before['total']}")
        if shown := now.get("shots", {}).get("asked"):
            scores["script"] = _score("用户点名要拍的，有镜头拍到的", *shown,
                                      f"改写法之前是 {'/'.join(map(str, before['shots']['asked']))}。{now['script_pairs']} 对镜头里重复的有 {now['script_repeats']} 对")
    # 分镜图是给成片用的，海报这类单张图的成绩不算在这一步
    rows = [row for row in page_scoreboard()["rows"]
            if row["capability"] in ("t2i", "i2i") and set(SCENE_BY_ID[row["scene"]].intents) & set(FILM_IDS)]
    if rows:
        best = {}
        for row in rows:  # 每个场景看最好的那个型号
            if row["scene"] not in best or row["usable_rate"] > best[row["scene"]]["usable_rate"]:
                best[row["scene"]] = row
        scores["frame"] = _score("各场景最好的型号，能直接用的图", sum(row["usable"] for row in best.values()),
                                 sum(row["samples"] for row in best.values()),
                                 "；".join(f"{label_of(scene)} {row['usable']}/{row['samples']}" for scene, row in best.items()))
    return scores
