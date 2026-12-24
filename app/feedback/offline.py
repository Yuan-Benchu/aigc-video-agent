"""每个环节离线考了多少分。数都从仓库里存着的成绩文件读，页面和说明文档用的是同一份。"""

from __future__ import annotations

import json
from pathlib import Path

from app.benchmark.store import page_scoreboard
from app.config import PROJECT_ROOT
from app.intent.catalog import FILM_IDS
from app.intent.scenes import BY_ID as SCENE_BY_ID, label_of

INTENT_RESULT = PROJECT_ROOT / "docs" / "intent" / "results" / "relay+blind.json"  # 页面自动模式用的两级接力
OUTLINE_RESULT = PROJECT_ROOT / "docs" / "outline" / "summary.json"
REWRITE_RESULT = PROJECT_ROOT / "docs" / "benchmark" / "rewrite.json"
FILM_RESULT = PROJECT_ROOT / "docs" / "film" / "joins.json"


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
        if fresh := outline.get("fresh"):  # 页面上现在这一版只在第二份新题上考过；那一份出好就冻住，没拿来改过规矩
            script, earlier = (fresh["versions"][fresh[which]] for which in ("current", "previous"))
            first = [outline["versions"][outline[which]]["shots"]["asked"] for which in ("previous", "current")]
            scores["script"] = _score("用户点名要拍的，有镜头拍到的", *script["shots"]["asked"],
                                      "上一版是 {}/{}；另一份点名更多的题，从 {}/{} 到 {}/{}。".format(*earlier["shots"]["asked"], *first[0], *first[1])
                                      + f"{script['script_pairs']} 对镜头里，字面看着像重复的有 {script['script_repeats']} 对")
    if rewrite := _read(REWRITE_RESULT):
        exam = rewrite["second"]["summary"]  # 第一轮的题改写法时看过，报没看过的第二轮
        usable, total = exam["usable"], exam["total"]
        versus = {pair: "{good} 好 {same} 平 {bad} 差".format(**duel) for pair, duel in exam["duels"].items()}
        scores["prompt"] = _score("改写以后出的图，能直接用的", usable["now"], total,
                                  f"上一版改写是 {usable['before']}/{total}，原话直接出图是 {usable['plain']}/{total}。"
                                  f"两两盲比，比上一版 {versus['now:before']}，比原话 {versus['now:plain']}")
    if film := _read(FILM_RESULT):
        alike, others = ([row for row in film["joins"] if bool(row["differs"]) is differs] for differs in (False, True))
        same, before = (sum(row[way]["same"] for row in alike if way in row) for way in ("new", "old"))
        total = sum(row["old"]["frames"] for row in alike)
        scores["film"] = _score("规格一样的几段接成一条，和原片一模一样的帧", same, total,
                                f"以前逐帧重写是 {before}/{total}。规格不一样的 {len(others)} 种接法，先停下来问的 {sum(bool(row['asked']) for row in others)} 种")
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
