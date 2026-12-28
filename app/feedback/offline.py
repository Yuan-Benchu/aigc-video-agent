"""每个环节离线考了多少分。数都从仓库里存着的成绩文件读，页面和说明文档用的是同一份。"""

from __future__ import annotations

import json
from pathlib import Path

from app.benchmark.store import page_scoreboard
from app.config import PROJECT_ROOT
from app.intent.brains import RELAY, auto_brains
from app.intent.catalog import FILM_IDS
from app.intent.relay import quick_brains
from app.intent.scenes import BY_ID as SCENE_BY_ID, label_of

INTENT_RESULTS = PROJECT_ROOT / "docs" / "intent" / "results"
OUTLINE_RESULT = PROJECT_ROOT / "docs" / "outline" / "summary.json"
REWRITE_RESULT = PROJECT_ROOT / "docs" / "benchmark" / "rewrite.json"
VIDEO_RESULT = PROJECT_ROOT / "docs" / "benchmark" / "video_writing.json"
FILM_RESULT = PROJECT_ROOT / "docs" / "film" / "joins.json"


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _score(name: str, good: int, total: int, detail: str = "") -> dict:
    return {"name": name, "good": good, "total": total, "rate": round(good / total, 3) if total else None, "detail": detail}


def _intent_score(state) -> dict | None:
    """按自动识别实际选用的做法和型号找历史成绩。只读本地成绩，不请求模型。"""
    if quick := quick_brains(state):
        method = RELAY
        model = f"{' ＋ '.join(brain.model for brain in quick)} → {state.intent_model}"
        label = "两级接力"
    elif brains := auto_brains(state):
        first = brains[0]
        method, model, label = first.id, first.model, first.name
    else:
        method, model, label = "rules", None, "本机规则"

    # 不用配置里的型号拼路径。只匹配这一种做法，排除其他模型代答或中途失败的考卷。
    pattern = f"{method}+blind.json" if method in (RELAY, "rules") else f"{method}@*+blind.json"
    for path in INTENT_RESULTS.glob(pattern):
        try:
            result = _read(path)
            if not result or (result["method"], result["model"], result["paper"]) != (method, model, "blind"):
                continue
            if result.get("answered_by_other_model") or result.get("errors") or not result["cases"]:
                continue
            low, high = result["accuracy_range"]
            return _score(f"{label} 单句意图盲测", result["correct"], result["cases"],
                          f"{model or label}。95% 区间 {low:.0%} 到 {high:.0%}。只考出方案前的分类，未考助手多轮对话")
        except (OSError, ValueError, KeyError, TypeError):
            continue  # 一份成绩文件损坏不影响其他环节
    return None


def _video_score() -> dict | None:
    """同一模型同题成对比较。只用两边都齐的原始题，不拿盲选胜负代替可用性。"""
    try:
        paper = _read(VIDEO_RESULT)
        if not paper or not paper["rows"]:
            return None
        rows = paper["rows"]
        if len({row["id"] for row in rows}) != len(rows):
            return None
        pairs = [(row["arms"]["line"]["usable"], row["arms"]["detail"]["usable"]) for row in rows]
        if any(type(value) is not bool for pair in pairs for value in pair):
            return None
        short, long = (sum(values) for values in zip(*pairs))
        return _score("电商广告，详写版可用率", long, len(pairs),
                      f"{paper['model']} 同题只换写法，短写 {short}/{len(pairs)}。"
                      f"仅详写过 {pairs.count((False, True))}，仅短写过 {pairs.count((True, False))}，"
                      f"都过 {pairs.count((True, True))}，都没过 {pairs.count((False, False))}。不用于跨型号排名")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def offline_scores(state=None) -> dict[str, dict]:
    """{环节: {name 考的是什么, good, total, rate, detail}}。没有对应考卷的环节不写。"""
    scores: dict[str, dict] = {}
    if state is not None and (intent := _intent_score(state)):
        scores["intent"] = intent
    if outline := _read(OUTLINE_RESULT):
        now = outline["versions"][outline["current"]]
        before = outline["versions"][outline["before"]]
        scores["outline"] = _score("旧版大纲流程，检查单全过的大纲", now["good"], now["total"],
                                   f"改写法之前是 {before['good']}/{before['total']}")
        if fresh := outline.get("fresh"):  # 分镜工坊旧流程的第二份新题，未用来改规则
            script, earlier = (fresh["versions"][fresh[which]] for which in ("current", "previous"))
            first = [outline["versions"][outline[which]]["shots"]["asked"] for which in ("previous", "current")]
            scores["script"] = _score("分镜工坊旧流程，用户点名要拍的有几样拍到", *script["shots"]["asked"],
                                      "上一版是 {}/{}；另一份点名更多的题，从 {}/{} 到 {}/{}。".format(*earlier["shots"]["asked"], *first[0], *first[1])
                                      + f"{script['script_pairs']} 对镜头里，字面看着像重复的有 {script['script_repeats']} 对")
    if rewrite := _read(REWRITE_RESULT):
        exam = rewrite["second"]["summary"]  # 第一轮的题改写法时看过，报没看过的第二轮
        usable, total = exam["usable"], exam["total"]
        versus = {pair: "{good} 好 {same} 平 {bad} 差".format(**duel) for pair, duel in exam["duels"].items()}
        scores["prompt"] = _score("历史改写实验，能直接用的图", usable["now"], total,
                                  f"上一版改写是 {usable['before']}/{total}，原话直接出图是 {usable['plain']}/{total}。"
                                  f"两两盲比，比上一版 {versus['now:before']}，比原话 {versus['now:plain']}")
    if video := _video_score():
        scores["clip"] = video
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
