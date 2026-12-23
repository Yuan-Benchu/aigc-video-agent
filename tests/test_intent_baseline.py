"""冻结的关键词对照组，和没参与过调规则的新题。不联网。"""

import json
from collections import Counter

from app.config import PROJECT_ROOT
from app.intent.baseline import classify_by_keywords, join_turns
from app.intent.catalog import INTENT_IDS

DOCS = PROJECT_ROOT / "docs" / "intent"


def load(name):
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def test_frozen_keyword_table_still_gets_its_first_exam_scores():
    """对照组不许跟着考卷改。分数变了，说明有人动了它。

    2026-12-23 类别从 8 类加到 10 类：这份卷添了短剧、其他成片和一道广告题，ad-3 的答案改成短剧。
    对照组不认识新加的两类，在 70 道题上是 32（原来是 56 道题里的 33）。"""
    single = sum(classify_by_keywords(case["text"])["intent"] == case["expected"] for case in load("cases.json"))
    turns = sum(
        classify_by_keywords(join_turns(case.get("history") or [], case["text"]))["intent"] == case["expected"]
        for case in load("turns.json")
    )
    assert (single, turns) == (32, 8)


def test_holdout_papers_are_well_formed_and_share_no_sentence_with_the_old_material():
    holdout, holdout_turns = load("holdout.json"), load("holdout_turns.json")
    old_kinds = [intent for intent in INTENT_IDS if intent not in ("short_drama", "film")]
    # 出这份卷时还没有短剧这一类。12-23 按新表重标，有两道广告题其实是短剧
    assert Counter(case["expected"] for case in holdout) == Counter({**{kind: 7 for kind in old_kinds}, "ad_video": 5, "short_drama": 2})
    assert all(case["expected"] in INTENT_IDS for case in holdout_turns)
    ids = [case["id"] for case in holdout + holdout_turns]
    assert len(ids) == len(set(ids))

    def sentences(cases):
        found = {case["text"] for case in cases}
        return found | {turn["text"] for case in cases for turn in case.get("history", []) if turn["role"] == "user"}

    examples = json.loads((PROJECT_ROOT / "app" / "intent" / "examples.json").read_text(encoding="utf-8"))
    seen = sentences(load("cases.json")) | sentences(load("turns.json")) | {item["text"] for item in examples}
    assert not sentences(holdout + holdout_turns) & seen
