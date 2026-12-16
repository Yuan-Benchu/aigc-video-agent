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
    """对照组不许跟着考卷改。分数变了，说明有人动了它。"""
    single = sum(classify_by_keywords(case["text"])["intent"] == case["expected"] for case in load("cases.json"))
    turns = sum(
        classify_by_keywords(join_turns(case.get("history") or [], case["text"]))["intent"] == case["expected"]
        for case in load("turns.json")
    )
    assert (single, turns) == (33, 8)


def test_holdout_papers_are_well_formed_and_share_no_sentence_with_the_old_material():
    holdout, holdout_turns = load("holdout.json"), load("holdout_turns.json")
    assert Counter(case["expected"] for case in holdout) == Counter({intent: 7 for intent in INTENT_IDS})
    assert all(case["expected"] in INTENT_IDS for case in holdout_turns)
    ids = [case["id"] for case in holdout + holdout_turns]
    assert len(ids) == len(set(ids))

    def sentences(cases):
        found = {case["text"] for case in cases}
        return found | {turn["text"] for case in cases for turn in case.get("history", []) if turn["role"] == "user"}

    examples = json.loads((PROJECT_ROOT / "app" / "intent" / "examples.json").read_text(encoding="utf-8"))
    seen = sentences(load("cases.json")) | sentences(load("turns.json")) | {item["text"] for item in examples}
    assert not sentences(holdout + holdout_turns) & seen
