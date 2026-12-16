"""人工判定按任务给出，同一条任务里多串目标字不能给调线建议多投几票。"""

from app.evaluation.human import make_verdict, suggest_lines
from app.evaluation.thresholds import Rule, apply_rules


def text_task(number: int, *, bad: bool):
    rules = [
        Rule("text.target.char_accuracy", "字符准确率", "at_least", 0.8),
        Rule("text.target.text_changes", "变字次数", "at_most", 1),
    ]
    targets = [
        {"target": "赤壁", "char_accuracy": 0.2 if bad else 0.9, "text_changes": 0},
        {"target": "周瑜", "char_accuracy": 1.0, "text_changes": 3 if bad else 1},
    ]
    checks = apply_rules({"text": {"targets": targets}}, rules, rigid_subject=False)
    verdict = make_verdict(str(number), good=not bad, problems=["text"] if bad else [], note="", at=0)
    return {"checks": checks}, verdict


def test_multiple_checks_do_not_reach_minimum_without_six_tasks():
    pairs = [text_task(i, bad=i == 0) for i in range(5)]
    assert suggest_lines(pairs) == []


def test_each_metric_counts_the_worst_value_once_per_task():
    pairs = [text_task(i, bad=i % 2 == 0) for i in range(6)]
    suggestions = suggest_lines(pairs + [pairs[0]])
    assert [item["metric"] for item in suggestions] == ["text.target.char_accuracy", "text.target.text_changes"]
    for item in suggestions:
        assert item["samples"] == 6
        assert item["current_agreement"] == item["suggested_agreement"] == 1.0
        assert item["suggested_line"] == item["current_line"]
