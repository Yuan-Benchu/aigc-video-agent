"""成绩表和人工判定：按型号汇总、评测和人对不对得上、及格线往哪儿挪。"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.evaluation.human import InvalidVerdict, make_verdict, measure_agreement, suggest_lines
from app.evaluation.summary import Entry, dimension_of, dimension_results, summarize
from app.main import create_app
from tests.evaluation_helpers import box

WAIT_FOR_TASK_SECONDS = 5.0


def check(metric: str, value: float, line: float = 0.5, keep: str = "at_least") -> dict:
    passed = value >= line if keep == "at_least" else value <= line
    return {"metric": metric, "label": metric, "value": value, "keep": keep, "line": line, "passed": passed}


def report(*checks: dict, text_score: float | None = None) -> dict:
    targets = [{"target": "赤壁", "text_v_score": text_score}] if text_score is not None else []
    return {
        "checks": list(checks),
        "passed": all(item["passed"] for item in checks),
        "metrics": {"text": {"targets": targets}},
    }


def verdict(task_id: str, *problems: str) -> dict:
    return make_verdict(task_id, good=not problems, problems=list(problems), note="", at=0.0)


# ---- 方面 ----


def test_each_metric_belongs_to_one_dimension():
    assert dimension_of("quality.sharpness_min") == "quality"
    assert dimension_of("defects.defect_rate") == "defects"
    assert dimension_of("shared_region.sharpness_retention_min") == "stability"
    assert dimension_of("shared_region.color_similarity_min") == "stability"
    assert dimension_of("temporal.abrupt_count") == "stability"
    assert dimension_of("text.target.char_accuracy") == "text"
    assert dimension_of("consistency.first_frame_ssim") == "input"
    assert dimension_of("edit.kept_feature_rate") == "input"
    assert dimension_of("adherence.score") == "adherence"
    assert dimension_of("something.else") is None


def test_a_dimension_passes_only_when_all_its_lines_pass():
    result = dimension_results(
        report(check("text.target.char_accuracy", 1.0), check("text.target.stability", 0.2), check("temporal.x", 0.9))
    )

    assert result == {"text": False, "stability": True}


# ---- 成绩表 ----


def test_summary_counts_per_model_and_per_dimension():
    entries = [
        Entry("a", "型号甲", report(check("text.target.char_accuracy", 1.0), text_score=100.0)),
        Entry("b", "型号甲", report(check("text.target.char_accuracy", 0.2), text_score=20.0)),
        Entry("c", "型号乙", report(check("shared_region.sharpness_retention_min", 0.9))),
    ]

    rows = {row["group"]: row for row in summarize(entries)}

    assert rows["型号甲"]["samples"] == 2
    assert rows["型号甲"]["all_passed"] == 1
    assert rows["型号甲"]["dimensions"] == {"text": {"checked": 2, "passed": 1}}
    assert rows["型号甲"]["text_v_score_mean"] == 60.0
    # 没查过文字的型号，文字那一栏不出现，而不是写成 0 条过
    assert rows["型号乙"]["dimensions"] == {"stability": {"checked": 1, "passed": 1}}
    assert rows["型号乙"]["text_v_score_mean"] is None


# ---- 人工判定 ----


def test_verdict_must_say_what_is_wrong():
    with pytest.raises(InvalidVerdict):
        make_verdict("t", good=False, problems=[], note="", at=0.0)
    with pytest.raises(InvalidVerdict):
        make_verdict("t", good=True, problems=["text"], note="", at=0.0)
    with pytest.raises(InvalidVerdict):
        make_verdict("t", good=False, problems=["不存在的方面"], note="", at=0.0)


def test_agreement_separates_false_alarms_from_misses():
    pairs = [
        (report(check("text.target.char_accuracy", 1.0)), verdict("对的")),
        (report(check("text.target.char_accuracy", 0.2)), verdict("误报")),  # 评测说不过，人说好
        (report(check("text.target.char_accuracy", 1.0)), verdict("漏报", "text")),  # 评测说过，人说字不对
        (report(check("text.target.char_accuracy", 0.1)), verdict("抓对了", "text")),
    ]

    result = measure_agreement(pairs)

    assert result["overall"]["agreement"] == 0.5
    assert result["overall"]["false_alarms"] == ["误报"]
    assert result["overall"]["missed"] == ["漏报"]
    assert result["dimensions"]["text"]["label"] == "文字"
    assert result["dimensions"]["text"]["agreed"] == 2


def test_problem_in_another_dimension_does_not_count_against_this_one():
    """人说「画质不好」，文字那一项评测说过了：文字这个方面两边是一致的。"""
    pairs = [(report(check("text.target.char_accuracy", 1.0)), verdict("t", "quality"))]

    result = measure_agreement(pairs)

    assert result["dimensions"]["text"]["agreement"] == 1.0
    assert result["overall"]["missed"] == ["t"]  # 整体上评测放过了一条人说不好的


def test_line_is_moved_to_where_it_agrees_best_with_people():
    # 人觉得 0.7 以下就是糊了，现在的线在 0.5，所以 0.6 那几条被漏掉
    values = [(0.95, False), (0.9, False), (0.85, False), (0.6, True), (0.62, True), (0.3, True)]
    pairs = [
        (report(check("shared_region.sharpness_retention_min", value)), verdict(f"t{number}", *(["stability"] if bad else [])))
        for number, (value, bad) in enumerate(values)
    ]

    (suggestion,) = suggest_lines(pairs)

    assert suggestion["current_agreement"] == pytest.approx(4 / 6, abs=0.001)
    assert suggestion["suggested_agreement"] == 1.0
    assert 0.62 < suggestion["suggested_line"] < 0.85


def test_no_suggestion_without_enough_labels_or_without_both_kinds():
    few = [(report(check("temporal.x", 0.9)), verdict("a")), (report(check("temporal.x", 0.1)), verdict("b", "stability"))]
    all_good = [(report(check("temporal.x", 0.5 + number / 20)), verdict(f"t{number}")) for number in range(8)]

    assert suggest_lines(few) == []
    assert suggest_lines(all_good) == []


def test_a_line_that_already_agrees_is_left_where_it_is():
    values = [(0.9, False), (0.8, False), (0.7, False), (0.3, True), (0.2, True), (0.1, True)]
    pairs = [
        (report(check("temporal.x", value)), verdict(f"t{number}", *(["stability"] if bad else [])))
        for number, (value, bad) in enumerate(values)
    ]

    (suggestion,) = suggest_lines(pairs)

    assert suggestion["suggested_line"] == suggestion["current_line"] == 0.5


# ---- 接口 ----


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(data_dir=tmp_path, poll_interval_seconds=0.1, task_deadline_seconds=60.0)
    with TestClient(create_app(settings)) as test_client:
        test_client.app.state.ocr_engine = lambda frame: [box("赤壁")]
        yield test_client


def finished_task(client: TestClient, request_id: str) -> str:
    created = client.post(
        "/api/tasks",
        data={"model": "fake", "capability": "t2i", "prompt": "测试", "request_id": request_id, "seed": "1"},
    ).json()["task"]
    deadline = time.time() + WAIT_FOR_TASK_SECONDS
    while time.time() < deadline:
        if client.get(f"/api/tasks/{created['id']}").json()["task"]["status"] == "succeeded":
            return created["id"]
        time.sleep(0.05)
    raise AssertionError("假接口的生图任务没有按时完成")


def test_verdict_is_saved_listed_and_can_be_changed(client):
    task_id = finished_task(client, "verdict-1")

    saved = client.post(f"/api/tasks/{task_id}/verdict", data={"good": "false", "problems": "text,quality", "note": "字写错了"})
    assert saved.status_code == 200
    assert saved.json()["verdict"]["problems"] == ["quality", "text"]

    client.post(f"/api/tasks/{task_id}/verdict", data={"good": "true"})
    listed = client.get("/api/verdicts").json()
    assert listed["verdicts"][task_id]["good"] is True
    assert {"key": "text", "label": "文字"} in listed["dimensions"]


def test_bad_verdict_is_refused_and_unknown_task_is_404(client):
    task_id = finished_task(client, "verdict-2")

    assert client.post(f"/api/tasks/{task_id}/verdict", data={"good": "false"}).status_code == 400
    assert client.post("/api/tasks/nope/verdict", data={"good": "true"}).status_code == 404


def test_summary_groups_by_model_and_compares_with_people(client):
    first = finished_task(client, "summary-1")
    second = finished_task(client, "summary-2")
    client.post(f"/api/tasks/{first}/evaluation", data={"expected_text": "赤壁"})
    client.post(f"/api/tasks/{second}/evaluation", data={"expected_text": "周瑜"})
    client.post(f"/api/tasks/{first}/verdict", data={"good": "true"})
    client.post(f"/api/tasks/{second}/verdict", data={"good": "false", "problems": "text"})

    summary = client.get("/api/evaluations/summary").json()

    (row,) = summary["models"]
    assert row["samples"] == 2
    assert row["all_passed"] == 1
    assert row["dimensions"]["text"] == {"checked": 2, "passed": 1}
    assert summary["agreement"]["overall"]["agreement"] == 1.0
    assert summary["line_suggestions"] == []  # 只标了两条，不够给调线建议


def test_summary_without_any_verdict_has_no_agreement(client):
    task_id = finished_task(client, "summary-3")
    client.post(f"/api/tasks/{task_id}/evaluation", data={"expected_text": "赤壁"})

    summary = client.get("/api/evaluations/summary").json()

    assert summary["agreement"] is None
    assert client.get(f"/api/tasks/{task_id}/evaluation").json()["evaluation"]["inputs"] == {
        "expected_texts": ["赤壁"],
        "rigid_subject": False,
        "checklist": [],
    }
