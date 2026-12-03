"""不靠认字的那几项：画质、改图留住原图没有、看图模型裁判（照没照做、画坏没有）。"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.evaluation.adherence import calls_needed, look_with_model
from app.evaluation.edit import measure_edit
from app.evaluation.quality import measure_picture_quality
from app.evaluation.records import judged_before
from app.evaluation.thresholds import apply_rules, load_rules
from app.main import create_app
from tests.evaluation_helpers import box, clip_of, textured_frame

API_KEY = "test-key-not-real"
WAIT_FOR_TASK_SECONDS = 5.0


def failed_quality_lines(frame: np.ndarray) -> set[str]:
    """按仓库里现在的及格线，这张图的画质有哪几条没过。"""
    checks = apply_rules({"quality": measure_picture_quality(clip_of([frame]))}, load_rules(), rigid_subject=False)
    return {check["metric"] for check in checks if not check["passed"]}


def scaled(frame: np.ndarray, gain: float, lift: float = 0.0) -> np.ndarray:
    return np.clip(frame.astype(np.float32) * gain + lift, 0, 255).astype(np.uint8)


# ---- 画质 ----


def test_a_clean_picture_passes_every_quality_line():
    assert failed_quality_lines(textured_frame()) == set()


def test_blur_is_caught_and_not_mistaken_for_an_exposure_problem():
    failed = failed_quality_lines(cv2.GaussianBlur(textured_frame(), (0, 0), 4))

    assert "quality.sharpness_min" in failed
    assert not failed & {"quality.brightness", "quality.overexposed_share"}


def test_sharpness_does_not_depend_on_how_bright_the_picture_is():
    """同一张图调暗一半，边缘还是那么锐：清晰度不该跟着掉。"""
    normal = measure_picture_quality(clip_of([textured_frame()]))["sharpness_min"]
    dimmer = measure_picture_quality(clip_of([scaled(textured_frame(), 0.5)]))["sharpness_min"]

    assert dimmer == pytest.approx(normal, abs=0.05)


def test_too_dark_too_bright_and_washed_out_are_each_caught():
    frame = textured_frame()

    assert "quality.brightness" in failed_quality_lines(scaled(frame, 0.1))
    assert "quality.overexposed_share" in failed_quality_lines(scaled(frame, 3.0, lift=120))
    assert "quality.contrast" in failed_quality_lines(scaled(frame, 0.1, lift=110))


def test_a_blank_picture_fails():
    blank = np.zeros((240, 240, 3), dtype=np.uint8)

    assert {"quality.sharpness_min", "quality.brightness", "quality.contrast"} <= failed_quality_lines(blank)


def test_video_sharpness_is_the_blurriest_frame():
    sharp = textured_frame()
    frames = [sharp, sharp, cv2.GaussianBlur(sharp, (0, 0), 4), sharp]

    result = measure_picture_quality(clip_of(frames))

    assert result["frames_checked"] == 4
    assert result["sharpness_min"] < 0.5
    assert result["blurriest_frame_time"] == pytest.approx(2 / 24, abs=0.01)


# ---- 改图 ----


def test_returning_the_input_unchanged_counts_as_no_edit():
    source = textured_frame()

    result = measure_edit(source, source.copy())

    assert result["changed_share"] == 0.0
    assert result["kept_feature_rate"] > 0.7  # 不到 1：长得一模一样的角分不清谁是谁，会被筛掉


def test_a_local_edit_changes_part_and_keeps_the_rest_recognisable():
    source = textured_frame()
    edited = source.copy()
    edited[:120, :120] = (20, 160, 230)  # 左上角四分之一换成一块纯色

    result = measure_edit(source, edited)

    assert 0.15 < result["changed_share"] < 0.4
    assert result["kept_feature_rate"] > 0.3


def test_a_full_redraw_keeps_almost_nothing_of_the_input():
    result = measure_edit(textured_frame(), textured_frame(seed=7))

    assert result["changed_share"] > 0.3
    assert result["kept_feature_rate"] < 0.05


def test_result_of_another_size_is_still_compared():
    source = textured_frame()
    slightly_smaller = cv2.resize(source, (232, 236), interpolation=cv2.INTER_AREA)

    assert measure_edit(source, slightly_smaller)["changed_share"] < 0.05


# ---- 看图模型裁判 ----


def judge_server(answers: list[str]) -> httpx.MockTransport:
    remaining = list(answers)

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": remaining.pop(0)}}]})

    return httpx.MockTransport(handle)


def test_model_judge_answers_two_separate_questions():
    clip = clip_of([textured_frame(seed) for seed in range(6)])  # 视频：4 帧放进同一个请求
    answers = ["是", "是"]  # 先问照没照做，再问有没有画坏

    result = look_with_model(clip, "一只橘猫", api_key=API_KEY, transport=judge_server(answers))

    assert result["adherence"]["score"] == 1.0
    assert result["defects"]["defect_rate"] == 1.0
    assert result["defects"]["frames_judged"] == 4


def test_calls_are_counted_before_asking():
    assert calls_needed(checklist_length=0) == 2  # 照没照做 1 次，画坏没有 1 次；视频也一样
    assert calls_needed(checklist_length=1, read_text=True) == 4  # 多一条清单问题、再读一遍字


def test_refresh_reuses_earlier_answers_instead_of_asking_again():
    earlier = {"metrics": {"adherence": {"score": 0.5}, "defects": {"defect_rate": 0.0}, "text": {}}}

    judge = judged_before(earlier)

    assert judge(None) == {"adherence": {"score": 0.5}, "defects": {"defect_rate": 0.0}}
    assert judged_before({"metrics": {"text": {}}}) is None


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
        data={"model": "fake", "capability": "t2i", "prompt": "江边的木牌", "request_id": request_id, "seed": "1"},
    ).json()["task"]
    deadline = time.time() + WAIT_FOR_TASK_SECONDS
    while time.time() < deadline:
        if client.get(f"/api/tasks/{created['id']}").json()["task"]["status"] == "succeeded":
            return created["id"]
        time.sleep(0.05)
    raise AssertionError("假接口的生图任务没有按时完成")


def test_every_evaluation_checks_picture_quality_even_without_any_text(client):
    task_id = finished_task(client, "picture-1")

    report = client.post(f"/api/tasks/{task_id}/evaluation").json()["evaluation"]

    checked = {check["metric"] for check in report["checks"]}
    assert {"quality.sharpness_min", "quality.brightness", "quality.contrast"} <= checked
    assert "adherence.score" not in checked  # 没勾「让看图模型判」就不调接口


def test_model_judge_runs_only_when_asked_and_needs_a_key(client):
    task_id = finished_task(client, "picture-2")

    refused = client.post(f"/api/tasks/{task_id}/evaluation", data={"ask_model": "true"})
    assert refused.status_code == 400

    client.app.state.judge_api_key = API_KEY
    client.app.state.judge_transport = judge_server(["是", "否", "否"])  # 照做了；清单那条没做到；没画坏
    report = client.post(
        f"/api/tasks/{task_id}/evaluation", data={"ask_model": "true", "checklist": "木牌上有没有字"}
    ).json()["evaluation"]

    assert report["metrics"]["adherence"]["score"] == 0.5
    assert report["metrics"]["defects"]["defect_rate"] == 0.0
    assert report["inputs"]["checklist"] == ["木牌上有没有字"]
    assert any(check["metric"] == "adherence.score" and not check["passed"] for check in report["checks"])


def test_page_can_ask_whether_the_model_judge_is_usable(client):
    described = client.get("/api/evaluations/model-judge").json()

    assert described == {"available": False, "model": "Qwen/Qwen3-VL-32B-Instruct", "calls": 2}
