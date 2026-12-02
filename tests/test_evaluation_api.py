"""评测接口：对一个生成完的任务打分、存下来、再读出来；没结果的任务评不了。"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.evaluation.routes import split_expected_texts
from app.main import create_app
from tests.evaluation_helpers import box

WAIT_FOR_TASK_SECONDS = 5.0


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(data_dir=tmp_path, poll_interval_seconds=0.1, task_deadline_seconds=60.0)
    with TestClient(create_app(settings)) as test_client:
        # 换成假的认字程序：每帧都说读到了「赤壁」。这样测试不用加载真模型，也不看假接口画了什么
        test_client.app.state.ocr_engine = lambda frame: [box("赤壁")]
        yield test_client


def finished_image_task(client: TestClient) -> str:
    created = client.post(
        "/api/tasks",
        data={"model": "fake", "capability": "t2i", "prompt": "测试", "request_id": "eval-1", "seed": "1"},
    ).json()["task"]
    deadline = time.time() + WAIT_FOR_TASK_SECONDS
    while time.time() < deadline:
        task = client.get(f"/api/tasks/{created['id']}").json()["task"]
        if task["status"] == "succeeded":
            return task["id"]
        time.sleep(0.05)
    raise AssertionError("假接口的生图任务没有按时完成")


def test_evaluating_a_finished_task_returns_and_stores_the_report(client):
    task_id = finished_image_task(client)

    response = client.post(f"/api/tasks/{task_id}/evaluation", data={"expected_text": "赤壁，周瑜"})

    assert response.status_code == 200
    report = response.json()["evaluation"]
    accuracy = {target["target"]: target["char_accuracy"] for target in report["metrics"]["text"]["targets"]}
    assert accuracy == {"赤壁": 1.0, "周瑜": 0.0}
    assert report["passed"] is False
    assert any("周瑜" in problem for problem in report["problems"])
    assert client.get(f"/api/tasks/{task_id}/evaluation").json()["evaluation"] == report


def test_unknown_task_is_404(client):
    assert client.post("/api/tasks/nope/evaluation").status_code == 404
    assert client.get("/api/tasks/nope/evaluation").status_code == 404


def test_task_without_a_result_cannot_be_evaluated(client):
    created = client.post(
        "/api/tasks",
        data={"model": "fake", "capability": "t2i", "prompt": "测试 #审核", "request_id": "eval-2"},
    ).json()["task"]
    time.sleep(0.3)

    response = client.post(f"/api/tasks/{created['id']}/evaluation")

    assert response.status_code == 409


def test_expected_text_is_split_on_commas_and_new_lines():
    assert split_expected_texts("赤壁，周瑜, 208\n 江东 ") == ["赤壁", "周瑜", "208", "江东"]
    assert split_expected_texts("  ") == []
