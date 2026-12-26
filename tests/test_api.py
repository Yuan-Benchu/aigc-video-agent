"""从页面的角度测一遍后端接口：型号清单、选型号建任务、没填密钥的型号被拒绝。

用 FastAPI 自带的测试客户端，后端在测试进程里跑，不占端口、不联网。
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

WAIT_FOR_TASK_SECONDS = 5.0


def settings_for(tmp_path: Path, **keys: str) -> Settings:
    return Settings(
        data_dir=tmp_path, poll_interval_seconds=0.1, task_deadline_seconds=60.0, **keys
    )


@pytest.fixture
def client_without_keys(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        yield client


def models_by_id(client: TestClient) -> dict:
    return {model["id"]: model for model in client.get("/api/meta").json()["models"]}


def test_without_keys_only_the_fake_model_is_usable(client_without_keys):
    models = models_by_id(client_without_keys)

    assert models["fake"]["available"] is True
    assert models["siliconflow-kolors"]["missing_settings"] == ["SILICONFLOW_API_KEY"]
    assert models["siliconflow-minimax-h3"]["available"] is False
    assert models["bailian-wan3-video"]["missing_settings"] == [
        "BAILIAN_API_KEY",
        "BAILIAN_WORKSPACE_ID",
    ]


def test_filled_keys_make_the_real_models_usable(tmp_path):
    settings = settings_for(
        tmp_path,
        siliconflow_api_key="k1",
        bailian_api_key="k2",
        bailian_workspace_id="ws",
        openai_api_key="k3",
    )
    with TestClient(create_app(settings)) as client:
        # LibTV 的型号没有密钥可填，要在页面上连好账号才能用
        assert all(model["available"] for model in models_by_id(client).values() if not model["not_ready"])


def test_meta_never_contains_a_key(tmp_path):
    settings = settings_for(tmp_path, siliconflow_api_key="secret-value-123")
    with TestClient(create_app(settings)) as client:
        assert "secret-value-123" not in client.get("/api/meta").text


def test_paid_video_models_list_their_price_and_default_to_the_cheapest(client_without_keys):
    wan = models_by_id(client_without_keys)["bailian-wan3-video"]
    text_to_video = next(item for item in wan["capabilities"] if item["value"] == "t2v")
    defaults = {field["name"]: field["default"] for field in text_to_video["params"]}

    assert wan["yuan_per_second"] == {"480P": 0.3, "720P": 0.6}
    assert defaults["resolution"] == "480P"
    assert defaults["duration"] == 2


def test_paid_image_models_tell_the_page_their_price_per_image(client_without_keys):
    models = models_by_id(client_without_keys)

    assert models["fake"]["yuan_per_image"] == 0
    assert models["siliconflow-kolors"]["yuan_per_image"] == 0
    assert models["siliconflow-z-image-turbo"]["yuan_per_image"] == 0.1
    assert models["bailian-wan27-image-pro"]["yuan_per_image"] == 0.5
    assert models["bailian-qwen-image-2"]["missing_settings"] == [
        "BAILIAN_API_KEY",
        "BAILIAN_WORKSPACE_ID",
    ]


def test_page_script_is_always_rechecked_so_the_price_on_the_button_is_never_stale(
    client_without_keys,
):
    response = client_without_keys.get("/form.js")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"
    assert "yuan_per_image" in response.text


def test_the_first_usable_model_for_every_capability_is_free(client_without_keys):
    """页面默认选每个能力下排在最前面的型号，它必须是假接口，不能是收费的。"""
    models = client_without_keys.get("/api/meta").json()["models"]

    assert models[0]["id"] == "fake"
    assert models[0]["yuan_per_image"] == 0 and models[0]["yuan_per_second"] == {}


def test_task_for_a_model_without_key_is_rejected_before_anything_is_sent(client_without_keys):
    response = client_without_keys.post(
        "/api/tasks",
        data={
            "model": "bailian-wan3-video",
            "capability": "t2v",
            "prompt": "一只猫",
            "request_id": "req-no-key",
        },
    )

    assert response.status_code == 400
    assert "不能用" in response.json()["detail"]
    assert client_without_keys.get("/api/tasks").json()["tasks"] == []


def test_fake_model_generates_an_image_end_to_end(client_without_keys):
    created = client_without_keys.post(
        "/api/tasks",
        data={
            "model": "fake",
            "capability": "t2i",
            "prompt": "一只猫",
            "seed": "7",
            "request_id": "req-fake",
        },
    ).json()
    task_id = created["task"]["id"]

    deadline = time.monotonic() + WAIT_FOR_TASK_SECONDS
    task = created["task"]
    while task["status"] != "succeeded" and time.monotonic() < deadline:
        time.sleep(0.05)
        task = client_without_keys.get(f"/api/tasks/{task_id}").json()["task"]

    assert task["status"] == "succeeded"
    assert task["provider"] == "fake"
    assert client_without_keys.get(task["result_url"]).status_code == 200
    assert client_without_keys.get(task["meta_url"]).json()["seed"] == 7


def test_reusing_a_request_id_for_another_prompt_is_a_conflict(client_without_keys):
    form = {"model": "fake", "capability": "t2i", "prompt": "一只猫", "request_id": "req-reused"}
    assert client_without_keys.post("/api/tasks", data=form).status_code == 200
    assert client_without_keys.post("/api/tasks", data=form).json()["created"] is False

    response = client_without_keys.post("/api/tasks", data={**form, "prompt": "一只狗"})

    assert response.status_code == 409
    assert "提示词" in response.json()["detail"]


def test_line_breaks_are_counted_the_way_the_page_counts_them(client_without_keys):
    """浏览器交表单会把一个换行变成两个字符。不改回来，页面上没超长的提示词，到后端就超了。"""
    form = {"model": "fake", "capability": "t2i", "prompt": "第一段\r\n第二段\r\n第三段", "request_id": "line-breaks"}
    assert client_without_keys.post("/api/tasks", data=form).json()["task"]["prompt"] == "第一段\n第二段\n第三段"


def test_people_never_meet_the_practice_model(tmp_path, monkeypatch):
    """画假图的接口只给测试用。给人用的平台里没有它：不在清单里，交不进去，以前画的假图也不摆出来。"""
    from app.config import Settings
    from app.main import create_app

    def opened(**keys):
        return TestClient(create_app(Settings(data_dir=tmp_path, poll_interval_seconds=0.05, task_deadline_seconds=60.0, **keys)))

    with opened() as testing:
        testing.post("/api/tasks", data={"model": "fake", "capability": "t2i", "prompt": "猫", "request_id": "r"})
        assert [task["provider"] for task in testing.get("/api/tasks").json()["tasks"]] == ["fake"]
    monkeypatch.delenv("PRACTICE_MODEL")
    with opened(siliconflow_api_key="k", openai_api_key="k") as client:
        meta = client.get("/api/meta").json()
        assert "fake" not in [model["id"] for model in meta["models"]]
        # 先选好的是真型号：图用场景评测里能用的最多、又最便宜的，视频用填了密钥的那家
        assert meta["usual_models"] == {"t2i": "openai-gpt-image-2-low", "i2i": "openai-gpt-image-2-low", "t2v": "siliconflow-minimax-h3", "i2v": "siliconflow-minimax-h3"}
        assert client.post("/api/tasks", data={"model": "fake", "capability": "t2i", "prompt": "猫", "request_id": "r2"}).status_code == 400
        assert client.get("/api/tasks").json()["tasks"] == []
    with opened() as nothing_filled_in:
        assert set(nothing_filled_in.get("/api/meta").json()["usual_models"].values()) == {""}
