"""LibTV 的型号接进平台以后：型号清单、积分、没连上时怎么说、选型号时怎么说。不联网，不花积分。"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.connect.libtv import ToolFailed
from app.intent.choose import choose_model
from app.intent.market import load_market
from app.main import create_app
from app.providers.catalog import build_model_listings
from app.providers.libtv import LIBTV_MODELS
from app.tasks.routes import model_to_json
from tests.test_libtv import FakeLibTV

KLING, WAN, HAPPY, H3 = ALL = tuple(model.name for model in LIBTV_MODELS)
CLIP = {"model": KLING, "capability": "t2v", "prompt": "一只猫", "request_id": "req-libtv-1"}


def settings_for(tmp_path: Path, **keys: str) -> Settings:
    return Settings(data_dir=tmp_path, poll_interval_seconds=0.05, task_deadline_seconds=60.0, **keys)


@pytest.fixture()
def libtv() -> FakeLibTV:
    return FakeLibTV(connected=False, create_node=ToolFailed("Error executing tool create_node: INSUFFICIENT_CREDITS: x", False))


@pytest.fixture()
def client(tmp_path, libtv):
    settings = settings_for(tmp_path)
    with TestClient(create_app(settings, build_model_listings(settings, libtv))) as opened:
        yield opened


def listed(client: TestClient) -> dict[str, dict]:
    return {model["id"]: model for model in client.get("/api/meta").json()["models"]}


def models_for(tmp_path: Path, connected: bool, **keys: str) -> list[dict]:
    listings = build_model_listings(settings_for(tmp_path, **keys), FakeLibTV(connected=connected))
    return [model_to_json(listing) for listing in listings]


def test_the_list_shows_credits_apart_from_yuan(client):
    kling = listed(client)[KLING]

    assert kling["credits_per_second"] == {"480p": 12, "1080p": 40}
    assert (kling["yuan_per_second"], kling["yuan_per_image"]) == ({}, 0)
    assert kling["prompt_limit"] == 22_000
    others = [model for name, model in listed(client).items() if name not in ALL]
    assert others and not any(model["credits_per_second"] or model["not_ready"] for model in others)


def test_until_libtv_is_connected_they_are_listed_but_refused(client, libtv):
    for name in ALL:
        model = listed(client)[name]
        assert (model["available"], model["missing_settings"], model["not_ready"]) == (False, [], "先连接 LibTV")

    refused = client.post("/api/tasks", data=CLIP)

    assert refused.status_code == 400 and "先连接 LibTV" in refused.json()["detail"]
    assert client.get("/api/tasks").json()["tasks"] == [] and libtv.calls == []


def test_once_connected_they_work_without_a_restart(client, libtv):
    libtv.connected = True
    assert listed(client)[KLING]["available"]

    task_id = client.post("/api/tasks", data=CLIP).json()["task"]["id"]

    for _ in range(100):
        task = client.get(f"/api/tasks/{task_id}").json()["task"]
        if task["status"] == "failed":
            break
        time.sleep(0.02)
    assert (task["error_kind"], len(libtv.sent("create_node"))) == ("provider", 1)
    assert "积分不够" in task["error_message"]


def test_every_libtv_model_has_its_row_in_the_market_table():
    rows = {provider_id for entry in load_market() for provider_id in entry["provider_ids"]}
    assert set(ALL) <= rows


def test_naming_kling_before_connecting_says_what_to_do(tmp_path):
    models = models_for(tmp_path, connected=False, bailian_api_key="x", bailian_workspace_id="x")

    chosen = choose_model("video_clip", "t2v", models, [], named=["kling-4.5"])

    assert chosen["id"] == "bailian-wan3-video"
    assert "你点名的可灵 4.5 Preview要先连接 LibTV，这次换一个。" in chosen["reason"]
    row = next(row for row in chosen["comparison"] if row["name"] == "可灵 4.5 Preview")
    assert row["status"] == "接了，先连接 LibTV"
    assert any("要先连接 LibTV，用不了" in line for line in chosen["why_not"])

    connected = choose_model("video_clip", "t2v", models_for(tmp_path, connected=True), [], named=["kling-4.5"])
    assert (connected["id"], connected["basis"]) == (KLING, "named")


def test_the_same_model_on_two_roads_is_judged_by_the_road_that_is_open(tmp_path):
    """万相在百炼这边最多选 10 秒，在 LibTV 那边能选 30 秒。"""
    keys = {"bailian_api_key": "x", "bailian_workspace_id": "x"}
    before = choose_model("video_clip", "t2v", models_for(tmp_path, False, **keys), [], needs=["long"], named=["wan3"])
    assert before["id"] == "bailian-wan3-video" and "时长长是它的强项" not in before["reason"]

    after = choose_model("video_clip", "t2v", models_for(tmp_path, True, **keys), [], needs=["long"], duration_seconds=20)
    assert after["id"] in (KLING, WAN)  # 只有 LibTV 这边一次能出 20 秒


def test_among_models_paid_in_credits_the_cheaper_one_wins(tmp_path):
    """都按积分收：一样好用就选便宜的那个，和按元收的一个规矩。"""
    scores = {name: {"samples": 6, "usable": 6} for name in ALL}

    chosen = choose_model("video_clip", "i2v", models_for(tmp_path, True), [], scene_scores=scores, scene_label="电商广告视频")

    assert chosen["id"] == WAN  # 每秒 4 积分，另外三个 9、12 和 14
    assert "LibTV 可灵 4.5 Preview、LibTV HappyWan、LibTV MiniMax H3也差不多，但更贵。" in chosen["reason"]


def test_credits_are_never_compared_with_yuan(tmp_path):
    models = models_for(tmp_path, True, bailian_api_key="x", bailian_workspace_id="x")
    scores = {name: {"samples": 6, "usable": 6} for name in ("bailian-wan3-video", KLING)}

    chosen = choose_model("video_clip", "t2v", models, [], scene_scores=scores, scene_label="广告视频")

    told = chosen["reason"] + "".join(chosen["why_not"]) + str(chosen["market_best"])
    assert chosen["id"] == "bailian-wan3-video"
    assert "更贵" not in told and "更便宜" not in told
