"""分镜工作流：拆镜头、出候选分镜图、挑图、拿挑中的图出视频。不联网：生成用假接口，拆镜头的模型用假服务器。"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.storyboard import planner
from app.storyboard.planner import DEFAULT_MOTION, PlanError, image_prompt, parse_manual, plan_with_model

API_KEY = "test-key-not-real"
WAIT_SECONDS = 15.0


# ---- 拆镜头 ----


def test_manual_plan_is_one_shot_per_line_with_optional_motion():
    shots = parse_manual("周瑜站在船头 | 披风被风吹起，镜头推近\n\n江面上的战船｜镜头右移\n木牌特写")

    assert [shot["scene"] for shot in shots] == ["周瑜站在船头", "江面上的战船", "木牌特写"]
    assert shots[0]["motion"] == "披风被风吹起，镜头推近"
    assert shots[2]["motion"] == DEFAULT_MOTION  # 没写运动就给一个保守的默认运动


@pytest.mark.parametrize("text", ["", "\n".join(f"镜头{number}" for number in range(7)), "| 只有运动"])
def test_manual_plan_rejects_empty_too_many_or_sceneless(text):
    with pytest.raises(PlanError):
        parse_manual(text)


def planner_server(answer: str, seen: list[dict] | None = None, status: int = 200) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        if status != 200:
            return httpx.Response(status, json={"message": "Invalid token"})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": answer}}], "usage": {"prompt_tokens": 900, "completion_tokens": 200},
        })

    return httpx.MockTransport(handle)


PLAN_ANSWER = "```json\n" + json.dumps({
    "subject": "白袍金甲的年轻武将，黑色长发",
    "style": "写实摄影，黄昏暖光",
    "shots": [
        {"shot_size": "全景", "scene": "武将站在船头", "motion": "披风飘动，镜头推近"},
        {"shot_size": "特写", "scene": "武将的侧脸", "motion": ""},
        {"shot_size": "远景", "scene": "模型自己多加的一镜", "motion": "镜头拉远"},
    ],
}, ensure_ascii=False) + "\n```"


def test_model_plan_reads_fenced_json_and_keeps_only_the_shots_asked_for():
    seen: list[dict] = []

    plan = plan_with_model(
        "周瑜在赤壁", 2, api_key=API_KEY, material_image=(b"image-bytes", "jpg"), transport=planner_server(PLAN_ANSWER, seen)
    )

    assert [shot["scene"] for shot in plan["shots"]] == ["武将站在船头", "武将的侧脸"]  # 要 2 个就只留 2 个
    assert plan["shots"][1]["motion"] == DEFAULT_MOTION
    assert plan["subject"] == "白袍金甲的年轻武将，黑色长发" and plan["tokens_in"] == 900
    content = seen[0]["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")  # 素材图一起发，外观照图写
    assert "周瑜在赤壁" in content[1]["text"] and "不加新人物" in content[1]["text"]


@pytest.mark.parametrize("answer", ["我拆不了", '{"shots": []}', '{"shots": [{"motion": "只有运动"}]}', "{坏的 JSON}"])
def test_model_plan_that_cannot_be_used_is_an_error(answer):
    with pytest.raises(PlanError):
        plan_with_model("x", 2, api_key=API_KEY, transport=planner_server(answer))


def test_a_dropped_connection_is_tried_once_more_but_a_wrong_key_is_not():
    good = planner_server(PLAN_ANSWER)
    calls = []

    def flaky(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("慢了", request=request)
        return good.handle_request(request)

    plan = plan_with_model("x", 2, api_key=API_KEY, transport=httpx.MockTransport(flaky))
    assert len(calls) == 2 and len(plan["shots"]) == 2

    def dead(request):
        calls.append(request)
        raise httpx.ConnectError("断网", request=request)

    calls.clear()
    with pytest.raises(PlanError, match="试了 2 次"):
        plan_with_model("x", 2, api_key=API_KEY, transport=httpx.MockTransport(dead))
    assert len(calls) == 2

    def refused(request):
        calls.append(request)
        return httpx.Response(401, text="密钥不对")

    calls.clear()
    with pytest.raises(PlanError):
        plan_with_model("x", 2, api_key=API_KEY, transport=httpx.MockTransport(refused))
    assert len(calls) == 1  # 密钥不对，再试一次也没用


def test_claude_steps_in_only_when_the_usual_model_is_down(monkeypatch):
    monkeypatch.setattr(planner, "plan_with_claude", lambda brief, count, **options: {"shots": ["Claude 拆的"], "model": options["model"]})
    options = {"api_key": API_KEY, "claude": object(), "claude_model": "claude-x"}

    def dead(request):
        raise httpx.ReadTimeout("慢了", request=request)

    assert planner.plan("x", 2, transport=planner_server(PLAN_ANSWER), **options)["shots"][0]["scene"] == "武将站在船头"
    assert planner.plan("x", 2, transport=httpx.MockTransport(dead), **options)["model"] == "claude-x"
    with pytest.raises(PlanError, match="试了 2 次"):  # 没有 Claude 顶，就多等一次再说实话
        planner.plan("x", 2, api_key=API_KEY, transport=httpx.MockTransport(dead))
    with pytest.raises(PlanError, match="先在 .env 里填"):
        planner.plan("x", 2, api_key="")


def test_model_plan_error_never_leaks_the_key():
    with pytest.raises(PlanError) as caught:
        plan_with_model("x", 2, api_key=API_KEY, transport=planner_server("", status=401))

    assert "401" in str(caught.value) and API_KEY not in str(caught.value)


def test_every_shot_image_prompt_carries_the_same_subject_and_style():
    project = {"subject": "白袍金甲的年轻武将。", "style": "写实摄影"}
    first = image_prompt(project, {"shot_size": "全景", "scene": "武将站在船头。"})
    second = image_prompt(project, {"shot_size": "", "scene": "武将的侧脸"})

    assert first == "全景，武将站在船头，白袍金甲的年轻武将，写实摄影"
    assert second == "武将的侧脸，白袍金甲的年轻武将，写实摄影"


# ---- 整条流程（走接口，用假接口生成） ----


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, poll_interval_seconds=0.1, task_deadline_seconds=60.0)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def png_upload() -> dict:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 120, 40)).save(buffer, "PNG")
    return {"image": ("material.png", buffer.getvalue(), "image/png")}


def new_project(client: TestClient, with_material: bool = True) -> dict:
    response = client.post(
        "/api/storyboards",
        data={"brief": "周瑜在赤壁江边", "mode": "manual", "shots_text": "周瑜站在船头 | 披风飘动\n木牌特写"},
        files=png_upload() if with_material else None,
    )
    assert response.status_code == 200, response.text
    return response.json()["storyboard"]


def wait_until_done(client: TestClient, project_id: str) -> dict:
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        project = client.get(f"/api/storyboards/{project_id}").json()["storyboard"]
        tasks = [task for shot in project["shots"] for task in shot["candidates"] + shot["videos"]]
        if tasks and all(task["status"] in ("succeeded", "failed", "timeout") for task in tasks):
            return project
        time.sleep(0.1)
    raise AssertionError("任务没在期限内走完")


def test_full_flow_candidates_then_pick_then_video(client):
    project = new_project(client)
    base = f"/api/storyboards/{project['id']}/shots/1"
    assert project["material_image_url"].startswith("/files/storyboard_")
    assert [shot["index"] for shot in project["shots"]] == [1, 2]

    made = client.post(f"{base}/candidates", data={
        "model": "fake", "count": 2, "seed": "7", "use_material": "true", "request_id": "click-1",
    })
    assert made.status_code == 200 and made.json()["created"] == 2
    project = wait_until_done(client, project["id"])
    candidates = project["shots"][0]["candidates"]
    assert [(task["capability"], task["seed"], task["status"]) for task in candidates] == [
        ("i2i", 7, "succeeded"), ("i2i", 8, "succeeded"),  # 照素材图出；两张 seed 挨着，不一样
    ]
    assert project["shots"][1]["candidates"] == []  # 别的镜头不受影响

    # 两张候选图互相差多少，页面拿去提醒「几张差不多一个样」
    spread = project["shots"][0]["candidate_spread"]
    assert spread["count"] == 2 and spread["purpose"] == "explore" and isinstance(spread["words"], str)
    compared = client.post("/api/evaluations/diversity", data={"task_ids": ",".join(task["id"] for task in candidates), "purpose": "keep"})
    assert compared.status_code == 200 and compared.json()["judgement"]["purpose"] == "keep"
    assert client.post("/api/evaluations/diversity", data={"task_ids": candidates[0]["id"]}).status_code == 400

    picked = candidates[1]["id"]
    assert client.post(f"{base}/select", data={"task_id": picked}).json()["storyboard"]["shots"][0]["selected"] == picked

    started = client.post(f"{base}/video", data={"model": "fake", "request_id": "video-1"})
    assert started.status_code == 200 and started.json()["created"] is True
    video = wait_until_done(client, project["id"])["shots"][0]["videos"][0]
    assert (video["capability"], video["status"], video["prompt"]) == ("i2v", "succeeded", "披风飘动")
    # 视频的输入图就是挑中的那张分镜图
    stored = lambda url: Path(client.app.state.task_service._files_dir, url.rsplit("/", 1)[-1]).read_bytes()  # noqa: E731
    assert stored(video["input_image_url"]) == stored(candidates[1]["result_url"])


def test_same_click_sent_twice_does_not_generate_twice(client):
    project = new_project(client, with_material=False)
    base = f"/api/storyboards/{project['id']}/shots/1"
    request = {"model": "fake", "count": 2, "request_id": "same-click"}

    first = client.post(f"{base}/candidates", data=request).json()
    second = client.post(f"{base}/candidates", data=request).json()

    assert (first["created"], second["created"]) == (2, 0)
    assert len(second["storyboard"]["shots"][0]["candidates"]) == 2
    assert second["storyboard"]["shots"][0]["candidates"][0]["capability"] == "t2i"


def test_video_needs_a_picked_image_first(client):
    project = new_project(client, with_material=False)

    response = client.post(f"/api/storyboards/{project['id']}/shots/1/video", data={"model": "fake", "request_id": "v"})

    assert response.status_code == 400 and "先挑一张" in response.json()["detail"]


def test_rules_are_explained_not_crashed(client):
    project = new_project(client, with_material=False)
    base = f"/api/storyboards/{project['id']}/shots"

    no_material = client.post(f"{base}/1/candidates", data={"model": "fake", "use_material": "true", "request_id": "a"})
    foreign = client.post(f"{base}/1/select", data={"task_id": "not-a-candidate"})
    no_shot = client.post(f"{base}/9/candidates", data={"model": "fake", "request_id": "b"})
    no_project = client.get("/api/storyboards/doesnotexist")
    odd_id = client.get("/api/storyboards/..%2Ftasks")

    assert no_material.status_code == 400 and "没有上传素材图" in no_material.json()["detail"]
    assert foreign.status_code == 400 and no_shot.status_code == 400
    assert no_project.status_code == 404 and odd_id.status_code == 404


def test_shot_text_can_be_edited_before_generating(client):
    project = new_project(client, with_material=False)
    url = f"/api/storyboards/{project['id']}"

    client.put(url, data={"subject": "白袍武将", "style": "水墨"})
    edited = client.put(f"{url}/shots/2", data={"scene": "木牌上写着赤壁", "motion": "镜头推近"}).json()["storyboard"]

    assert edited["shots"][1]["image_prompt"] == "木牌上写着赤壁，白袍武将，水墨"
    assert edited["shots"][1]["video_prompt"] == "镜头推近"
    assert client.get("/api/storyboards").json()["storyboards"][0]["shots"] == 2


def test_model_planning_needs_a_key(client):
    response = client.post("/api/storyboards", data={"brief": "x", "mode": "model", "shot_count": 2})

    assert response.status_code == 400 and "SILICONFLOW_API_KEY" in response.json()["detail"]


def test_advice_on_candidates_is_stored_and_never_asked_twice(tmp_path):
    asked: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        images = [part for part in json.loads(request.content)["messages"][0]["content"] if part["type"] == "image_url"]
        asked.append(len(images))
        # 只发候选图的那一问（合不合画面）答「是」，素材图和候选图一起发的那一问（像不像）答「否」
        return httpx.Response(200, json={"choices": [{"message": {"content": "是" if len(images) == 1 else "否"}}],
                                         "usage": {"prompt_tokens": 600, "completion_tokens": 1}})

    settings = Settings(data_dir=tmp_path, poll_interval_seconds=0.1, task_deadline_seconds=60.0, siliconflow_api_key=API_KEY)
    with TestClient(create_app(settings)) as client:
        client.app.state.judge_transport = httpx.MockTransport(handle)
        project = new_project(client)
        base = f"/api/storyboards/{project['id']}/shots/1"
        client.post(f"{base}/candidates", data={"model": "fake", "count": 2, "use_material": "true", "request_id": "c"})
        wait_until_done(client, project["id"])

        first = client.post(f"{base}/advice").json()
        second = client.post(f"{base}/advice").json()

    advice = first["storyboard"]["shots"][0]["advice"]
    assert first["advised"] == 2 and second["advised"] == 0  # 问过的不再问，不重复花钱
    assert sorted(asked) == [1, 1, 2, 2]
    assert all(item == {"fits_scene": True, "same_subject": False, "judge_model": item["judge_model"], "calls": 2, "tokens": 1202}
               for item in advice.values())
    assert first["storyboard"]["shots"][0]["selected"] is None  # 只给意见，不替人挑


def test_shot_videos_are_checked_where_they_join_and_can_be_joined_into_one_film(client):
    project = new_project(client, with_material=False)
    root = f"/api/storyboards/{project['id']}"
    nothing_yet = client.post(f"{root}/film")
    assert nothing_yet.status_code == 400 and "至少要有两镜" in nothing_yet.json()["detail"]

    for index in (1, 2):
        client.post(f"{root}/shots/{index}/candidates", data={"model": "fake", "count": 1, "request_id": f"image-{index}"})
    for shot in wait_until_done(client, project["id"])["shots"]:
        client.post(f"{root}/shots/{shot['index']}/select", data={"task_id": shot["candidates"][0]["id"]})
        client.post(f"{root}/shots/{shot['index']}/video", data={"model": "fake", "request_id": f"video-{shot['index']}"})
    project = wait_until_done(client, project["id"])

    # 两镜都有视频了：接的地方量过，成片还没做
    assert [(join["from"], join["to"]) for join in project["joins"]] == [(1, 2)]
    assert isinstance(project["joins"][0]["words"], str) and project["film"] is None

    made = client.post(f"{root}/film")
    assert made.status_code == 200, made.text
    film = made.json()["storyboard"]["film"]
    assert (film["parts"], film["shot_indexes"], film["stale"], film["has_audio"]) == (2, [1, 2], False, False)
    assert "path" not in film  # 本机路径不往页面上给
    stored = Path(client.app.state.task_service._files_dir, film["url"].split("?")[0].rsplit("/", 1)[-1])
    assert stored.is_file() and stored.stat().st_size > 0

    # 第 1 镜重出一段：成片用的还是旧的那段，要提醒
    client.post(f"{root}/shots/1/video", data={"model": "fake", "request_id": "video-1-again"})
    assert wait_until_done(client, project["id"])["film"]["stale"] is True
    assert client.post("/api/storyboards/nope/film").status_code == 404
