"""分镜工作流：拆镜头、出候选分镜图、挑图、拿挑中的图出视频。不联网：生成用假接口，拆镜头的模型用假服务器。"""

from __future__ import annotations

import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.storyboard import planner, workflow
from app.storyboard.film import assemble
from app.storyboard.lossless import NeedsRewrite
from app.storyboard.planner import DEFAULT_MOTION, PlanError, image_prompt, parse_manual, plan_with_model, portrait_prompt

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
    monkeypatch.setattr(planner, "plan_with_claude", lambda brief, count, **options: {"shots": ["Claude 拆的"], **options})
    claude = SimpleNamespace(with_options=lambda **patience: patience)
    options = {"api_key": API_KEY, "claude": claude, "claude_model": "claude-x"}

    def dead(request):
        raise httpx.ReadTimeout("慢了", request=request)

    assert planner.plan("x", 2, transport=planner_server(PLAN_ANSWER), **options)["shots"][0]["scene"] == "武将站在船头"
    last = planner.plan("x", 2, transport=httpx.MockTransport(dead), **options)
    assert last["model"] == "claude-x" and last["client"] == {"timeout": 60.0, "max_retries": 0}  # 多半是断网，它也只问一次，不让人干等
    assert planner.plan("x", 2, claude=claude, claude_model="claude-x")["client"] is claude  # 只填了它一家的密钥，照平时那样多试几次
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


def test_the_portrait_shows_only_the_look_and_a_shot_borrows_only_the_look():
    project = {"subject": "白袍金甲的年轻武将；黑马一匹。", "style": "水墨"}
    shot = {"shot_size": "全景", "scene": "武将翻身上马"}

    portrait = portrait_prompt(project)
    assert "白袍金甲的年轻武将；黑马一匹。\n" in portrait and "画法：水墨。" in portrait  # 写了两个主角，两个都照原话给
    assert "翻身上马" not in portrait and "画法：写实摄影。" in portrait_prompt({"subject": "武将", "style": ""})

    borrowed = image_prompt(project, shot, like_portrait=True)
    assert borrowed.startswith("照参考图里的主角来画") and "姿势、神情、地方、景别、光线，照下面写的来" in borrowed
    assert borrowed.endswith(image_prompt(project, shot))  # 后面那段和不照着图出的时候一个字不差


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


# ---- 让模型拆：放在后台，页面走了也拆完 ----


@pytest.fixture
def splitter(client, monkeypatch):
    """让模型拆一份大纲。gate 一关，模型收到了先不回；asked 是问了它几次。"""
    gate, asked, lines = threading.Event(), [], ThreadPoolExecutor(4)
    gate.set()

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(1)
        gate.wait(WAIT_SECONDS)
        return planner_server(broken[0] if broken else PLAN_ANSWER).handle_request(request)

    broken: list[str] = []
    client.app.state.judge_api_key, client.app.state.judge_transport = API_KEY, httpx.MockTransport(handle)

    def click(request_id: str, **fields):
        """点一次「拆成镜头」。在别的线程里等回音，和页面一样，等的时候还能干别的。"""
        data = {"brief": "片名：赤壁\n周瑜站在船头", "mode": "model", "shot_count": 2, "request_id": request_id, **fields}
        return lines.submit(client.post, "/api/storyboards", data=data)

    yield SimpleNamespace(gate=gate, asked=asked, broken=broken, click=click, listing=lambda: client.get("/api/storyboards").json())
    gate.set()
    lines.shutdown()


def hold_until_asked(splitter, times: int = 1) -> None:
    deadline = time.time() + WAIT_SECONDS
    while len(splitter.asked) < times and time.time() < deadline:
        time.sleep(0.02)
    assert len(splitter.asked) == times


def test_a_split_goes_on_without_the_page_and_is_never_asked_twice(client, splitter):
    splitter.gate.clear()
    first = splitter.click("before-refresh", plan_id="plan")
    hold_until_asked(splitter)
    assert splitter.listing()["splitting"] == [{"id": "before-refresh", "title": "赤壁"}]  # 刷新以后的页面从这里知道还在拆
    waiting = ThreadPoolExecutor(1).submit(client.get, "/api/storyboards/splits/before-refresh")
    again = splitter.click("after-refresh", plan_id="plan")  # 又点了一次，或者在第二个标签页点的
    time.sleep(0.3)
    assert len(splitter.listing()["splitting"]) == 1
    splitter.gate.set()

    made = [one.result(WAIT_SECONDS).json()["storyboard"]["id"] for one in (first, waiting, again)]
    assert len(set(made)) == 1 and len(splitter.asked) == 1
    assert [one["id"] for one in splitter.listing()["storyboards"]] == made[:1] and splitter.listing()["splitting"] == []

    later = splitter.click("later", plan_id="plan").result(WAIT_SECONDS).json()  # 拆完以后，另一个标签页上那份大纲还摆着
    assert later["made_before"] and later["storyboard"]["id"] == made[0] and len(splitter.asked) == 1
    assert client.get("/api/storyboards/splits/nope").status_code == 404


def test_splitting_again_on_purpose_does_ask_again(splitter):
    """改了几个字、换了镜头数，或者大纲是自己写的又点一次：都是真的想再拆一遍。"""
    clicks = [{"plan_id": "plan"}, {"plan_id": "plan", "shot_count": 3}, {"plan_id": "plan", "brief": "周瑜站在岸上"}, {}, {}]
    for number, fields in enumerate(clicks, start=1):
        made = splitter.click(f"click-{number}", **fields).result(WAIT_SECONDS)
        assert made.status_code == 200 and len(splitter.asked) == number, made.text
    assert len(splitter.listing()["storyboards"]) == len(clicks)


def test_a_stopped_or_failed_split_leaves_no_project_behind(client, splitter):
    splitter.gate.clear()
    stopped = splitter.click("stopped")
    hold_until_asked(splitter)
    assert client.delete("/api/storyboards/splits/stopped").json() == {"stopped": True}
    refused = stopped.result(WAIT_SECONDS)
    assert refused.status_code == 400 and "已经停下" in refused.json()["detail"]
    splitter.gate.set()

    splitter.broken.append("我不会拆")
    failed = splitter.click("failed").result(WAIT_SECONDS)
    assert failed.status_code == 502 and "JSON" in failed.json()["detail"]
    assert client.get("/api/storyboards/splits/failed").json() == failed.json()  # 刷新过的那一页，也看得到为什么没成
    assert splitter.listing()["storyboards"] == [] and client.delete("/api/storyboards/splits/failed").json() == {"stopped": False}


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
    assert candidates[0]["prompt"] == project["shots"][0]["image_prompt"] == "周瑜站在船头"  # 自己传的图可能是商品、场景，不说「照图里的主角画」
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


# ---- 先定主角（可以跳过） ----


def make_portraits(client: TestClient, root: str, count: int = 2, request_id: str = "portraits") -> list[dict]:
    """出几张定妆照，等它们出好。"""
    made = client.post(f"{root}/portraits", data={"model": "fake", "count": count, "request_id": request_id})
    assert made.status_code == 200, made.text
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        portraits = client.get(root).json()["storyboard"]["portraits"]
        if all(task["status"] == "succeeded" for task in portraits):
            return portraits
        time.sleep(0.1)
    raise AssertionError("定妆照没在期限内出好")


def draw_shot(client: TestClient, project_id: str, request_id: str, use_material: bool = True) -> dict:
    """给第 1 镜出一张分镜图并挑中它。返回这条任务。"""
    base = f"/api/storyboards/{project_id}/shots/1"
    made = client.post(f"{base}/candidates", data={"model": "fake", "count": 1, "use_material": use_material, "request_id": request_id})
    assert made.status_code == 200, made.text
    task = wait_until_done(client, project_id)["shots"][0]["candidates"][-1]
    client.post(f"{base}/select", data={"task_id": task["id"]})
    return task


def test_a_picked_portrait_is_what_every_shot_is_drawn_from(client):
    project = new_project(client, with_material=False)
    root = f"/api/storyboards/{project['id']}"
    empty = client.post(f"{root}/portraits", data={"model": "fake", "request_id": "x"})
    assert empty.status_code == 400 and "主体外观" in empty.json()["detail"]  # 没写长相，没东西可照着画
    client.put(root, data={"subject": "白袍武将", "style": "水墨"})

    first, second = make_portraits(client, root)
    assert {task["capability"] for task in (first, second)} == {"t2i"} and first["seed"] != second["seed"]
    assert client.get(root).json()["storyboard"]["material_image_url"] is None  # 出了不等于用了，要人挑
    chosen = client.post(f"{root}/portrait", data={"task_id": first["id"]}).json()["storyboard"]
    assert (chosen["portrait"], chosen["material_image_url"]) == (first["id"], first["result_url"])

    task = draw_shot(client, project["id"], "a")
    stored = lambda url: Path(client.app.state.task_service._files_dir, url.rsplit("/", 1)[-1]).read_bytes()  # noqa: E731
    assert task["capability"] == "i2i" and stored(task["input_image_url"]) == stored(first["result_url"])
    assert task["prompt"].startswith("照参考图里的主角来画") and task["prompt"].endswith("周瑜站在船头，白袍武将，水墨")
    plain = draw_shot(client, project["id"], "b", use_material=False)
    assert (plain["capability"], plain["prompt"]) == ("t2i", "周瑜站在船头，白袍武将，水墨")  # 不照着图出，就不提参考图


def test_a_changed_mind_about_the_portrait_says_which_shots_no_longer_match(client):
    project = new_project(client, with_material=False)
    root = f"/api/storyboards/{project['id']}"
    client.put(root, data={"subject": "白袍武将"})
    first, second = make_portraits(client, root)
    note = lambda: client.get(root).json()["storyboard"]["portrait_note"]  # noqa: E731
    pick = lambda task_id: client.post(f"{root}/portrait", data={"task_id": task_id})  # noqa: E731

    pick(first["id"])
    draw_shot(client, project["id"], "a")
    assert note() == ""
    pick(second["id"])
    assert note().startswith("镜头 1 挑中的图不是照这张出的")
    draw_shot(client, project["id"], "b")
    assert note() == ""
    client.put(root, data={"subject": "黑袍武将"})
    assert "又改过" in note() and "镜头" not in note()

    dropped = pick("").json()["storyboard"]
    assert (dropped["portrait"], dropped["material_image_url"], dropped["portrait_note"]) == (None, None, "")
    assert len(dropped["portraits"]) == 2  # 只是不用了，图还在，随时能再挑回来
    refused = client.post(f"{root}/shots/1/candidates", data={"model": "fake", "use_material": "true", "request_id": "c"})
    assert refused.status_code == 400 and "定妆照" in refused.json()["detail"]


def test_portraits_are_refused_when_they_make_no_sense(client):
    uploaded = new_project(client)
    root = f"/api/storyboards/{uploaded['id']}"
    client.put(root, data={"subject": "白袍武将"})
    for response in (client.post(f"{root}/portraits", data={"model": "fake", "request_id": "a"}), client.post(f"{root}/portrait")):
        assert response.status_code == 400 and "传过素材图" in response.json()["detail"]
    assert client.get(root).json()["storyboard"]["material_image_url"] == uploaded["material_image_url"]  # 传的那张不会被「不用了」清掉

    other = new_project(client, with_material=False)
    root = f"/api/storyboards/{other['id']}"
    client.put(root, data={"subject": "白袍武将"})
    for count in (0, 5):
        assert client.post(f"{root}/portraits", data={"model": "fake", "count": count, "request_id": f"n{count}"}).status_code == 400
    [portrait] = make_portraits(client, root, count=1)
    again = client.post(f"{root}/portraits", data={"model": "fake", "count": 1, "request_id": "portraits"}).json()
    assert again["created"] == 0 and len(again["storyboard"]["portraits"]) == 1  # 同一次点击发两遍，只出一次
    assert client.post(f"{root}/portrait", data={"task_id": "not-a-portrait"}).status_code == 400
    candidate = draw_shot(client, other["id"], "a", use_material=False)
    assert client.post(f"{root}/portrait", data={"task_id": candidate["id"]}).status_code == 400  # 分镜图不能拿来当定妆照


def test_a_project_saved_before_portraits_existed_can_still_get_one(client):
    project = new_project(client, with_material=False)
    root, store = f"/api/storyboards/{project['id']}", client.app.state.storyboard_workflow._store
    client.put(root, data={"subject": "白袍武将"})
    saved = store.get(project["id"])
    store.save({key: value for key, value in saved.items() if key not in ("portraits", "portrait")})

    assert client.get(root).json()["storyboard"]["portraits"] == []
    [portrait] = make_portraits(client, root, count=1)
    assert client.post(f"{root}/portrait", data={"task_id": portrait["id"]}).json()["storyboard"]["portrait"] == portrait["id"]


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


def test_shot_videos_are_checked_where_they_join_and_can_be_joined_into_one_film(client, monkeypatch):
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

    # 有一镜不重新编码接不上：先不接，说清是哪一镜；人点了头才做
    def picky(pieces, output, rewrite=False):
        if not rewrite:
            raise NeedsRewrite([(pieces[1].name, "规格不一样")])
        return assemble(pieces, output, rewrite=True)

    monkeypatch.setattr(workflow, "assemble", picky)
    asked = client.post(f"{root}/film")
    assert asked.status_code == 200 and "镜头 2：规格不一样" in asked.json()["storyboard"]["asks"]  # 是请人拿主意，不是出错
    assert client.get(root).json()["storyboard"]["film"] is None

    made = client.post(f"{root}/film", data={"rewrite": "true"})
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
