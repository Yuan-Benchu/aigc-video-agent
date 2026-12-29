"""老数据和新代码一起用、几处同时写、写到一半断掉：都不能丢东西，也不能让整个平台跟着倒。不联网。"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.benchmark import routes, store
from app.evaluation.records import read_json, write_json
from app.feedback.store import FeedbackStore
from app.main import create_app
from app.providers.fake import FakeProvider
from app.tasks.models import Capability, Task, TaskStatus
from app.tasks.service import TaskService
from app.tasks.sidecar import sidecar_path_for, write_sidecar
from app.tasks.store import KEEP_CHARACTERS, TaskStore
from tests.test_intent import settings_for

# 加「业务场景」「方案」两列之前的建表语句和写入语句，照抄当时的代码
OLD_SCHEMA = """
CREATE TABLE tasks (
    id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE, capability TEXT NOT NULL, prompt TEXT NOT NULL,
    seed INTEGER NOT NULL, seed_applied INTEGER NOT NULL, params TEXT NOT NULL, input_image_path TEXT,
    provider TEXT NOT NULL, status TEXT NOT NULL, provider_task_id TEXT, result_path TEXT, error_kind TEXT,
    error_message TEXT, attempts INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL, finished_at REAL
);
CREATE TABLE task_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, at REAL NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL
);
"""
OLD_INSERT = (
    "INSERT INTO tasks (id, request_id, capability, prompt, seed, seed_applied,"
    " params, input_image_path, provider, status, attempts, created_at, updated_at)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def old_row(task_id: str) -> tuple:
    return (task_id, f"request-{task_id}", "t2i", "一只猫", 1, 1, "{}", None, "fake", "succeeded", 1, 100.0, 100.0)


def old_database(path) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript(OLD_SCHEMA)
        connection.execute(OLD_INSERT, old_row("before"))
    connection.close()


def new_task(task_id: str = "") -> Task:
    task_id = task_id or uuid.uuid4().hex
    return Task(task_id, task_id, Capability.TEXT_TO_IMAGE, "一只猫", 1, True, {}, None, "fake", TaskStatus.CREATED,
                None, None, None, None, 0, 100.0, 100.0, None)


# ---- 老的数据库文件 ----

def test_the_old_version_still_works_on_an_upgraded_database(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    old_database(path)
    TaskStore(path).close()
    with sqlite3.connect(path) as connection:  # 切回老版本，再建一条
        connection.execute(OLD_INSERT, old_row("after"))
    connection.close()

    store = TaskStore(path)
    assert {task.id: (task.scene, task.plan_id) for task in store.list_recent(9)} == {"before": ("", ""), "after": ("", "")}
    assert store.list_from_plans() == []
    store.close()


def test_two_programs_can_open_the_same_old_database_at_once(tmp_path):
    """后端刚启动，评测脚本也在跑：两边都发现少了列、都去补。"""
    problems = []

    def open_it(path, together) -> None:
        together.wait()
        try:
            TaskStore(path).close()
        except sqlite3.OperationalError as error:
            problems.append(str(error))

    for number in range(20):
        path = tmp_path / f"{number}.sqlite3"
        old_database(path)
        together = threading.Barrier(4)
        threads = [threading.Thread(target=open_it, args=(path, together)) for _ in range(4)]
        [thread.start() for thread in threads]
        [thread.join() for thread in threads]
    assert problems == []


# ---- 别的程序占着数据库 ----

@pytest.mark.parametrize("outside_does", ["改了没存", "读着不放"])
@pytest.mark.parametrize("who_fails", ["方案表", "任务表"])
def test_one_failed_write_does_not_lock_everyone_out(tmp_path, who_fails, outside_does):
    path = tmp_path / "tasks.sqlite3"
    tasks, feedback = TaskStore(path), FeedbackStore(path)
    tasks.insert(new_task("a"))
    tasks.insert(new_task("b"))
    for store in (tasks, feedback):
        store._connection.execute("PRAGMA busy_timeout = 50")  # 平时等 5 秒，测试里不用等那么久

    def write_plan() -> None:
        feedback.add_plan(uuid.uuid4().hex, at=1.0, text="猫", intent="image", scene="", recommended={}, draft_kind="", draft="", result={})

    def write_task() -> None:
        tasks.insert(new_task())

    fails, other = (write_plan, write_task) if who_fails == "方案表" else (write_task, write_plan)
    outside = sqlite3.connect(path, isolation_level=None)
    if outside_does == "改了没存":
        outside.execute("BEGIN IMMEDIATE")
    else:
        reading = outside.execute("SELECT * FROM tasks")
        reading.fetchone()
    with pytest.raises(sqlite3.OperationalError):
        fails()
    if outside_does == "改了没存":
        outside.execute("ROLLBACK")
    else:
        reading.close()
    outside.close()
    tasks.list_recent(1), feedback.list_plans()  # 页面照常在读

    other()  # 那个程序走了，两边都要马上能写
    fails()
    assert len(tasks.list_recent(9)) == 3 and len(feedback.list_plans()) == 1  # 没写成的那次不算数，也不会过后冒出来
    tasks.close()
    feedback.close()


# ---- 接口回话里的大块数据 ----

def test_huge_blobs_in_a_reply_are_not_kept(tmp_path):
    """GPT Image 的回话里多了一段几百万字的加密数据，一张图能让数据库大 4MB。"""
    store = TaskStore(tmp_path / "tasks.sqlite3")
    long_prompt = "雨夜，一只猫跳上窗台。" * 2000  # 两万多字的提示词要原样留着
    store.add_event("a", 1.0, TaskStatus.DOWNLOADING, {
        "raw_request": {"prompt": long_prompt, "n": 1}, "raw_response": {"data": [{"encrypted_edit_state": "x" * 3_000_000, "b64_json": "<图片>"}]},
    })
    detail = store.list_events("a")[0]["detail"]
    assert detail["raw_request"] == {"prompt": long_prompt, "n": 1}
    kept = detail["raw_response"]["data"][0]
    assert kept["b64_json"] == "<图片>" and "3000000" in kept["encrypted_edit_state"] and len(kept["encrypted_edit_state"]) < KEEP_CHARACTERS
    store.close()


# ---- JSON 文件 ----

def test_a_write_cut_short_leaves_the_old_file_whole(tmp_path, monkeypatch):
    path = tmp_path / "项目.json"
    write_json(path, {"第几版": 1})
    result = tmp_path / "a.png"
    write_sidecar(result, new_task("a"), 1.0)
    before = sidecar_path_for(result).read_bytes()

    def power_cut(*_):
        raise OSError("断电")

    monkeypatch.setattr("os.replace", power_cut)
    with pytest.raises(OSError):
        write_json(path, {"第几版": 2})
    with pytest.raises(OSError):
        write_sidecar(result, new_task("a"), 2.0)
    assert read_json(path) == {"第几版": 1}
    assert sidecar_path_for(result).read_bytes() == before
    assert len(list(tmp_path.iterdir())) == 2  # 没写成的临时文件也收走了


def test_reading_while_others_write_never_sees_half_a_file(tmp_path):
    path = tmp_path / "项目.json"
    write_json(path, {"writer": 0, "text": ""})
    stop, problems, reads = threading.Event(), [], []

    def run(action) -> None:
        while not stop.is_set():
            try:
                action()
            except Exception as error:
                problems.append(repr(error))

    def read() -> None:
        content = read_json(path)
        assert set(content["text"]) <= {str(content["writer"])}  # 不会一半是这个写的、一半是那个写的
        reads.append(1)

    writers = [lambda number=number: write_json(path, {"writer": number, "text": str(number) * 20_000 * number}) for number in (1, 2)]
    threads = [threading.Thread(target=run, args=(action,)) for action in (*writers, read, read, read)]
    [thread.start() for thread in threads]
    time.sleep(1.5)
    stop.set()
    [thread.join() for thread in threads]
    assert problems == [] and len(reads) > 20


# ---- 整个应用对着老数据跑 ----

def old_project(tmp_path, candidates: list[str]) -> dict:
    """加类别、场景、分批记录之前存下来的分镜项目：没有 kind、scene、plan_id、models、batches、draft。"""
    shots = [
        {"scene": "周瑜站在船头", "motion": "披风飘动", "index": index, "candidates": candidates, "selected": None, "videos": []}
        for index in (1, 2)
    ]
    project = {
        "id": "a" * 32, "title": "周瑜站在船头", "brief": "周瑜站在船头", "subject": "", "style": "", "planned_by": "自己写的",
        "plan_tokens": 0, "material_image_path": None, "created_at": 100.0, "shots": shots,
    }
    write_json(tmp_path / "storyboards" / f"{project['id']}.json", project)
    return project


def get_everything(client: TestClient, ids: dict[str, str]) -> dict[str, int]:
    """把每个 GET 接口都打一遍，返回状态码。"""
    paths = [path for path, methods in client.app.openapi()["paths"].items() if "get" in methods]
    return {path: client.get(path.format(**ids)).status_code for path in paths}


def test_every_page_opens_on_data_from_the_old_version(tmp_path):
    old_database(tmp_path / "tasks.sqlite3")
    project = old_project(tmp_path, ["before"])
    # 早先的评测结果没有记「当初按什么条件评的」
    write_json(tmp_path / "evaluations" / "before.json", {"kind": "image", "checks": [], "metrics": {}, "task_id": "before"})

    with TestClient(create_app(settings_for(tmp_path)), raise_server_exceptions=False) as client:
        ids = {"task_id": "before", "project_id": project["id"], "recut_id": "0" * 32, "conversation_id": "0" * 32, "name": "0" * 16 + ".png", "split_id": "0" * 32, "pick_id": "0" * 32, "paper_id": "script-1", "proposal_id": "0" * 32}
        statuses = get_everything(client, ids)
        # 老数据里没有改片，也没有存下来的对话，更没有正在拆的镜头，也没挑过片
        for path in ("/api/recuts/{recut_id}", "/api/storyboards/splits/{split_id}", "/api/conversations/{conversation_id}", "/api/conversations/{conversation_id}/pictures/{name}",
                     "/api/conversations/{conversation_id}/papers/{paper_id}", "/api/conversations/{conversation_id}/papers/{paper_id}/download", "/api/conversations/{conversation_id}/papers/{paper_id}/proposals/{proposal_id}", "/api/creative/{pick_id}/looks/{task_id}.jpg"):
            assert statuses.pop(path) == 404
        assert {path: status for path, status in statuses.items() if status != 200} == {}

        # 老项目接着往下做：改字、出图、挑图、出视频
        url = f"/api/storyboards/{project['id']}"
        assert client.put(url, data={"subject": "周瑜", "style": "写实"}).status_code == 200
        assert client.put(f"{url}/shots/1", data={"scene": "周瑜回头", "motion": ""}).status_code == 200
        made = client.post(f"{url}/shots/1/candidates", data={"model": "fake", "request_id": "r1", "count": 1})
        assert made.status_code == 200
        candidate = made.json()["storyboard"]["shots"][0]["candidates"][-1]["id"]
        deadline = time.time() + 20
        while client.get(f"/api/tasks/{candidate}").json()["task"]["status"] != "succeeded" and time.time() < deadline:
            time.sleep(0.05)
        assert client.post(f"{url}/shots/1/select", data={"task_id": candidate}).status_code == 200
        assert client.post(f"{url}/shots/1/video", data={"model": "fake", "request_id": "r2"}).status_code == 200
        assert client.post(f"{url}/film").status_code == 400  # 只有一镜，说得清为什么接不了
        assert set(get_everything(client, ids).values()) <= {200, 404}


def test_one_broken_file_does_not_take_the_page_down(tmp_path):
    """老版本是直接往文件里写的，断过电的机器上可能留着半截文件。"""
    old_database(tmp_path / "tasks.sqlite3")
    write_json(tmp_path / "evaluations" / "before.json", {"kind": "image", "checks": [], "metrics": {}, "task_id": "before"})
    write_json(tmp_path / "verdicts" / "before.json", {"task_id": "before", "good": True, "problems": [], "note": "", "at": 1.0})
    (tmp_path / "evaluations" / "half.json").write_text('{"kind": "ima', encoding="utf-8")
    (tmp_path / "verdicts" / "half.json").write_text("", encoding="utf-8")
    (tmp_path / "storyboards").mkdir()
    (tmp_path / "storyboards" / "half.json").write_text('{"id": "ha', encoding="utf-8")

    with TestClient(create_app(settings_for(tmp_path)), raise_server_exceptions=False) as client:
        assert list(client.get("/api/evaluations").json()["evaluations"]) == ["before"]
        assert list(client.get("/api/verdicts").json()["verdicts"]) == ["before"]
        assert client.get("/api/evaluations/summary").status_code == 200
        assert client.get("/api/storyboards").json()["storyboards"] == []
        assert client.get("/api/pipeline").status_code == 200
        assert client.post("/api/intent", data={"text": "画一只猫", "method": "rules"}).status_code == 200


@pytest.mark.parametrize("content", ["", '{"version": "1", "ro', "{}", "[]", '{"rows": [{"scene": "改过名的场景", "capability": "t2i", "model": "x"}]}'])
@pytest.mark.parametrize("broken", ["scoreboard.json", "samples.json", "votes.json"])
def test_broken_scene_scores_do_not_take_the_page_down(tmp_path, monkeypatch, broken, content):
    if broken == "scoreboard.json":
        path, real = tmp_path / broken, store.load_scoreboard
        monkeypatch.setattr(store, "load_scoreboard", lambda: real(path))
    else:
        path = tmp_path / "benchmark" / broken
        path.parent.mkdir()
        content = content if "rows" not in content else "半截"
    path.write_text(content, encoding="utf-8")
    with TestClient(create_app(settings_for(tmp_path)), raise_server_exceptions=False) as client:
        for address in ("/api/benchmark", "/api/benchmark/pair", "/api/pipeline", "/api/repairs"):
            assert client.get(address).status_code == 200, address
        assert client.post("/api/intent", data={"text": "画一只猫", "method": "rules"}).status_code == 200


def test_a_vote_is_never_written_over_broken_votes(tmp_path, monkeypatch):
    path = tmp_path / "benchmark" / "votes.json"
    path.parent.mkdir()
    path.write_text('{"以前的票": ', encoding="utf-8")
    pair = {"id": "x", "scene": "promo_poster", "prompt": "", "left": "a.png", "right": "b.png"}
    monkeypatch.setattr(routes, "_pairs", lambda request: [pair])
    with TestClient(create_app(settings_for(tmp_path)), raise_server_exceptions=False) as client:
        number = client.get("/api/benchmark/pair").json()["pair"]["number"]
        answer = client.post("/api/benchmark/votes", data={"number": number, "choice": "left"})
    assert answer.status_code == 500 and "votes.json 坏了" in answer.json()["detail"]
    assert path.read_text(encoding="utf-8") == '{"以前的票": '


# ---- 花了钱的结果 ----

def test_a_paid_picture_survives_a_locked_database(tmp_path):
    """图刚回来，外面有个程序占着数据库，记不上账。图要先留在硬盘上，重启后认回来，不能白花钱。"""
    path = tmp_path / "tasks.sqlite3"
    store, outside = TaskStore(path), sqlite3.connect(path, isolation_level=None)
    store._connection.execute("PRAGMA busy_timeout = 50")

    class LockedOnReturn(FakeProvider):
        async def submit(self, request):
            outcome = await super().submit(request)
            outside.execute("BEGIN IMMEDIATE")
            return outcome

    service = TaskService(store, {"fake": LockedOnReturn()}, tmp_path / "files", 60.0)
    task, _ = service.create_task(
        model="fake", capability=Capability.TEXT_TO_IMAGE, prompt="一只猫", seed=1, params={}, input_image=None, request_id="r"
    )
    with pytest.raises(sqlite3.OperationalError):
        asyncio.run(service.submit(task.id))
    outside.execute("ROLLBACK")
    outside.close()

    assert service.recover_after_restart() == []
    found = store.get(task.id)
    assert found.status is TaskStatus.SUCCEEDED and found.error_message is None
    assert Path(found.result_path).stat().st_size > 0 and sidecar_path_for(Path(found.result_path)).is_file()
    store.close()
