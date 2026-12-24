"""型号接在真的连接上走一遍：平台的型号 → app/connect/ 的客户端 → 测试进程里的假 MCP 服务。不联网，不花积分。

test_libtv.py 里连接是假的，管的是型号自己的规矩；这里管两块接起来对不对，尤其是断线的时候会不会交两次。
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.providers.base import ProviderError, RemoteState
from app.providers.libtv import KLING_4_5, LibTVVideoProvider, Studio
from app.connect.libtv import LibTV
from app.tasks.models import Capability, ErrorKind, TaskStatus
from app.tasks.service import TaskService
from app.tasks.store import TaskStore
from tests.connect_helpers import FakeLibTV as FakeService, ToolError, connect
from tests.provider_helpers import RESULT_FILE_HOST, RecordingServer, generation_request

PARAMS = {"resolution": "480p", "duration": 3, "ratio": "16:9"}
CLIP = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256))


class Canvas:
    """假的 LibTV 画布：建项目、交生成、查状态、读节点。节点按名字也能找到，和真的一样。"""

    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self.broke = False  # 没积分了

    def tools(self) -> dict:
        return {
            "list_projects": lambda given: {"data": {"projectMetaList": []}},
            "create_project": lambda given: {"projectId": "p1"},
            "target_project": lambda given: {"projectId": "p1", "canEdit": True},
            "create_node": self.create_node,
            "task_status": self.task_status,
            "read_node": self.read_node,
        }

    def create_node(self, given: dict) -> dict:
        if self.broke:
            raise ToolError("INSUFFICIENT_CREDITS: not enough credits")
        number = len(self.nodes) + 1
        self.nodes[f"v-{number}"] = {"name": given["name"], "taskId": f"2026122500{number}", "url": []}
        return {"ok": True, "task_id": f"2026122500{number}", "operationResult": {"subjectNodeId": f"v-{number}"}}

    def task_status(self, given: dict) -> dict:
        key, node = next((key, node) for key, node in self.nodes.items() if node["taskId"] == given["task_id"])
        if not node["url"]:
            return {"readiness": "PROCESSING", "outcome": None, "error": None, "artifacts": []}
        return {"readiness": "TERMINAL_READY", "outcome": "SUCCEEDED", "artifacts": [{"kind": "video", "node_key": key}]}

    def read_node(self, given: dict) -> dict:
        for key, node in self.nodes.items():
            if given["node"] in (key, node["name"]):
                return {"nodeId": key, "node": {"data": {"url": node["url"], "taskInfo": {"taskId": node["taskId"]}}}}
        raise ToolError("NODE_NOT_FOUND: 没见过真的，编的")


@pytest.fixture()
def canvas() -> Canvas:
    return Canvas()


@pytest.fixture()
def service(canvas) -> FakeService:
    fake = FakeService()
    fake.tools |= canvas.tools()
    fake.sse_piece = 7  # 照真的那样一小段一小段推，汉字会断在中间
    return fake


def submits(service: FakeService) -> int:
    return [name for name, _ in service.ran].count("create_node")


def run(tmp_path, service: FakeService, scene):
    """连好 LibTV，造一个可灵型号，把 scene(型号) 跑完。"""

    async def no_wait(seconds: float) -> None:
        pass

    async def everything():
        libtv = LibTV(tmp_path / "connect", service.transport, service.clock)
        await connect(libtv, service)
        files = RecordingServer(lambda request: httpx.Response(200, content=CLIP))
        return await scene(LibTVVideoProvider(KLING_4_5, Studio(libtv, tmp_path / "project.json", files.transport, no_wait)))

    return asyncio.run(everything())


def test_from_the_prompt_to_the_original_file(tmp_path, service, canvas):
    async def scene(kling):
        sent = await kling.submit(generation_request(Capability.TEXT_TO_VIDEO, PARAMS))
        waiting = await kling.query(sent.provider_task_id)
        canvas.nodes["v-1"]["url"] = [f"https://{RESULT_FILE_HOST}/clip.mp4"]
        service.now += 7200  # 片子做了很久，令牌早过期了：自动续上，接着查
        return waiting, await kling.query(sent.provider_task_id)

    waiting, done = run(tmp_path, service, scene)

    assert waiting.state is RemoteState.RUNNING
    assert (done.state, done.result_bytes, done.result_extension) == (RemoteState.SUCCEEDED, CLIP, "mp4")
    assert submits(service) == 1 and service.renewals == 1


def test_when_the_line_drops_after_the_submit_the_clip_is_found_not_paid_for_twice(tmp_path, service):
    async def drop_the_reply(request, respond):
        reply = await respond(request)
        if b'"create_node"' in request.content:
            raise httpx.ReadError("断线了", request=request)
        return reply

    async def scene(kling):
        service.meddle = drop_the_reply
        return await kling.submit(generation_request(Capability.TEXT_TO_VIDEO, PARAMS))

    assert run(tmp_path, service, scene).provider_task_id == "p1/v-1/20261225001"
    assert submits(service) == 1


def task_system(tmp_path, kling) -> tuple[TaskStore, TaskService, str]:
    """把型号装进任务系统，建好一条任务。重试不真的等。"""

    async def no_wait(seconds: float) -> None:
        pass

    store = TaskStore(tmp_path / "tasks.sqlite3")
    tasks = TaskService(store, {kling.name: kling}, tmp_path / "files", 1800.0, sleep=no_wait)
    task, _ = tasks.create_task(
        model=kling.name, capability=Capability.TEXT_TO_VIDEO, prompt="一只猫", seed=None, params=PARAMS, input_image=None, request_id="r",
    )
    return store, tasks, task.id


def test_whoever_sends_it_again_libtv_is_shown_the_same_key(tmp_path, service):
    """401 照规矩是在门口就被挡回来了，可以重发。万一它其实已经做了呢：令牌那一层、任务系统那一层都会重来，
    钥匙和名字还是同一个，LibTV 认得是同一条，不会扣两次。"""

    async def did_it_but_says_401(request, respond):
        reply = await respond(request)
        return httpx.Response(401) if b'"create_node"' in request.content else reply

    async def scene(kling):
        store, tasks, task_id = task_system(tmp_path, kling)
        service.meddle = did_it_but_says_401
        await tasks.submit(task_id)
        store.close()

    run(tmp_path, service, scene)
    sent = [(given["idempotencyKey"], given["name"]) for name, given in service.ran if name == "create_node"]
    assert len(sent) > 2 and len(set(sent)) == 1


def test_a_clip_lost_with_the_line_comes_back_when_asked_again(tmp_path, service, canvas):
    """提交的回音丢了，接下来一分多钟也一直连不上：只能标「提交结果不明」。网好了点「再查一次」，片子还是它，只交过一次。"""

    async def dead_line(request, respond):
        if b'"create_node"' in request.content:
            await respond(request)
            service.gone = True
        if getattr(service, "gone", False):
            raise httpx.ReadError("断线了", request=request)
        return await respond(request)

    async def scene(kling):
        store, tasks, task_id = task_system(tmp_path, kling)
        service.meddle = dead_line
        await tasks.submit(task_id)
        lost = store.get(task_id)
        service.meddle = None
        canvas.nodes["v-1"]["url"] = [f"https://{RESULT_FILE_HOST}/clip.mp4"]
        found = await tasks.requery(task_id)
        store.close()
        return lost, found

    lost, found = run(tmp_path, service, scene)
    assert lost.status is TaskStatus.SUBMIT_UNKNOWN and "再查一次" in lost.error_message
    assert found.status is TaskStatus.SUCCEEDED and (tmp_path / "files" / f"{found.id}.mp4").read_bytes() == CLIP
    assert submits(service) == 1


def test_running_out_of_credits_is_told_in_plain_words(tmp_path, service, canvas):
    canvas.broke = True

    async def scene(kling):
        await kling.submit(generation_request(Capability.TEXT_TO_VIDEO, PARAMS))

    with pytest.raises(ProviderError) as caught:
        run(tmp_path, service, scene)

    assert (caught.value.kind, caught.value.retryable) == (ErrorKind.PROVIDER, False)
    assert "积分不够" in str(caught.value) and submits(service) == 1
