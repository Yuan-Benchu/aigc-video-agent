"""LibTV 型号的测试。不联网、不授权、不花积分：连接那一块换成按剧本回话的假对象。

假的回话照以前真实调用的返回写，只留用得到的字段。标了「没见过」的几种是照它的使用说明猜的。
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses

import httpx
import pytest

from app.connect.libtv import CallUncertain, NotConnected, NotSent, ToolFailed
from app.providers import libtv
from app.providers.base import ProviderError, RemoteState, SubmitUncertainError
from app.providers.libtv import HAPPY_WAN, KLING_4_5, LIBTV_MODELS, MINIMAX_H3, WAN_3, LibTVVideoProvider, Studio
from app.tasks.models import Capability, ErrorKind, TaskStatus
from app.tasks.service import TaskService
from app.tasks.store import TaskStore
from tests.provider_helpers import RESULT_FILE_HOST, RecordingServer, generation_request, write_small_image

PROJECT = "0123456789abcdef0123456789abcdef"
NODE = "v-AbCdEf1234"
TASK = "20260101000000000000001"
REMOTE = f"{PROJECT}/{NODE}/{TASK}"
VIDEO_URL = f"https://{RESULT_FILE_HOST}/video/0a1b2c3d.mp4"
UPLOAD_URL = f"https://{RESULT_FILE_HOST}/upload/0a1b.png?Signature=ab%2Bcd%3D&partNumber=1"
VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256))
TEXT_PARAMS = {"resolution": "480p", "duration": 5, "ratio": "9:16"}
FRAME_PARAMS = {"resolution": "480p", "duration": 5}

EMPTY_LIST = {"data": {"projectMetaList": [], "total": 0}}
CREATED = {"projectId": PROJECT, "status": "completed", "projectContext": "不该出现在记录里的凭据"}
STILL_THERE = {"projectId": PROJECT, "canEdit": True}
ACCEPTED = {
    "ok": True, "task_id": TASK, "taskKind": "generation", "status": "accepted",
    "operationResult": {"subjectNodeId": NODE, "subjectNodeType": "video"},
}
REJECTED = {
    "ok": False, "task_id": None, "status": "generation_rejected",
    "operationResult": {"subjectNodeId": NODE},
    "generation": {"code": "INVALID_ARGUMENT", "message": "LibTV rejected the generation request", "retryable": False},
}
TICKET = {"uploadId": "0A1B", "path": "upload-images/x/0a1b.png", "parts": [{"partNumber": 1, "url": UPLOAD_URL, "method": "PUT"}]}
IMAGE_READY = {"status": "completed", "nodeId": "i-AbCdEf5678", "resource": {"review": {"state": "passed"}}}
IMAGE_WAITING = {"status": "review_pending", "nodeId": None, "resource": {"review": {"state": "reviewing"}}}
PROCESSING = {"readiness": "PROCESSING", "outcome": None, "error": None, "artifacts": []}
DONE = {"readiness": "TERMINAL_READY", "outcome": "SUCCEEDED", "error": None, "artifacts": [{"kind": "video", "node_key": NODE}]}
BUSY = ToolFailed(
    "Error executing tool create_node: PROJECT_WRITE_BUSY: Another write is still running. "
    "Retry shortly with the same idempotencyKey.", True,
)


def failed_task(code: str, summary: str = "") -> dict:
    return {"readiness": "TERMINAL_READY", "outcome": "FAILED", "error": {"code": code, "summary": summary}, "artifacts": []}


def node_with(**data) -> dict:
    return {"nodeId": NODE, "node": {"id": NODE, "type": "video", "data": data}}


class FakeLibTV:
    """假的连接：每个工具按排好的剧本回话，剧本里放的是异常就抛出来，最后一句一直用。"""

    def __init__(self, connected: bool = True, **script) -> None:
        self.connected = connected
        self.calls: list[tuple[str, dict]] = []
        usual = {"target_project": STILL_THERE, "list_projects": EMPTY_LIST, "create_project": CREATED, "create_node": ACCEPTED}
        self._script = {
            tool: list(steps) if isinstance(steps, (list, tuple)) else [steps] for tool, steps in (usual | script).items()
        }

    async def call(self, tool: str, arguments: dict) -> dict:
        self.calls.append((tool, arguments))
        await asyncio.sleep(0)  # 让别的任务插得进来，排队那条测试才有意义
        steps = self._script[tool]
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if isinstance(step, Exception):
            raise step
        return step

    def tools(self) -> list[str]:
        return [tool for tool, _ in self.calls]

    def sent(self, tool: str) -> list[dict]:
        return [arguments for name, arguments in self.calls if name == tool]


def file_server(put_status: int = 200) -> RecordingServer:
    """收首帧图、发原片的那台文件服务器。"""
    return RecordingServer(
        lambda request: httpx.Response(put_status, text="SignatureDoesNotMatch" if put_status != 200 else "")
        if request.method == "PUT" else httpx.Response(200, content=VIDEO_BYTES)
    )


def build(tmp_path, fake, model=KLING_4_5, server=None) -> tuple[LibTVVideoProvider, list[float]]:
    slept: list[float] = []

    async def record_sleep(seconds: float) -> None:
        slept.append(seconds)

    studio = Studio(fake, tmp_path / "libtv_project.json", (server or file_server()).transport, record_sleep)
    return LibTVVideoProvider(model, studio), slept


def submit(provider, capability=Capability.TEXT_TO_VIDEO, params=TEXT_PARAMS, image=None, task_id=""):
    request = dataclasses.replace(generation_request(capability, params, image), task_id=task_id)
    return asyncio.run(provider.submit(request))


# ---- 提交 ----

def test_text_to_video_makes_the_project_then_submits_one_clip(tmp_path):
    fake = FakeLibTV()
    provider, _ = build(tmp_path, fake)

    outcome = submit(provider)

    assert fake.tools() == ["list_projects", "create_project", "create_node"]
    assert fake.sent("create_project")[0]["name"] == "泡泡片场"
    sent = fake.sent("create_node")[0]
    assert {name: sent[name] for name in ("projectId", "nodeType", "model", "intent", "prompt", "params", "run")} == {
        "projectId": PROJECT,
        "nodeType": "video",
        "model": "kling-v4-5",
        "intent": "generate",
        "prompt": "一只橘猫在窗台上晒太阳",
        "params": {"resolution": "480p", "duration": 5, "ratio": "9:16", "count": 1},
        "run": True,
    }
    assert "startFrameNode" not in sent
    assert outcome.provider_task_id == REMOTE
    assert "凭据" not in str(outcome.raw_request) + str(outcome.raw_response)


@pytest.mark.parametrize(
    "model, params, sent",
    [
        (WAN_3, {"resolution": "480P", "duration": 2, "ratio": "16:9"},
         {"resolution": "480P", "duration": 2, "ratio": "16:9", "count": 1, "enableSound": "off", "extendPrompt": 0}),
        (HAPPY_WAN, {"resolution": "480P", "duration": 45, "ratio": "21:9"},
         {"resolution": "480P", "duration": 45, "ratio": "21:9", "count": 1, "enableSound": "off"}),  # 它的参数表里没有 extendPrompt，多写一个会被退回来
        (MINIMAX_H3, {"resolution": "768P", "duration": 5, "ratio": "21:9"},
         {"resolution": "768P", "duration": 5, "ratio_t2v": "21:9", "count": 1}),
    ],
)
def test_each_model_gets_the_parameters_its_own_contract_names(tmp_path, model, params, sent):
    fake = FakeLibTV()
    submit(build(tmp_path, fake, model)[0], params=params)
    assert fake.sent("create_node")[0]["params"] == sent


def test_first_frame_is_uploaded_as_raw_bytes_and_becomes_the_start_frame(tmp_path):
    fake = FakeLibTV(upload_ticket=TICKET, upload_complete={"file_ref": "凭据"}, upload_media=IMAGE_READY)
    server = file_server()
    image = write_small_image(tmp_path)

    submit(build(tmp_path, fake, server=server)[0], Capability.IMAGE_TO_VIDEO, FRAME_PARAMS, image)

    assert fake.tools()[2:] == ["upload_ticket", "upload_complete", "upload_media", "create_node"]
    ticket = fake.sent("upload_ticket")[0]
    assert (ticket["file_name"], ticket["file_size"]) == ("first_frame.png", image.stat().st_size)
    assert ticket["part_size"] >= ticket["file_size"]
    put = server.requests[0]
    assert (put.method, str(put.url), put.content) == ("PUT", UPLOAD_URL, image.read_bytes())
    assert "content-type" not in put.headers  # 多一个头，签名就对不上
    assert fake.sent("upload_complete")[0] == {"path": TICKET["path"], "upload_id": "0A1B"}
    sent = fake.sent("create_node")[0]
    assert sent["startFrameNode"] == "i-AbCdEf5678"
    assert sent["params"] == {"resolution": "480p", "duration": 5, "count": 1}  # 比例跟着图走，传了会被拒


def test_wan_first_frame_follows_the_picture_ratio(tmp_path):
    fake = FakeLibTV(upload_ticket=TICKET, upload_complete={"file_ref": "x"}, upload_media=IMAGE_READY)
    provider, _ = build(tmp_path, fake, WAN_3)

    submit(provider, Capability.IMAGE_TO_VIDEO, {"resolution": "480P", "duration": 2}, write_small_image(tmp_path))

    assert fake.sent("create_node")[0]["params"]["ratio"] == "adaptive"
    assert [field.name for field in provider.param_fields(Capability.IMAGE_TO_VIDEO)] == ["resolution", "duration"]


def test_first_frame_under_review_is_asked_again_with_the_same_words(tmp_path):
    fake = FakeLibTV(upload_ticket=TICKET, upload_complete={"file_ref": "x"}, upload_media=[IMAGE_WAITING, IMAGE_WAITING, IMAGE_READY])
    provider, slept = build(tmp_path, fake)

    submit(provider, Capability.IMAGE_TO_VIDEO, FRAME_PARAMS, write_small_image(tmp_path))

    asked = fake.sent("upload_media")
    assert len(asked) == 3 and asked[0] == asked[1] == asked[2]
    assert len(fake.sent("upload_ticket")) == 1 and slept == [5.0, 10.0]


@pytest.mark.parametrize(
    "script, put_status, kind",
    [
        # 没见过：审核不过的首帧图长什么样，照同类字段猜的
        ({"upload_media": {"status": "review_rejected", "nodeId": None, "errorCode": "REVIEW_REJECTED", "message": "图片审核未通过"}},
         200, ErrorKind.PROMPT),
        ({"upload_media": IMAGE_WAITING}, 200, ErrorKind.PROVIDER),
        ({"upload_media": IMAGE_READY}, 403, ErrorKind.PROVIDER),
    ],
)
def test_nothing_is_submitted_when_the_first_frame_does_not_get_in(tmp_path, script, put_status, kind):
    fake = FakeLibTV(upload_ticket=TICKET, upload_complete={"file_ref": "x"}, **script)
    provider, _ = build(tmp_path, fake, server=file_server(put_status))

    with pytest.raises(ProviderError) as caught:
        submit(provider, Capability.IMAGE_TO_VIDEO, FRAME_PARAMS, write_small_image(tmp_path))

    assert (caught.value.kind, caught.value.retryable) == (kind, False)
    assert "create_node" not in fake.tools()


# ---- 「泡泡片场」那个项目 ----

def test_the_project_is_remembered_after_a_restart(tmp_path):
    submit(build(tmp_path, FakeLibTV())[0])
    later = FakeLibTV()

    submit(build(tmp_path, later)[0])

    assert later.tools() == ["target_project", "create_node"]


def test_an_existing_project_is_reused_only_when_the_name_is_exactly_the_same(tmp_path):
    listed = {"data": {"projectMetaList": [{"uuid": "别人的", "name": "泡泡片场_旧"}, {"uuid": PROJECT, "name": "泡泡片场"}]}}
    fake = FakeLibTV(list_projects=listed)

    submit(build(tmp_path, fake)[0])

    assert fake.tools() == ["list_projects", "create_node"]
    assert fake.sent("create_node")[0]["projectId"] == PROJECT


def test_a_deleted_project_is_looked_for_again_but_a_hiccup_never_makes_a_second_one(tmp_path):
    submit(build(tmp_path, FakeLibTV())[0])

    gone = FakeLibTV(target_project=ToolFailed("Error executing tool target_project: PROJECT_NOT_FOUND: 没见过，猜的", False))
    submit(build(tmp_path, gone)[0])
    assert gone.tools() == ["target_project", "list_projects", "create_project", "create_node"]

    hiccup = FakeLibTV(target_project=CallUncertain("读超时"))
    with pytest.raises(ProviderError) as caught:
        submit(build(tmp_path, hiccup)[0])
    assert hiccup.tools() == ["target_project"]
    assert (caught.value.kind, caught.value.retryable) == (ErrorKind.NETWORK, True)  # 还没到扣积分那一步，可以重来


def test_two_clips_at_once_share_one_project_and_write_one_at_a_time(tmp_path):
    fake = FakeLibTV()
    kling, _ = build(tmp_path, fake)
    wan = LibTVVideoProvider(WAN_3, kling._studio)
    writing: list[int] = []
    usual = fake.call

    async def watched(tool, arguments):
        if tool != "create_node":
            return await usual(tool, arguments)
        writing.append(1)
        assert len(writing) == 1  # 同一个项目同时只能写一处
        await asyncio.sleep(0.05)  # 写得慢一点：没排队的话，另一条这时候就撞上来了
        writing.pop()
        return await usual(tool, arguments)

    fake.call = watched

    async def both():
        await asyncio.gather(
            kling.submit(generation_request(Capability.TEXT_TO_VIDEO, TEXT_PARAMS)),
            wan.submit(generation_request(Capability.TEXT_TO_VIDEO, {"resolution": "480P", "duration": 2, "ratio": "16:9"})),
        )

    asyncio.run(both())
    assert len(fake.sent("create_project")) == 1
    assert len(fake.sent("create_node")) == 2


# ---- 没回音、正忙 ----

def test_a_lost_reply_is_never_sent_again_and_the_clip_is_found_by_its_name(tmp_path):
    started = node_with(url=[], taskInfo={"status": 1, "loading": True, "taskId": TASK})
    fake = FakeLibTV(create_node=CallUncertain("读超时"), read_node=[ToolFailed("NODE_NOT_FOUND", False), started])
    provider, _ = build(tmp_path, fake)

    outcome = submit(provider)

    assert len(fake.sent("create_node")) == 1
    assert fake.sent("read_node")[0] == {"node": fake.sent("create_node")[0]["name"], "projectId": PROJECT}
    assert outcome.provider_task_id == REMOTE


@pytest.mark.parametrize(
    "create_node, read_node",
    [
        (CallUncertain("读超时"), ToolFailed("NODE_NOT_FOUND", False)),
        (CallUncertain("读超时"), node_with(url=[])),  # 节点建了，生成没排上
        (ToolFailed("LibTV 没说原因（-32603）", True), ToolFailed("NODE_NOT_FOUND", False)),  # 它自己出错：说不准做没做，不能当成没交
        (ToolFailed("Error executing tool create_node: UPSTREAM_TIMEOUT: x", False), node_with(url=[])),
        ({"ok": True, "task_id": "cop_6f4c", "operationResult": {"subjectNodeId": NODE}}, node_with(url=[])),
    ],
)
def test_when_nothing_is_found_it_says_unknown_instead_of_sending_again(tmp_path, create_node, read_node):
    fake = FakeLibTV(create_node=create_node, read_node=read_node)

    with pytest.raises(SubmitUncertainError):
        submit(build(tmp_path, fake)[0])

    assert len(fake.sent("create_node")) == 1


def test_an_error_nobody_has_seen_is_checked_in_the_project_before_it_counts_as_refused(tmp_path):
    """没见过的错，不能直接当成「没交成」：也许片子已经在出了，积分也扣了。"""
    strange = ToolFailed("Error executing tool create_node: SOMETHING_NEW: 没见过，编的", False)
    made = FakeLibTV(create_node=strange, read_node=node_with(url=[], taskInfo={"status": 1, "taskId": TASK}))
    assert submit(build(tmp_path, made)[0]).provider_task_id == REMOTE
    assert len(made.sent("create_node")) == 1

    for look in (ToolFailed("NODE_NOT_FOUND", False), node_with(url=[])):
        not_made = FakeLibTV(create_node=strange, read_node=look)
        with pytest.raises(ProviderError) as caught:
            submit(build(tmp_path, not_made)[0])
        assert (caught.value.kind, caught.value.retryable) == (ErrorKind.PROGRAM, False)
        assert "SOMETHING_NEW" in str(caught.value)
        assert (len(not_made.sent("create_node")), len(not_made.sent("read_node"))) == (1, 1)

    cannot_look = FakeLibTV(create_node=strange, read_node=CallUncertain("读超时"))  # 看都看不了：不能说没交成
    with pytest.raises(SubmitUncertainError):
        submit(build(tmp_path, cannot_look)[0])


def test_when_libtv_cannot_even_be_reached_it_is_safe_to_try_again(tmp_path):
    fake = FakeLibTV(create_node=NotSent("连不上 LibTV"))
    with pytest.raises(ProviderError) as caught:
        submit(build(tmp_path, fake)[0])
    assert (caught.value.kind, caught.value.retryable) == (ErrorKind.NETWORK, True)
    assert "read_node" not in fake.tools()  # 工具肯定没跑，不用去项目里找


def test_a_busy_project_is_retried_with_the_same_key_and_the_same_words(tmp_path):
    too_often = ToolFailed("LibTV 没收这次请求（HTTP 429）：slow down", True)
    fake = FakeLibTV(create_node=[BUSY, too_often, ACCEPTED])
    provider, slept = build(tmp_path, fake)

    assert submit(provider).provider_task_id == REMOTE

    sent = fake.sent("create_node")
    assert len(sent) == 3 and sent[0] == sent[1] == sent[2]
    assert slept == [3.0, 6.0]


def test_a_project_that_stays_busy_gives_up_without_asking_the_task_system_to_retry(tmp_path):
    with pytest.raises(ProviderError) as caught:
        submit(build(tmp_path, FakeLibTV(create_node=BUSY))[0])
    assert (caught.value.kind, caught.value.retryable) == (ErrorKind.PROVIDER, False)
    assert "没扣积分" in str(caught.value)


def test_one_platform_task_is_one_paid_clip_however_often_it_is_sent(tmp_path):
    """名字和 idempotencyKey 跟着平台的任务号走：不管哪一层重来，LibTV 都认得是同一条，不会扣两次。"""
    fake = FakeLibTV()
    provider, _ = build(tmp_path, fake)

    for task_id in ("0a1b2c3d4e5f6071", "0a1b2c3d4e5f6071", "ffeeddccbbaa9988"):
        submit(provider, task_id=task_id)

    first, again, another = ((sent["name"], sent["idempotencyKey"]) for sent in fake.sent("create_node"))
    assert first == again == ("可灵 4.5 Preview 0a1b2c3d4e5f", "paopao-video-0a1b2c3d4e5f6071")
    assert another[0] != first[0] and another[1] != first[1]


def test_without_a_node_number_the_name_finds_the_clip(tmp_path):
    fake = FakeLibTV(create_node={"ok": True, "task_id": TASK}, task_status=DONE | {"artifacts": []}, read_node=node_with(url=[VIDEO_URL]))
    provider, _ = build(tmp_path, fake)
    sent = submit(provider)
    assert asyncio.run(provider.query(sent.provider_task_id)).state is RemoteState.SUCCEEDED
    assert fake.sent("read_node")[0]["node"] == fake.sent("create_node")[0]["name"]


def test_a_clip_lost_when_the_line_dropped_is_found_later_by_name(tmp_path):
    started = node_with(url=[], taskInfo={"status": 1, "taskId": TASK})
    fake = FakeLibTV(create_node=CallUncertain("读超时"), read_node=CallUncertain("还是没有网"))
    provider, _ = build(tmp_path, fake)
    with pytest.raises(SubmitUncertainError):
        submit(provider, task_id="0a1b2c3d4e5f6071")

    later = FakeLibTV(read_node=started)  # 平台重启过，网也好了
    assert asyncio.run(build(tmp_path, later)[0].look_again("0a1b2c3d4e5f6071")) == REMOTE
    assert later.calls == [("read_node", {"node": fake.sent("create_node")[0]["name"], "projectId": PROJECT})]


@pytest.mark.parametrize(
    "connected, read_node, words",
    [
        (True, ToolFailed("Error executing tool read_node: NODE_NOT_FOUND: 没见过，编的", False), "多半没交成"),
        (True, node_with(url=[]), "多半没交成"),  # 节点建了，生成没排上
        (True, CallUncertain("读超时"), "没有回音"),  # 没问到，不能说没有
        (False, node_with(url=[]), "先连接 LibTV"),
    ],
)
def test_looking_again_never_says_not_there_when_it_could_not_look(tmp_path, connected, read_node, words):
    submit(build(tmp_path, FakeLibTV())[0])  # 项目建好、记住了
    fake = FakeLibTV(connected=connected, read_node=read_node)
    with pytest.raises(ProviderError, match=words):
        asyncio.run(build(tmp_path, fake)[0].look_again("0a1b2c3d4e5f6071"))
    assert "create_node" not in fake.tools()


def test_looking_for_a_clip_before_any_project_exists_calls_nothing(tmp_path):
    fake = FakeLibTV()
    with pytest.raises(ProviderError, match="多半没交成"):
        asyncio.run(build(tmp_path, fake)[0].look_again("0a1b2c3d4e5f6071"))
    assert fake.calls == []


def test_only_an_error_code_counts_as_a_refusal_not_a_chinese_word_in_passing(tmp_path):
    """「等审核结果时断线了」里也有「审核」，可那是说不准：先去看一眼，片子也许已经在出了。"""
    vague = ToolFailed("Error executing tool create_node: INTERNAL: 等待内容审核结果时连接中断", False)
    made = FakeLibTV(create_node=vague, read_node=node_with(url=[], taskInfo={"taskId": TASK}))
    assert submit(build(tmp_path, made)[0]).provider_task_id == REMOTE
    assert len(made.sent("create_node")) == 1


# ---- 明确被拒 ----

@pytest.mark.parametrize(
    "reply, kind, words",
    [
        # 积分不够：说明书里有这个码，真实的回话没见过，两种样子都要认
        (ToolFailed("Error executing tool create_node: INSUFFICIENT_CREDITS: not enough credits", True), ErrorKind.PROVIDER, "积分不够"),
        ({**REJECTED, "generation": {"code": "INSUFFICIENT_CREDITS", "message": "x", "actionUrl": "https://www.libtv.com/充值"}},
         ErrorKind.PROVIDER, "https://www.libtv.com/充值"),
        (ToolFailed("Error executing tool create_node: COMMERCIAL_BLOCKED: https://www.libtv.com/会员", False),
         ErrorKind.PROVIDER, "https://www.libtv.com/会员"),
        (REJECTED, ErrorKind.PROGRAM, "INVALID_ARGUMENT"),
        (ToolFailed("Error executing tool create_node: NODE_VALIDATION_FAILED: 入边组合校验失败", False), ErrorKind.PROGRAM, "入边组合校验失败"),
        (NotConnected("授权过期了"), ErrorKind.PROVIDER, "先连接 LibTV"),
    ],
)
def test_a_clear_refusal_is_sorted_and_never_retried(tmp_path, reply, kind, words):
    fake = FakeLibTV(create_node=reply, read_node=node_with(url=[]))

    with pytest.raises(ProviderError) as caught:
        submit(build(tmp_path, fake)[0])

    assert (caught.value.kind, caught.value.retryable) == (kind, False)
    assert words in str(caught.value)
    assert len(fake.sent("create_node")) == 1


def test_a_prompt_that_is_too_long_is_refused_before_anything_is_called(tmp_path):
    fake = FakeLibTV()
    provider, _ = build(tmp_path, fake, MINIMAX_H3)
    request = generation_request(Capability.TEXT_TO_VIDEO, {"resolution": "768P", "duration": 5, "ratio": "16:9"})
    object.__setattr__(request, "prompt", "字" * 2_001)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(provider.submit(request))

    assert caught.value.kind is ErrorKind.PROMPT
    assert "2,001" in str(caught.value) and "2,000" in str(caught.value)
    assert fake.calls == []


# ---- 查和下载 ----

def query(provider):
    return asyncio.run(provider.query(REMOTE))


def test_a_waiting_clip_costs_one_small_question(tmp_path):
    fake = FakeLibTV(task_status=PROCESSING)

    assert query(build(tmp_path, fake)[0]).state is RemoteState.RUNNING

    assert fake.calls == [("task_status", {"task_id": TASK, "project_id": PROJECT})]


def test_a_finished_clip_is_downloaded_byte_for_byte(tmp_path):
    fake = FakeLibTV(task_status=DONE, read_node=node_with(url=[VIDEO_URL], taskInfo={"status": 2}))

    outcome = query(build(tmp_path, fake)[0])

    assert fake.sent("read_node") == [{"node": NODE, "projectId": PROJECT}]
    assert outcome.state is RemoteState.SUCCEEDED
    assert outcome.result_bytes == VIDEO_BYTES
    assert outcome.result_extension == "mp4"


@pytest.mark.parametrize("data", [{"url": []}, {}, {"url": None}, {"url": [None, 7]}, {"video": VIDEO_URL}])
def test_a_finished_clip_without_an_address_is_asked_again_and_the_reason_is_told(tmp_path, data):
    fake = FakeLibTV(task_status=DONE, read_node=node_with(**data, taskInfo={"status": 1}))
    with pytest.raises(ProviderError, match="没给片子的地址") as caught:
        query(build(tmp_path, fake)[0])
    assert caught.value.retryable


@pytest.mark.parametrize("change", [
    {"outcome": "SUCCESS"}, {"outcome": "succeeded"}, {"outcome": None}, {"readiness": "DONE"}, {"readiness": None}, {"artifacts": None}, {"artifacts": ["x"]},
])
@pytest.mark.parametrize("url", [[VIDEO_URL], VIDEO_URL])
def test_when_libtv_changes_its_words_a_finished_clip_is_still_a_finished_clip(tmp_path, change, url):
    """积分已经扣了。写成「模型没生成出来」，人只会再点一次，再扣一次。成没成，以节点上有没有片子为准。"""
    outcome = query(build(tmp_path, FakeLibTV(task_status=DONE | change, read_node=node_with(url=url)))[0])
    assert (outcome.state, outcome.result_bytes) == (RemoteState.SUCCEEDED, VIDEO_BYTES)


@pytest.mark.parametrize("task", [
    {"readiness": "QUEUED", "outcome": None}, {"readiness": "WAITING"}, {"readiness": "RETRYING", "error": {"code": "UPSTREAM", "summary": "再试一次"}},
])
def test_a_waiting_word_nobody_has_seen_is_still_waiting(tmp_path, task):
    assert query(build(tmp_path, FakeLibTV(task_status=task, read_node=node_with(url=[])))[0]).state is RemoteState.RUNNING


@pytest.mark.parametrize("page", [b"<!doctype html><p>proxy login</p>", b'{"error": "expired"}', b""])
def test_a_web_page_is_never_saved_as_a_clip(tmp_path, page):
    fake = FakeLibTV(task_status=DONE, read_node=node_with(url=[VIDEO_URL]))
    server = RecordingServer(lambda request: httpx.Response(200, content=page))
    with pytest.raises(ProviderError, match="不是视频"):
        query(build(tmp_path, fake, server=server)[0])


def test_a_clip_that_cannot_be_downloaded_says_it_is_ready_and_where(tmp_path):
    fake = FakeLibTV(task_status=DONE, read_node=node_with(url=[VIDEO_URL]))
    with pytest.raises(ProviderError, match="片子做好了") as caught:
        query(build(tmp_path, fake, server=RecordingServer(lambda request: httpx.Response(403)))[0])
    assert VIDEO_URL in str(caught.value) and caught.value.retryable


@pytest.mark.parametrize(
    "task, node, kind, words",
    [
        (failed_task("REVIEW_REJECTED", "content blocked by moderation (API_INPUT_POLICY_VIOLATION)"),
         node_with(taskInfo={"status": 3, "failedReason": "视频审核未通过，积分将会在2小时内返还，请调整素材或描述后重试"}),
         ErrorKind.PROMPT, "2小时内返还"),
        (failed_task("GENERATION_FAILED"), node_with(taskInfo={"status": 3, "failedReason": "请求超时，请稍后重试"}),
         ErrorKind.PROVIDER, "请求超时"),
        (failed_task("GENERATION_FAILED", "no video data"), node_with(taskInfo={"status": 3, "failedReason": ""}),
         ErrorKind.MODEL_LIMIT, "no video data"),
        (failed_task("REVIEW_REJECTED", "视频审核未通过"), ToolFailed("NODE_NOT_FOUND", False), ErrorKind.PROMPT, "视频审核未通过"),
        (failed_task("GENERATION_FAILED"), node_with(taskInfo={"status": 3, "failedReason": "积分余额不足，请充值"}), ErrorKind.PROVIDER, "积分不够"),
        # 下面三种没见过，编的：说法换了，可是写清了没成
        (DONE | {"outcome": "CANCELLED"}, node_with(url=[], taskInfo={"failedReason": "已取消"}), ErrorKind.MODEL_LIMIT, "已取消"),
        (failed_task("REVIEW_REJECTED", "视频审核未通过") | {"outcome": None}, node_with(url=[]), ErrorKind.PROMPT, "视频审核未通过"),
        (failed_task("REVIEW_REJECTED") | {"error": "视频审核未通过"}, node_with(url=[]), ErrorKind.PROMPT, "视频审核未通过"),
    ],
)
def test_a_failed_clip_is_sorted_with_the_words_libtv_gave(tmp_path, task, node, kind, words):
    outcome = query(build(tmp_path, FakeLibTV(task_status=task, read_node=node))[0])

    assert (outcome.state, outcome.error_kind) == (RemoteState.FAILED, kind)
    assert words in outcome.error_message


@pytest.mark.parametrize("reply", [CallUncertain("读超时"), NotConnected("授权过期了"), {"text": "Bad Gateway"}])
def test_a_question_that_goes_wrong_is_not_a_failed_clip(tmp_path, reply):
    with pytest.raises(ProviderError):
        query(build(tmp_path, FakeLibTV(task_status=reply))[0])


def test_a_silent_libtv_does_not_hold_up_the_other_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(libtv, "ASYNC_CALL_TIMEOUT_SECONDS", 0.01)
    fake = FakeLibTV()

    async def never(tool, arguments):
        await asyncio.sleep(60)

    fake.call = never
    with pytest.raises(ProviderError) as caught:
        query(build(tmp_path, fake)[0])
    assert caught.value.kind is ErrorKind.NETWORK


# ---- LibTV 改了返回的样子 ----

REPLIES = {
    "list_projects": {"data": {"projectMetaList": [{"uuid": PROJECT, "name": "泡泡片场"}]}}, "create_project": CREATED,
    "upload_ticket": TICKET, "upload_complete": {"file_ref": "x"}, "upload_media": IMAGE_READY, "create_node": ACCEPTED,
    "task_status": DONE, "read_node": node_with(url=[VIDEO_URL], taskInfo={"status": 2, "taskId": TASK}),
}


def places_in(value, path=()):
    """一份回话里每一处的路径，从整份开始，一层层往里。"""
    yield path
    for key in value if isinstance(value, dict) else range(len(value)) if isinstance(value, list) else ():
        yield from places_in(value[key], (*path, key))


def with_change(reply: dict, path: tuple, new) -> dict:
    if not path:
        return new if isinstance(new, dict) else {"text": str(new)}  # 整份都变了：连接那边保证回来的一定是字典
    reply = copy.deepcopy(reply)
    inside = reply
    for key in path[:-1]:
        inside = inside[key]
    inside[path[-1]] = new
    return reply


@pytest.mark.parametrize("tool", REPLIES)
def test_whatever_shape_a_reply_takes_it_ends_in_words_never_in_a_crash_or_a_second_payment(tmp_path, tool):
    """每个工具的回话，一处一处换成别的东西，从提交到取片走一遍。只许抛说好的那两种错，花积分的那一步最多一次。"""
    image = write_small_image(tmp_path)
    empty = {"list_projects": EMPTY_LIST} if tool == "create_project" else {}

    async def scene(folder, reply):
        fake = FakeLibTV(**{**REPLIES, **empty, tool: reply})
        provider, _ = build(folder, fake)
        request = dataclasses.replace(generation_request(Capability.IMAGE_TO_VIDEO, FRAME_PARAMS, image), task_id="0a1b2c3d4e5f6071")
        try:
            sent = await provider.submit(request)
            await provider.query(sent.provider_task_id)
        except (ProviderError, SubmitUncertainError) as error:
            assert str(error)
        assert len(fake.sent("create_node")) <= 1

    async def every_change():
        for number, path in enumerate(places_in(REPLIES[tool])):
            for kind, new in enumerate((None, "", 7, "x", ["x"], [None], {"a": 1})):
                folder = tmp_path / f"{number}-{kind}"
                folder.mkdir()
                try:
                    await scene(folder, with_change(REPLIES[tool], path, new))
                except Exception as error:
                    raise AssertionError(f"{tool} 的 {path} 换成 {new!r}，漏出了 {error!r}") from error

    asyncio.run(every_change())


# ---- 型号表 ----

def test_only_the_agreed_models_are_offered():
    assert [model.model for model in LIBTV_MODELS] == ["kling-v4-5", "wanx3.0", "happywan", "MiniMax-Hailuo-H3"]


@pytest.mark.parametrize("model", LIBTV_MODELS, ids=lambda model: model.name)
def test_every_choice_on_the_page_has_a_credit_price_and_no_yuan(tmp_path, model):
    provider, _ = build(tmp_path, FakeLibTV(), model)
    fields = {field.name: field for field in provider.param_fields(Capability.TEXT_TO_VIDEO)}

    assert fields["resolution"].options == tuple(provider.credits_per_second)
    assert fields["resolution"].default == min(provider.credits_per_second, key=provider.credits_per_second.get)
    assert fields["duration"].default in fields["duration"].options
    assert (fields["duration"].options[0], fields["duration"].options[-1]) == (model.seconds[0], model.seconds[-1])
    assert (provider.yuan_per_second, provider.yuan_per_image) == ({}, 0.0)
    assert "积分" in provider.label and "积分" in provider.cost_note and "元" not in provider.label + provider.cost_note
    assert not provider.supports_seed(Capability.TEXT_TO_VIDEO)


def test_a_default_kling_clip_costs_sixty_credits(tmp_path):
    provider, _ = build(tmp_path, FakeLibTV())
    defaults = {field.name: field.default for field in provider.param_fields(Capability.IMAGE_TO_VIDEO)}
    assert provider.credits_per_second[defaults["resolution"]] * defaults["duration"] == 60


def test_until_libtv_is_connected_the_models_say_what_to_do_and_call_nothing(tmp_path):
    fake = FakeLibTV(connected=False)
    provider, _ = build(tmp_path, fake)

    assert provider.not_ready == "先连接 LibTV"
    with pytest.raises(ProviderError) as caught:
        submit(provider)
    assert fake.calls == [] and "先连接 LibTV" in str(caught.value)

    fake.connected = True
    assert provider.not_ready == ""  # 连上那一刻就能用，不用重启


# ---- 和任务系统接在一起走一遍 ----

def test_the_task_system_keeps_the_original_file_untouched(tmp_path):
    fake = FakeLibTV(task_status=[PROCESSING, DONE], read_node=node_with(url=[VIDEO_URL], taskInfo={"status": 2}))
    provider, _ = build(tmp_path, fake)
    store = TaskStore(tmp_path / "tasks.sqlite3")
    service = TaskService(store, {provider.name: provider}, tmp_path / "files", 1800.0)

    task, _ = service.create_task(
        model=provider.name, capability=Capability.TEXT_TO_VIDEO, prompt="一只猫", seed=None,
        params={"duration": 3}, input_image=None, request_id="req-1",
    )
    asyncio.run(service.submit(task.id))
    assert store.get(task.id).status is TaskStatus.QUEUED
    asyncio.run(service.poll_once())
    assert store.get(task.id).status is TaskStatus.RUNNING
    asyncio.run(service.poll_once())

    done = store.get(task.id)
    assert done.status is TaskStatus.SUCCEEDED
    assert (tmp_path / "files" / f"{task.id}.mp4").read_bytes() == VIDEO_BYTES
    assert not done.seed_applied
    assert len(fake.sent("create_node")) == 1
    store.close()


def test_a_lost_reply_ends_as_submit_unknown_after_one_paid_call(tmp_path):
    fake = FakeLibTV(create_node=CallUncertain("读超时"), read_node=ToolFailed("NODE_NOT_FOUND", False))
    provider, _ = build(tmp_path, fake)
    store = TaskStore(tmp_path / "tasks.sqlite3")
    service = TaskService(store, {provider.name: provider}, tmp_path / "files", 1800.0)
    task, _ = service.create_task(
        model=provider.name, capability=Capability.TEXT_TO_VIDEO, prompt="一只猫", seed=None,
        params={}, input_image=None, request_id="req-1",
    )

    asyncio.run(service.submit(task.id))

    assert store.get(task.id).status is TaskStatus.SUBMIT_UNKNOWN
    assert len(fake.sent("create_node")) == 1
    store.close()
