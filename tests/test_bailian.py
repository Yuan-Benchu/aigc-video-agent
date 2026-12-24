"""阿里百炼 wan3.0-video 的测试。

假服务器的返回格式照官方文档写。真接口实际返回什么，要拿到密钥后再对一遍。
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.providers.bailian import HappyWanVideoProvider, Wan3VideoProvider
from app.providers.base import ProviderError, RemoteState, SubmitUncertainError
from app.tasks.models import Capability, ErrorKind
from tests.provider_helpers import (
    RESULT_FILE_HOST,
    TEST_API_KEY,
    RecordingServer,
    generation_request,
    write_small_image,
)

WORKSPACE_ID = "ws-test"
VIDEO_URL = f"https://{RESULT_FILE_HOST}/xxx/video.mp4"
TEXT_TO_VIDEO_PARAMS = {"resolution": "480P", "duration": 2, "ratio": "16:9"}
IMAGE_TO_VIDEO_PARAMS = {"resolution": "480P", "duration": 2}


def provider_for(server: RecordingServer) -> Wan3VideoProvider:
    return Wan3VideoProvider(TEST_API_KEY, WORKSPACE_ID, server.transport)


def accepting_server() -> RecordingServer:
    return RecordingServer(
        lambda request: httpx.Response(
            200,
            json={
                "output": {"task_status": "PENDING", "task_id": "task-abc"},
                "request_id": "r-1",
            },
        )
    )


def error_server(http_status: int, code: str) -> RecordingServer:
    return RecordingServer(
        lambda request: httpx.Response(
            http_status, json={"code": code, "message": "对方的说明", "request_id": "r-1"}
        )
    )


def task_server(output: dict) -> RecordingServer:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == RESULT_FILE_HOST:
            return httpx.Response(200, content=b"VIDEO-BYTES")
        return httpx.Response(200, json={"request_id": "r-2", "output": output})

    return RecordingServer(respond)


def test_submit_overrides_the_three_costly_defaults():
    server = accepting_server()

    outcome = asyncio.run(
        provider_for(server).submit(
            generation_request(Capability.TEXT_TO_VIDEO, TEXT_TO_VIDEO_PARAMS)
        )
    )

    assert server.body_of(0) == {
        "model": "wan3.0-video",
        "input": {"prompt": "一只橘猫在窗台上晒太阳"},
        "parameters": {
            "resolution": "480P",
            "duration": 2,
            "ratio": "16:9",
            "seed": 42,
            "audio": False,
            "prompt_extend": False,
            "watermark": False,
        },
    }
    assert outcome.provider_task_id == "task-abc"


def test_happywan_goes_the_same_way_with_its_own_parameters():
    """它的接口没有 seed 和 prompt_extend，多写了可能整个被退回来；时长一定要写明，不写就由它自己定。"""
    server = accepting_server()
    provider = HappyWanVideoProvider(TEST_API_KEY, WORKSPACE_ID, server.transport)
    asyncio.run(provider.submit(generation_request(Capability.TEXT_TO_VIDEO, {**TEXT_TO_VIDEO_PARAMS, "duration": 5})))
    body = json.loads(server.requests[0].content)
    assert body["model"] == "happywan" and not provider.supports_seed(Capability.TEXT_TO_VIDEO)
    assert body["parameters"] == {
        "resolution": "480P", "duration": 5, "ratio": "16:9", "audio": False, "watermark": False, "reference_task_type": "auto",
    }


@pytest.mark.parametrize("make", [Wan3VideoProvider, HappyWanVideoProvider])
def test_a_prompt_the_other_side_would_cut_short_is_not_sent(make):
    server = accepting_server()
    provider = make(TEST_API_KEY, WORKSPACE_ID, server.transport)
    request = generation_request(Capability.TEXT_TO_VIDEO, TEXT_TO_VIDEO_PARAMS)
    object.__setattr__(request, "prompt", "字" * (provider.prompt_limit + 1))
    with pytest.raises(ProviderError) as caught:
        asyncio.run(provider.submit(request))
    assert caught.value.kind is ErrorKind.PROMPT and server.requests == []


def test_submit_goes_to_the_workspace_address_with_the_async_header():
    server = accepting_server()

    asyncio.run(
        provider_for(server).submit(
            generation_request(Capability.TEXT_TO_VIDEO, TEXT_TO_VIDEO_PARAMS)
        )
    )

    sent = server.api_requests()[0]
    assert sent.url.host == f"{WORKSPACE_ID}.cn-beijing.maas.aliyuncs.com"
    assert sent.url.path == "/api/v1/services/aigc/video-generation/video-synthesis"
    assert sent.headers["x-dashscope-async"] == "enable"
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"


def test_image_to_video_sends_first_frame_and_follows_the_image_ratio(tmp_path):
    server = accepting_server()
    image_path = write_small_image(tmp_path)

    outcome = asyncio.run(
        provider_for(server).submit(
            generation_request(Capability.IMAGE_TO_VIDEO, IMAGE_TO_VIDEO_PARAMS, image_path)
        )
    )

    body = server.body_of(0)
    assert body["parameters"]["ratio"] == "adaptive"
    assert body["input"]["media"][0]["type"] == "first_frame"
    assert body["input"]["media"][0]["url"].startswith("data:image/png;base64,")
    assert "base64," not in outcome.raw_request["input"]["media"][0]["url"]


def test_image_to_video_offers_no_ratio_choice():
    provider = provider_for(accepting_server())
    names = [field.name for field in provider.param_fields(Capability.IMAGE_TO_VIDEO)]
    assert names == ["resolution", "duration"]


@pytest.mark.parametrize(
    "http_status, code, kind, retryable",
    [
        (401, "InvalidApiKey", ErrorKind.PROGRAM, False),
        (400, "DataInspectionFailed", ErrorKind.PROMPT, False),
        (400, "InvalidParameter", ErrorKind.PROGRAM, False),
        (429, "Throttling.RateQuota", ErrorKind.PROVIDER, True),
        (429, "Throttling.AllocationQuota", ErrorKind.PROVIDER, False),
        (403, "AllocationQuota.FreeTierOnly", ErrorKind.PROVIDER, False),
        (403, "Arrearage", ErrorKind.PROVIDER, False),
        (403, "INSUFFICIENT_BALANCE_FOR_POSTPAY_ORDER", ErrorKind.PROVIDER, False),  # 真碰到过的
        (500, "InternalError", ErrorKind.PROVIDER, True),
    ],
)
def test_submit_classifies_error_codes(http_status, code, kind, retryable):
    provider = provider_for(error_server(http_status, code))

    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            provider.submit(generation_request(Capability.TEXT_TO_VIDEO, TEXT_TO_VIDEO_PARAMS))
        )

    assert caught.value.kind is kind
    assert caught.value.retryable is retryable


def test_server_side_timeout_on_submit_is_treated_as_uncertain():
    provider = provider_for(error_server(500, "RequestTimeOut"))

    with pytest.raises(SubmitUncertainError):
        asyncio.run(
            provider.submit(generation_request(Capability.TEXT_TO_VIDEO, TEXT_TO_VIDEO_PARAMS))
        )


@pytest.mark.parametrize(
    "task_status, expected_state",
    [("PENDING", RemoteState.QUEUED), ("RUNNING", RemoteState.RUNNING)],
)
def test_query_maps_waiting_states(task_status, expected_state):
    server = task_server({"task_id": "task-abc", "task_status": task_status})

    outcome = asyncio.run(provider_for(server).query("task-abc"))

    assert server.api_requests()[0].url.path == "/api/v1/tasks/task-abc"
    assert outcome.state is expected_state


def test_query_downloads_the_video_as_soon_as_it_succeeds():
    server = task_server(
        {"task_id": "task-abc", "task_status": "SUCCEEDED", "video_url": VIDEO_URL}
    )

    outcome = asyncio.run(provider_for(server).query("task-abc"))

    assert outcome.state is RemoteState.SUCCEEDED
    assert outcome.result_bytes == b"VIDEO-BYTES"
    assert outcome.result_extension == "mp4"


@pytest.mark.parametrize(
    "code, kind",
    [
        ("DataInspectionFailed", ErrorKind.PROMPT),
        ("InvalidParameter", ErrorKind.PROGRAM),
        ("InternalError.Algo", ErrorKind.PROVIDER),
        ("SomethingTheModelCouldNotDo", ErrorKind.MODEL_LIMIT),
    ],
)
def test_query_sorts_failed_tasks_into_error_kinds(code, kind):
    server = task_server(
        {"task_id": "task-abc", "task_status": "FAILED", "code": code, "message": "对方的说明"}
    )

    outcome = asyncio.run(provider_for(server).query("task-abc"))

    assert outcome.state is RemoteState.FAILED
    assert outcome.error_kind is kind
    assert code in outcome.error_message


def test_query_explains_an_expired_task_id():
    server = task_server({"task_id": "task-abc", "task_status": "UNKNOWN"})

    outcome = asyncio.run(provider_for(server).query("task-abc"))

    assert outcome.state is RemoteState.FAILED
    assert "24 小时" in outcome.error_message


def test_query_http_error_is_raised_so_the_task_is_asked_again_later():
    provider = provider_for(error_server(500, "InternalError"))

    with pytest.raises(ProviderError):
        asyncio.run(provider.query("task-abc"))
