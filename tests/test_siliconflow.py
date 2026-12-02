"""硅基流动两个型号的测试：Kolors（同步生图）和 MiniMax H3（异步生视频）。

假服务器的返回格式照官方文档写。真接口实际返回什么，要拿到密钥后再对一遍。
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.providers.base import ProviderError, RemoteState, SubmitUncertainError
from app.providers.siliconflow import MiniMaxH3VideoProvider
from app.providers.siliconflow_images import KOLORS, SiliconFlowImageProvider
from app.tasks.models import Capability, ErrorKind
from tests.provider_helpers import (
    RESULT_FILE_HOST,
    TEST_API_KEY,
    RecordingServer,
    generation_request,
    write_small_image,
)

IMAGE_URL = f"https://{RESULT_FILE_HOST}/outputs/abc.png"
VIDEO_URL = f"https://{RESULT_FILE_HOST}/outputs/clip.mp4"
KOLORS_PARAMS = {"image_size": "1024x1024"}
H3_PARAMS = {"resolution": "480p", "duration": 5, "ratio": "16:9"}


def kolors_server(download_status: int = 200) -> RecordingServer:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == RESULT_FILE_HOST:
            return httpx.Response(download_status, content=b"IMAGE-BYTES")
        return httpx.Response(
            200,
            json={"images": [{"url": IMAGE_URL}], "timings": {"inference": 1.2}, "seed": 42},
        )

    return RecordingServer(respond)


def failing_server(status: int) -> RecordingServer:
    return RecordingServer(lambda request: httpx.Response(status, json={"message": "出错了"}))


def test_kolors_sends_seed_and_every_parameter_explicitly():
    server = kolors_server()
    provider = SiliconFlowImageProvider(KOLORS, TEST_API_KEY, server.transport)

    outcome = asyncio.run(
        provider.submit(generation_request(Capability.TEXT_TO_IMAGE, KOLORS_PARAMS))
    )

    assert server.body_of(0) == {
        "model": "Kwai-Kolors/Kolors",
        "prompt": "一只橘猫在窗台上晒太阳",
        "image_size": "1024x1024",
        "seed": 42,
        "num_inference_steps": 20,
        "guidance_scale": 7.5,
    }
    assert server.api_requests()[0].headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert outcome.result_bytes == b"IMAGE-BYTES"
    assert outcome.result_extension == "png"
    assert outcome.raw_response["seed"] == 42


def test_kolors_never_leaks_the_key_into_records_or_the_download():
    server = kolors_server()
    provider = SiliconFlowImageProvider(KOLORS, TEST_API_KEY, server.transport)

    outcome = asyncio.run(
        provider.submit(generation_request(Capability.TEXT_TO_IMAGE, KOLORS_PARAMS))
    )

    download_request = next(r for r in server.requests if r.url.host == RESULT_FILE_HOST)
    assert "authorization" not in download_request.headers
    assert TEST_API_KEY not in json.dumps(outcome.raw_request)


def test_kolors_image_to_image_sends_base64_but_records_a_short_placeholder(tmp_path):
    server = kolors_server()
    provider = SiliconFlowImageProvider(KOLORS, TEST_API_KEY, server.transport)
    image_path = write_small_image(tmp_path)

    outcome = asyncio.run(
        provider.submit(generation_request(Capability.IMAGE_TO_IMAGE, KOLORS_PARAMS, image_path))
    )

    assert server.body_of(0)["image"].startswith("data:image/png;base64,")
    assert "base64," not in outcome.raw_request["image"]
    assert "input.png" in outcome.raw_request["image"]


@pytest.mark.parametrize(
    "status, kind, retryable",
    [
        (400, ErrorKind.PROGRAM, False),
        (401, ErrorKind.PROGRAM, False),
        (402, ErrorKind.PROVIDER, False),
        (429, ErrorKind.PROVIDER, True),
        (503, ErrorKind.PROVIDER, True),
    ],
)
def test_kolors_classifies_http_errors(status, kind, retryable):
    provider = SiliconFlowImageProvider(KOLORS, TEST_API_KEY, failing_server(status).transport)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(provider.submit(generation_request(Capability.TEXT_TO_IMAGE, KOLORS_PARAMS)))

    assert caught.value.kind is kind
    assert caught.value.retryable is retryable


def test_connection_never_established_is_safe_to_retry():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("连不上")

    provider = SiliconFlowImageProvider(KOLORS, TEST_API_KEY, httpx.MockTransport(refuse))

    with pytest.raises(ProviderError) as caught:
        asyncio.run(provider.submit(generation_request(Capability.TEXT_TO_IMAGE, KOLORS_PARAMS)))

    assert caught.value.kind is ErrorKind.NETWORK
    assert caught.value.retryable is True


def test_timeout_after_sending_is_uncertain_and_not_retryable():
    def hang(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("等不到回音")

    provider = MiniMaxH3VideoProvider(TEST_API_KEY, httpx.MockTransport(hang))

    with pytest.raises(SubmitUncertainError):
        asyncio.run(provider.submit(generation_request(Capability.TEXT_TO_VIDEO, H3_PARAMS)))


def test_kolors_does_not_regenerate_when_only_the_download_fails():
    server = kolors_server(download_status=500)
    provider = SiliconFlowImageProvider(KOLORS, TEST_API_KEY, server.transport)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(provider.submit(generation_request(Capability.TEXT_TO_IMAGE, KOLORS_PARAMS)))

    assert caught.value.retryable is False
    assert len(server.api_requests()) == 1


def test_h3_submit_returns_the_request_id_for_later_queries():
    server = RecordingServer(lambda request: httpx.Response(200, json={"requestId": "req-123"}))
    provider = MiniMaxH3VideoProvider(TEST_API_KEY, server.transport)

    outcome = asyncio.run(
        provider.submit(generation_request(Capability.TEXT_TO_VIDEO, H3_PARAMS))
    )

    assert server.body_of(0) == {
        "model": "MiniMaxAI/MiniMax-H3",
        "prompt": "一只橘猫在窗台上晒太阳",
        "duration": 5,
        "resolution": "480p",
        "ratio": "16:9",
        "seed": 42,
    }
    assert outcome.provider_task_id == "req-123"
    assert outcome.result_bytes is None


def test_h3_image_to_video_sends_the_image_as_first_frame(tmp_path):
    server = RecordingServer(lambda request: httpx.Response(200, json={"requestId": "req-123"}))
    provider = MiniMaxH3VideoProvider(TEST_API_KEY, server.transport)
    image_path = write_small_image(tmp_path)

    outcome = asyncio.run(
        provider.submit(generation_request(Capability.IMAGE_TO_VIDEO, H3_PARAMS, image_path))
    )

    sent_image = server.body_of(0)["images"][0]
    assert sent_image["role"] == "first_frame"
    assert sent_image["url"].startswith("data:image/png;base64,")
    assert "base64," not in outcome.raw_request["images"][0]["url"]


def test_h3_gateway_timeout_on_submit_is_treated_as_uncertain():
    provider = MiniMaxH3VideoProvider(TEST_API_KEY, failing_server(504).transport)

    with pytest.raises(SubmitUncertainError):
        asyncio.run(provider.submit(generation_request(Capability.TEXT_TO_VIDEO, H3_PARAMS)))


@pytest.mark.parametrize(
    "remote_status, expected_state",
    [("InQueue", RemoteState.QUEUED), ("InProgress", RemoteState.RUNNING)],
)
def test_h3_query_maps_waiting_states(remote_status, expected_state):
    server = RecordingServer(lambda request: httpx.Response(200, json={"status": remote_status}))
    provider = MiniMaxH3VideoProvider(TEST_API_KEY, server.transport)

    outcome = asyncio.run(provider.query("req-123"))

    assert server.body_of(0) == {"requestId": "req-123"}
    assert outcome.state is expected_state


def test_h3_query_downloads_the_video_as_soon_as_it_succeeds():
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == RESULT_FILE_HOST:
            return httpx.Response(200, content=b"VIDEO-BYTES")
        return httpx.Response(
            200,
            json={"status": "Succeed", "results": {"videos": [{"url": VIDEO_URL}], "seed": 42}},
        )

    provider = MiniMaxH3VideoProvider(TEST_API_KEY, RecordingServer(respond).transport)

    outcome = asyncio.run(provider.query("req-123"))

    assert outcome.state is RemoteState.SUCCEEDED
    assert outcome.result_bytes == b"VIDEO-BYTES"
    assert outcome.result_extension == "mp4"


def test_h3_query_reports_generation_failure_with_the_reason():
    server = RecordingServer(
        lambda request: httpx.Response(200, json={"status": "Failed", "reason": "画面不合规"})
    )
    provider = MiniMaxH3VideoProvider(TEST_API_KEY, server.transport)

    outcome = asyncio.run(provider.query("req-123"))

    assert outcome.state is RemoteState.FAILED
    assert outcome.error_kind is ErrorKind.MODEL_LIMIT
    assert "画面不合规" in outcome.error_message


def test_h3_query_error_is_raised_so_the_task_is_asked_again_later():
    provider = MiniMaxH3VideoProvider(TEST_API_KEY, failing_server(503).transport)

    with pytest.raises(ProviderError):
        asyncio.run(provider.query("req-123"))
