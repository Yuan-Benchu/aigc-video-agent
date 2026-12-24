"""按张收费的生图型号的测试：硅基流动的 Z-Image、Qwen-Image，百炼的 wan2.7-image、qwen-image-2.0。

假服务器的返回格式照官方文档写。真接口实际返回什么，要用真密钥再对一遍。
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.providers.bailian_images import (
    BAILIAN_IMAGE_SPECS,
    QWEN_IMAGE_2,
    QWEN_IMAGE_2_PRO,
    WAN27_IMAGE,
    BailianImageProvider,
)
from app.providers.base import ProviderError, SubmitUncertainError
from app.providers.siliconflow_images import (
    QWEN_IMAGE,
    QWEN_IMAGE_EDIT,
    SILICONFLOW_IMAGE_SPECS,
    Z_IMAGE_TURBO,
    SiliconFlowImageProvider,
)
from app.tasks.models import Capability, ErrorKind
from tests.provider_helpers import (
    RESULT_FILE_HOST,
    TEST_API_KEY,
    RecordingServer,
    generation_request,
    write_small_image,
)

WORKSPACE_ID = "ws-test"
IMAGE_URL = f"https://{RESULT_FILE_HOST}/outputs/abc.png"
PROMPT = "一只橘猫在窗台上晒太阳"


def siliconflow_server() -> RecordingServer:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == RESULT_FILE_HOST:
            return httpx.Response(200, content=b"IMAGE-BYTES")
        return httpx.Response(200, json={"images": [{"url": IMAGE_URL}], "seed": 42})

    return RecordingServer(respond)


def bailian_success() -> dict:
    return {
        "request_id": "req-1",
        "output": {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": [{"image": IMAGE_URL}]},
                }
            ]
        },
        "usage": {"image_count": 1},
    }


def bailian_server(status: int = 200, payload: dict | None = None, download_status: int = 200):
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == RESULT_FILE_HOST:
            return httpx.Response(download_status, content=b"IMAGE-BYTES")
        return httpx.Response(status, json=payload if payload is not None else bailian_success())

    return RecordingServer(respond)


def bailian_provider(spec, server: RecordingServer) -> BailianImageProvider:
    return BailianImageProvider(spec, TEST_API_KEY, WORKSPACE_ID, server.transport)


def submit(provider, capability: Capability, params: dict, image_path=None):
    return asyncio.run(provider.submit(generation_request(capability, params, image_path)))


def test_every_paid_image_model_lists_its_price_per_image():
    paid = [spec for spec in SILICONFLOW_IMAGE_SPECS + BAILIAN_IMAGE_SPECS if spec.yuan_per_image]

    assert len(paid) == 8
    assert all(f"{spec.yuan_per_image:.2f} 元" in spec.label for spec in paid)


def test_qwen_image_sends_its_own_parameters_and_not_the_kolors_one():
    server = siliconflow_server()
    provider = SiliconFlowImageProvider(QWEN_IMAGE, TEST_API_KEY, server.transport)

    outcome = submit(provider, Capability.TEXT_TO_IMAGE, {"image_size": "1664x928"})

    assert server.body_of(0) == {
        "model": "Qwen/Qwen-Image",
        "prompt": PROMPT,
        "image_size": "1664x928",
        "seed": 42,
        "num_inference_steps": 50,
        "cfg": 4.0,
    }
    assert outcome.result_bytes == b"IMAGE-BYTES"


def test_z_image_turbo_sends_only_what_the_official_example_sends():
    server = siliconflow_server()
    provider = SiliconFlowImageProvider(Z_IMAGE_TURBO, TEST_API_KEY, server.transport)

    submit(provider, Capability.TEXT_TO_IMAGE, {"image_size": "1024x1024"})

    assert server.body_of(0) == {
        "model": "Tongyi-MAI/Z-Image-Turbo",
        "prompt": PROMPT,
        "image_size": "1024x1024",
        "seed": 42,
    }


def test_qwen_image_edit_takes_an_image_and_never_sends_a_size(tmp_path):
    server = siliconflow_server()
    provider = SiliconFlowImageProvider(QWEN_IMAGE_EDIT, TEST_API_KEY, server.transport)

    outcome = submit(provider, Capability.IMAGE_TO_IMAGE, {}, write_small_image(tmp_path))

    body = server.body_of(0)
    assert provider.param_fields(Capability.IMAGE_TO_IMAGE) == ()
    assert "image_size" not in body
    assert body["image"].startswith("data:image/png;base64,")
    assert "base64," not in outcome.raw_request["image"]


def test_text_only_models_are_not_offered_for_image_to_image():
    assert Capability.IMAGE_TO_IMAGE not in QWEN_IMAGE.capabilities
    assert Capability.TEXT_TO_IMAGE not in QWEN_IMAGE_EDIT.capabilities


def test_wan27_image_uses_the_message_format_and_fixes_the_costly_defaults():
    server = bailian_server()
    provider = bailian_provider(WAN27_IMAGE, server)

    outcome = submit(provider, Capability.TEXT_TO_IMAGE, {"size": "1K"})

    request = server.api_requests()[0]
    assert str(request.url) == (
        f"https://{WORKSPACE_ID}.cn-beijing.maas.aliyuncs.com"
        "/api/v1/services/aigc/multimodal-generation/generation"
    )
    assert "x-dashscope-async" not in request.headers  # 这个接口是同步的
    assert server.body_of(0) == {
        "model": "wan2.7-image",
        "input": {"messages": [{"role": "user", "content": [{"text": PROMPT}]}]},
        "parameters": {"seed": 42, "n": 1, "watermark": False, "size": "1K"},
    }
    assert outcome.result_bytes == b"IMAGE-BYTES"
    assert outcome.result_extension == "png"
    assert outcome.provider_task_id is None


def test_qwen_image_2_turns_prompt_rewriting_off():
    server = bailian_server()

    submit(bailian_provider(QWEN_IMAGE_2_PRO, server), Capability.TEXT_TO_IMAGE, {"size": "1024*1024"})

    assert server.body_of(0)["model"] == "qwen-image-2.0-pro"
    assert server.body_of(0)["parameters"] == {
        "seed": 42,
        "n": 1,
        "prompt_extend": False,
        "watermark": False,
        "size": "1024*1024",
    }


def test_bailian_editing_puts_the_image_before_the_text_and_keeps_base64_out_of_records(tmp_path):
    server = bailian_server()
    provider = bailian_provider(QWEN_IMAGE_2, server)

    outcome = submit(provider, Capability.IMAGE_TO_IMAGE, {}, write_small_image(tmp_path))

    content = server.body_of(0)["input"]["messages"][0]["content"]
    logged = outcome.raw_request["input"]["messages"][0]["content"]
    assert content[0]["image"].startswith("data:image/png;base64,")
    assert content[1] == {"text": PROMPT}
    assert "size" not in server.body_of(0)["parameters"]  # 千问改图：出图大小跟着输入图走
    assert "base64," not in logged[0]["image"]
    assert TEST_API_KEY not in json.dumps(outcome.raw_request)


def test_wan27_keeps_the_size_choice_when_editing():
    provider = bailian_provider(WAN27_IMAGE, bailian_server())

    assert [field.name for field in provider.param_fields(Capability.IMAGE_TO_IMAGE)] == ["size"]
    assert bailian_provider(QWEN_IMAGE_2, bailian_server()).param_fields(
        Capability.IMAGE_TO_IMAGE
    ) == ()


@pytest.mark.parametrize(
    "status, code, kind, retryable",
    [
        (401, "InvalidApiKey", ErrorKind.PROGRAM, False),
        (400, "DataInspectionFailed", ErrorKind.PROMPT, False),
        (400, "Arrearage", ErrorKind.PROVIDER, False),
        (429, "Throttling.RateQuota", ErrorKind.PROVIDER, True),
        (400, "InvalidParameter", ErrorKind.PROGRAM, False),
        (500, "InternalError", ErrorKind.PROVIDER, True),
    ],
)
def test_bailian_image_errors_are_classified_like_the_video_ones(status, code, kind, retryable):
    server = bailian_server(status, {"request_id": "r", "code": code, "message": "出错了"})

    with pytest.raises(ProviderError) as caught:
        submit(bailian_provider(WAN27_IMAGE, server), Capability.TEXT_TO_IMAGE, {"size": "1K"})

    assert caught.value.kind is kind
    assert caught.value.retryable is retryable
    assert code in str(caught.value)


def test_bailian_server_side_timeout_is_uncertain_so_it_is_never_resent():
    server = bailian_server(500, {"code": "RequestTimeOut", "message": "timeout"})

    with pytest.raises(SubmitUncertainError):
        submit(bailian_provider(WAN27_IMAGE, server), Capability.TEXT_TO_IMAGE, {"size": "1K"})


@pytest.mark.parametrize("spec", [WAN27_IMAGE, QWEN_IMAGE_2])
def test_a_prompt_the_other_side_would_cut_short_is_not_sent(spec):
    """百炼写明超长会「自动截断」。悄悄少掉半截的提示词，出来的图就和写的对不上了。"""
    server = bailian_server()
    provider = bailian_provider(spec, server)
    request = generation_request(Capability.TEXT_TO_IMAGE, {"size": spec.sizes[0]}, None)
    object.__setattr__(request, "prompt", "字" * (provider.prompt_limit + 1))
    with pytest.raises(ProviderError, match="没有提交"):
        asyncio.run(provider.submit(request))
    assert server.requests == []


def test_bailian_success_without_an_image_is_an_error_not_a_crash():
    server = bailian_server(200, {"output": {"choices": []}})

    with pytest.raises(ProviderError) as caught:
        submit(bailian_provider(WAN27_IMAGE, server), Capability.TEXT_TO_IMAGE, {"size": "1K"})

    assert caught.value.kind is ErrorKind.PROVIDER
    assert caught.value.retryable is False


def test_paid_image_is_not_generated_again_when_only_the_download_fails():
    server = bailian_server(download_status=500)

    with pytest.raises(ProviderError) as caught:
        submit(bailian_provider(WAN27_IMAGE, server), Capability.TEXT_TO_IMAGE, {"size": "1K"})

    assert caught.value.retryable is False
    assert len(server.api_requests()) == 1
