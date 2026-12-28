"""OpenAI GPT Image 2 的测试。不联网：假服务器照官方文档的返回格式回话。"""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest

from app.config import Settings
from app.providers.base import ProviderError, SubmitUncertainError
from app.providers.catalog import build_model_listings
from app.providers.openai_images import (
    GPT_IMAGE_2_LOW,
    GPT_IMAGE_2_MEDIUM,
    OPENAI_IMAGE_SPECS,
    OpenAIImageProvider,
)
from app.tasks.models import Capability, ErrorKind
from tests.provider_helpers import (
    PNG_SIGNATURE,
    TEST_API_KEY,
    RecordingServer,
    generation_request,
    write_small_image,
)

PROMPT = "一只橘猫在窗台上晒太阳"
IMAGE_BYTES = PNG_SIGNATURE + b"generated-pixels"
SUCCESS = {
    "created": 1,
    "data": [{"b64_json": base64.b64encode(IMAGE_BYTES).decode("ascii")}],
    "usage": {"input_tokens": 20, "output_tokens": 272, "total_tokens": 292},
}


def server(status: int = 200, payload: dict | None = None) -> RecordingServer:
    return RecordingServer(lambda request: httpx.Response(status, json=SUCCESS if payload is None else payload))


def submit(spec, recording: RecordingServer, capability=Capability.TEXT_TO_IMAGE, image_path=None, size="1024x1024"):
    provider = OpenAIImageProvider(spec, TEST_API_KEY, recording.transport)
    return asyncio.run(provider.submit(generation_request(capability, {"size": size}, image_path)))


def test_each_quality_tier_is_its_own_model_with_its_own_price():
    prices = [spec.yuan_per_image for spec in OPENAI_IMAGE_SPECS]

    assert prices == sorted(prices) and prices[0] > 0
    assert len({spec.name for spec in OPENAI_IMAGE_SPECS}) == len(OPENAI_IMAGE_SPECS)
    assert all(f"{spec.yuan_per_image:.2f} 元" in spec.label for spec in OPENAI_IMAGE_SPECS)
    assert all("美元" in spec.cost_note for spec in OPENAI_IMAGE_SPECS)  # 折算的数要说明是折的


def test_text_to_image_sends_json_asks_for_one_image_and_decodes_the_answer():
    recording = server()

    outcome = submit(GPT_IMAGE_2_MEDIUM, recording, size="1536x1024")

    request = recording.requests[0]
    assert str(request.url) == "https://api.openai.com/v1/images/generations"
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert json.loads(request.content) == {
        "model": "gpt-image-2",
        "prompt": PROMPT,
        "size": "1536x1024",
        "quality": "medium",
        "n": 1,
        "output_format": "png",
    }
    assert outcome.result_bytes == IMAGE_BYTES
    assert outcome.result_extension == "png"
    assert outcome.provider_task_id is None


def test_records_keep_neither_the_key_nor_the_base64_picture():
    outcome = submit(GPT_IMAGE_2_LOW, server())

    stored = json.dumps([outcome.raw_request, outcome.raw_response], ensure_ascii=False)
    assert TEST_API_KEY not in stored
    assert SUCCESS["data"][0]["b64_json"] not in stored
    assert outcome.raw_response["usage"] == SUCCESS["usage"]  # 用量留着，对账用


def test_editing_uploads_the_picture_as_a_file_to_the_edits_endpoint(tmp_path):
    recording = server()
    image_path = write_small_image(tmp_path)

    outcome = submit(GPT_IMAGE_2_LOW, recording, Capability.IMAGE_TO_IMAGE, image_path)

    request = recording.requests[0]
    body = request.content
    assert str(request.url) == "https://api.openai.com/v1/images/edits"
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'name="image[]"; filename="input.png"' in body and image_path.read_bytes() in body
    assert b'name="quality"\r\n\r\nlow' in body and b'name="n"\r\n\r\n1' in body
    assert outcome.result_bytes == IMAGE_BYTES
    assert "input.png" in outcome.raw_request["image"] and "base64" not in outcome.raw_request["image"]


def test_the_seed_is_never_sent_and_the_page_is_told_so():
    recording = server()
    provider = OpenAIImageProvider(GPT_IMAGE_2_LOW, TEST_API_KEY, recording.transport)

    submit(GPT_IMAGE_2_LOW, recording)

    assert provider.supports_seed(Capability.TEXT_TO_IMAGE) is False
    assert "seed" not in json.loads(recording.requests[0].content)
    assert [field.name for field in provider.param_fields(Capability.IMAGE_TO_IMAGE)] == ["size"]


@pytest.mark.parametrize(
    "status, code, kind, retryable",
    [
        (401, "invalid_api_key", ErrorKind.PROGRAM, False),
        (400, "moderation_blocked", ErrorKind.PROMPT, False),
        (400, "invalid_value", ErrorKind.PROGRAM, False),
        (403, "", ErrorKind.PROVIDER, False),
        (429, "rate_limit_exceeded", ErrorKind.PROVIDER, True),
        (429, "insufficient_quota", ErrorKind.PROVIDER, False),
        (429, "credit_balance_exhausted", ErrorKind.PROVIDER, False),
        (500, "server_error", ErrorKind.PROVIDER, True),
    ],
)
def test_errors_are_sorted_into_the_platforms_kinds(status, code, kind, retryable):
    recording = server(status, {"error": {"message": "出错了", "type": "invalid_request_error", "code": code or None}})

    with pytest.raises(ProviderError) as caught:
        submit(GPT_IMAGE_2_LOW, recording)

    assert caught.value.kind is kind
    assert caught.value.retryable is retryable
    assert "出错了" in str(caught.value)


def test_success_without_a_picture_is_an_error_that_is_not_retried():
    for payload in ({"data": []}, {"data": [{"b64_json": "不是 base64"}]}, {}):
        with pytest.raises(ProviderError) as caught:
            submit(GPT_IMAGE_2_LOW, server(200, payload))

        assert caught.value.kind is ErrorKind.PROVIDER and caught.value.retryable is False


def test_a_request_that_gets_no_answer_is_uncertain_so_it_is_never_resent():
    def drop(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("太久没回话", request=request)

    with pytest.raises(SubmitUncertainError):
        submit(GPT_IMAGE_2_LOW, RecordingServer(drop))


def test_the_models_are_listed_and_only_usable_with_the_key(tmp_path):
    def listed(**keys) -> dict:
        settings = Settings(data_dir=tmp_path, poll_interval_seconds=0.1, task_deadline_seconds=60.0, **keys)
        return {item.provider.name: item for item in build_model_listings(settings)}

    without, with_key = listed(), listed(openai_api_key=TEST_API_KEY)

    for spec in OPENAI_IMAGE_SPECS:
        assert without[spec.name].missing_settings == ("OPENAI_API_KEY",)
        assert with_key[spec.name].available
