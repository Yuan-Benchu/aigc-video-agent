"""语音认字：录音交给百炼，回来的字放进输入框。全用假服务器，不花钱。"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.assistant.speech import MAX_BYTES, Speech
from app.main import create_app
from tests.test_gpt_intent import settings_for


def ask(tmp_path, answer: httpx.Response, name: str = "a.mp3", content: bytes = b"sound"):
    asked = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return answer

    with TestClient(create_app(settings_for(tmp_path))) as client:
        client.app.state.speech = Speech("k", "ws-1", httpx.MockTransport(handle))
        return client.post("/api/speech", files={"audio": (name, content)}), asked


def test_a_recording_comes_back_as_chinese_words(tmp_path):
    response, asked = ask(tmp_path, httpx.Response(200, json={"choices": [{"message": {"content": " 写个一分钟的短剧。 "}}]}))
    assert response.json() == {"text": "写个一分钟的短剧。"}
    body = json.loads(asked[0].content)
    assert asked[0].url.host == "ws-1.cn-beijing.maas.aliyuncs.com" and body["asr_options"]["language"] == "zh"
    assert body["messages"][0]["content"][0]["input_audio"]["data"] == "data:audio/mpeg;base64,c291bmQ="


@pytest.mark.parametrize(("answer", "status", "words"), [
    (httpx.Response(200, json={"choices": [{"message": {"content": ""}}]}), 422, "没听清"),
    (httpx.Response(400, json={"error": {"code": "Arrearage"}}), 502, "余额用完"),
    (httpx.Response(401, json={}), 502, "BAILIAN_API_KEY"),
    (httpx.Response(200, text="<html>"), 502, "读不懂"),
])
def test_when_it_fails_the_reason_is_plain(tmp_path, answer, status, words):
    response, _ = ask(tmp_path, answer)
    assert response.status_code == status and words in response.json()["detail"]


@pytest.mark.parametrize(("name", "content", "status"), [("a.exe", b"x", 400), ("a.mp3", b"", 400), ("a.mp3", b"x" * (MAX_BYTES + 1), 413)])
def test_what_is_not_a_short_recording_never_leaves_this_machine(tmp_path, name, content, status):
    response, asked = ask(tmp_path, httpx.Response(200), name, content)
    assert response.status_code == status and not asked


def test_without_the_key_it_says_so(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        response = client.post("/api/speech", files={"audio": ("a.mp3", b"x")})
    assert response.status_code == 503 and "BAILIAN_API_KEY" in response.json()["detail"]
