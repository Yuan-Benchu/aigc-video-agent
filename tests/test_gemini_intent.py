"""Gemini REST、显式选择和自动模式的边界。仅使用 MockTransport。"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.intent import claude, gemini, rewrite
from app.intent.claude import IntentError
from app.main import create_app
from tests.test_intent import answer


def reply(content):
    return httpx.Response(200, json={
        "candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"thought": True, "text": "ignored"}, {"text": json.dumps(content, ensure_ascii=False)},
        ]}}],
        "modelVersion": "gemini-test",
        "usageMetadata": {"promptTokenCount": 100, "cachedContentTokenCount": 30,
                          "candidatesTokenCount": 20, "thoughtsTokenCount": 5},
    })


def mock_client(*responses):
    seen = []

    def handle(request):
        assert request.method == "POST"
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.headers["x-goog-api-key"] == "mock"
        assert not request.url.query
        seen.append((request.url.path, json.loads(request.content)))
        return responses[len(seen) - 1]

    return gemini.GeminiClient("mock", transport=httpx.MockTransport(handle)), seen


def test_gemini_shares_schema_history_and_usage():
    client, seen = mock_client(reply(answer("image", brief="一只猫", style="anime")))
    result = gemini.classify_with_gemini(
        "画一只猫", client=client, history=[{"role": "user", "text": "日漫风"}], attachments=1, few_shot=False,
    )
    path, body = seen[0]
    assert path == f"/v1beta/models/{gemini.DEFAULT_MODEL}:generateContent"
    assert body["systemInstruction"]["parts"][0]["text"] == claude.system_prompt(False)
    message = body["contents"][0]["parts"][0]["text"]
    assert "日漫风" in message and "用户传了 1 张图" in message
    assert body["generationConfig"]["responseJsonSchema"] == claude.OUTPUT_SCHEMA
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert result["model"] == "gemini-test" and result["intent"] == "image"
    assert result["usage"] == {"input_tokens": 70, "output_tokens": 25,
                                "cache_read_input_tokens": 30, "cache_creation_input_tokens": 0}
    client.close()


@pytest.mark.parametrize("response, reason", [
    (httpx.Response(403, text="private-error"), "权限"),
    (httpx.Response(404), "GEMINI_INTENT_MODEL"),
    (httpx.Response(429), "额度"),
    (httpx.Response(500), "500"),
    (httpx.Response(200, json={"candidates": []}), "不完整"),
    (httpx.Response(200, json={"candidates": [{"finishReason": "MAX_TOKENS"}]}), "截断"),
])
def test_failure_is_reported_once_and_does_not_echo_server_body(response, reason):
    client, seen = mock_client(response)
    with pytest.raises(IntentError, match=reason) as exc:
        gemini.classify_with_gemini("画猫", client=client)
    assert len(seen) == 1 and "private-error" not in str(exc.value)
    client.close()


def test_safety_block_is_not_retried_as_a_different_request():
    client, seen = mock_client(httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
    result = gemini.classify_with_gemini("画猫", client=client)
    assert result["intent"] == "out_of_scope" and len(seen) == 1
    client.close()


def test_unconfigured_gemini_is_not_offered(tmp_path):
    with TestClient(create_app(Settings(tmp_path, 5, 60))) as api:
        meta = api.get("/api/intent/meta").json()
        assert not any(m["id"].startswith("gemini") for m in meta["methods"])
        error = api.post("/api/intent", data={"text": "画猫", "method": "gemini"})
        assert error.status_code == 400 and "GEMINI_API_KEY" in error.text


@pytest.mark.parametrize("preferred", [False, True])
def test_gemini_opt_in_and_later_rewrite(tmp_path, monkeypatch, preferred):
    gem, seen = mock_client(reply(answer("image", brief="橘猫", style="fluffy")), reply({"prompt": "橘猫在窗台。"}))
    monkeypatch.setattr("app.main.GeminiClient", lambda _: gem)
    settings = Settings(tmp_path, 5, 60, gemini_api_key="mock", gemini_intent_model="gemini-test",
                        intent_brain="gemini" if preferred else "")
    assert "mock" not in repr(settings)
    with TestClient(create_app(settings)) as api:
        meta = api.get("/api/intent/meta").json()
        assert [b["id"] for b in meta["brains"]] == ["gemini"]
        assert meta["auto_brains"] == (["gemini"] if preferred else [])
        if not preferred:
            automatic = api.post("/api/intent", data={"text": "画猫"}).json()
            assert automatic["method"] == "rules" and not seen
            implicit = api.post("/api/intent/rewrite", data={"brief": "猫", "skills": '["scene-description"]'})
            assert implicit.status_code == 400 and not seen
        plan = api.post("/api/intent", data={
            "text": "画一只橘猫", "method": "auto" if preferred else "gemini-zero", "rewrite": "later",
        }).json()
        request = plan["rewrite_request"]
        assert request["by"] == "gemini" and len(seen) == 1
        assert seen[0][0].endswith("/gemini-test:generateContent")
        rewritten = api.post("/api/intent/rewrite", data={**request, "skills": json.dumps(request["skills"])}).json()
        assert rewritten["prompt"] == "橘猫在窗台。" and len(seen) == 2
        assert seen[1][1]["generationConfig"]["responseJsonSchema"] == rewrite.OUTPUT_SCHEMA
