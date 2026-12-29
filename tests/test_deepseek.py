"""DeepSeek：接口和 GPT 一个样子，填了密钥就排第一，没回来换别家。全用假服务器，不花钱。"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.assistant.minds import DeepSeekMind, minds_for
from app.intent import scoring
from app.intent.brains import all_brains, auto_brains
from app.intent.claude import IntentError
from app.intent.deepseek import DEEPSEEK, deepseek_client
from app.intent.gpt import classify_with_gpt
from app.intent.relay import quick_brains
from app.main import create_app
from tests.fake_minds import Script, gpt_events
from tests.test_gpt_intent import settings_for

KEYS = {"deepseek_api_key": "k", "anthropic_api_key": "k", "openai_api_key": "k"}


def fake(handle):
    return deepseek_client("not-real", transport=httpx.MockTransport(handle), retries=0)


def test_with_its_key_deepseek_goes_first_everywhere_and_the_relay_steps_aside(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, **KEYS))) as client:
        state = client.app.state
        assert [mind.id for mind in minds_for(state)] == ["deepseek", "claude", "gpt"]
        assert [mind.id for mind in minds_for(state, "deepseek")] == ["deepseek"]
        assert [brain.id for brain in auto_brains(state)] == ["deepseek", "claude", "gpt"]
        assert quick_brains(state) == []
        state.intent_brain = "gpt"
        assert all_brains(state)[0].id == "gpt"
        assert "deepseek" in [method["id"] for method in client.get("/api/intent/meta").json()["methods"]]


def test_without_its_key_nothing_changes(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key="k", openai_api_key="k"))) as client:
        assert [mind.id for mind in minds_for(client.app.state)] == ["claude", "gpt"]
        assert len(quick_brains(client.app.state)) == 2
        assert "deepseek" not in [method["id"] for method in client.get("/api/intent/meta").json()["methods"]]


def test_the_assistant_step_goes_to_deepseeks_own_address_and_keeps_its_own_thinking():
    script, urls = Script({"say": "好", "use": [("read_skill", {"name": "a"})]}, {"say": "写好了"}), []

    def handle(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"".join(gpt_events(script._next(request))))

    mind = DeepSeekMind(fake(handle), "deepseek-flash")
    first = mind.step("规矩", [], [{"role": "user", "text": "写", "pictures": []}], lambda **_: None)
    turns = [
        {"role": "user", "text": "写", "pictures": []},
        {"role": "assistant", "text": "好", "calls": [], "raw": first.raw},
        {"role": "assistant", "text": "GPT 说的", "calls": [], "raw": ("gpt", [{"type": "reasoning", "encrypted_content": "别家的"}])},
    ]
    mind.step("规矩", [], turns, lambda **_: None)

    assert urls == ["https://api.deepseek.com/responses"] * 2 and first.raw[0] == "deepseek" and first.calls[0].name == "read_skill"
    sent = script.asked[1]["input"]
    assert any(item.get("type") == "function_call" for item in sent)  # 自己的原话原样交回去
    assert "别家的" not in json.dumps(sent, ensure_ascii=False)


@pytest.mark.parametrize(("status", "words"), [(402, "DeepSeek 账户的额度用完了"), (401, "DEEPSEEK_API_KEY"), (404, "DEEPSEEK_MODEL"), (429, "DeepSeek 那边说请求太快")])
def test_its_failures_are_told_under_its_own_name(status, words):
    client = fake(lambda request: httpx.Response(status, json={"error": {"message": "x", "code": "x"}}))
    with pytest.raises(IntentError, match=words) as caught:
        classify_with_gpt("画只猫", client=client, model="deepseek-flash")
    assert "OpenAI" not in str(caught.value)


def test_it_has_a_price_and_room_to_think():
    assert scoring.cost_usd("deepseek-flash", {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 0}) == pytest.approx(1.5)
    assert DEEPSEEK.max_output_tokens > 2048


def told(value, tokens=100) -> httpx.Response:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return httpx.Response(200, json={
        "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": tokens, "output_tokens": tokens, "input_tokens_details": {"cached_tokens": 10}},
    })


SHEET = {
    "type": "object", "required": ["title", "shots"], "properties": {
        "title": {"type": "string"}, "shots": {"type": "array", "items": {"$ref": "#/$defs/shot"}}},
    "$defs": {"shot": {"type": "object", "required": ["at", "size"], "properties": {"at": {"type": "number"}, "size": {"type": "string", "enum": ["近景", "远景"]}}}},
}
BODY = {"model": "deepseek-flash", "text": {"format": {"type": "json_schema", "schema": SHEET}}}
GOOD = {"title": "猫", "shots": [{"at": 1.5, "size": "近景"}]}


@pytest.mark.parametrize("bad", ['{"title": "猫", ', {"title": "猫"}, {"title": 3, "shots": []}, {"title": "猫", "shots": [{"at": 1}]},
                                 {"title": "猫", "shots": [{"at": 1, "size": "仰拍"}]}, {"title": "猫", "shots": [{"at": True, "size": "近景"}]}])
def test_an_answer_that_breaks_the_format_is_asked_for_again_and_both_are_paid_for(bad):
    replies = [told(bad), told(GOOD)]
    payload = fake(lambda request: replies.pop(0)).create(BODY).json()

    assert replies == [] and json.loads(payload["output"][0]["content"][0]["text"]) == GOOD
    assert (payload["usage"]["input_tokens"], payload["usage"]["output_tokens"], payload["usage"]["input_tokens_details"]["cached_tokens"]) == (200, 200, 20)


def test_when_it_never_keeps_the_format_the_next_one_takes_over_and_a_good_answer_is_not_asked_twice():
    seen = []
    with pytest.raises(IntentError, match="不是约定的格式"):
        fake(lambda request: seen.append(request) or told("乱写")).create(BODY)
    assert len(seen) == 3
    seen.clear()
    fake(lambda request: seen.append(request) or told(GOOD)).create(BODY)
    assert len(seen) == 1


def test_what_it_is_thinking_is_shown_while_it_thinks():
    script, shown = Script({"say": "好"}), []

    def handle(request: httpx.Request) -> httpx.Response:
        thinking = [f'data: {json.dumps({"type": "response.reasoning_text.delta", "delta": part}, ensure_ascii=False)}\n\n'.encode() for part in ("先定人物，", "再想反转。")]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"".join([*thinking, *gpt_events(script._next(request))]))

    DeepSeekMind(fake(handle), "deepseek-flash").step("规矩", [], [{"role": "user", "text": "写", "pictures": []}], lambda **parts: shown.append(parts))
    assert [parts["thought"] for parts in shown if "thought" in parts] == ["先定人物，", "先定人物，再想反转。"]
