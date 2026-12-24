"""GPT 做判断和改写、两家并列、用户点名型号的测试。不联网：OpenAI 那边用假服务器照官方文档的格式回话。"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.intent import gpt, scoring
from app.intent.catalog import INTENT_IDS
from app.intent.choose import choose_model
from app.intent.claude import IntentError
from app.intent.gpt import GPTClient, classify_with_gpt, rewrite_with_gpt
from app.intent.market import named_in
from app.intent.offline import load_examples
from app.intent.skills import select_skills
from app.main import create_app
from tests.test_intent import answer, claude_reply, fake_claude, model, record, staged

API_KEY = "test-key-not-real"


def gpt_reply(payload: dict | str, status: str = "completed", part: str = "output_text", model_name: str = "gpt-6.1-terra") -> httpx.Response:
    """照 Responses 接口的格式回话：先是一段「想」的记录，再是带文字的 message。"""
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    content = {"type": "refusal", "refusal": text} if part == "refusal" else {"type": "output_text", "text": text, "annotations": []}
    return httpx.Response(200, json={
        "id": "resp_test", "object": "response", "status": status, "model": model_name,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "output": [
            {"type": "reasoning", "id": "rs_test", "summary": []},
            {"type": "message", "id": "msg_test", "role": "assistant", "status": "completed", "content": [content]},
        ],
        "usage": {
            "input_tokens": 900, "input_tokens_details": {"cached_tokens": 700},
            "output_tokens": 60, "output_tokens_details": {"reasoning_tokens": 20}, "total_tokens": 960,
        },
    })


def gpt_error(status: int, code: str = "", message: str = "出错了", param: str | None = None) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message, "type": "invalid_request_error", "code": code or None, "param": param}})


def fake_gpt(reply) -> tuple[GPTClient, list[httpx.Request]]:
    """一个连假服务器的 GPT 客户端，和它收到的请求。reply 是固定的回话，或者一个按请求回话的函数。"""
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return reply(request) if callable(reply) else reply

    return GPTClient(API_KEY, transport=httpx.MockTransport(handle), retries=0), seen


def gpt_staged(judged: dict, rewritten) -> callable:
    """假服务器：判断那一步回 judged，改写那一步回 rewritten。靠提示词分辨是哪一步。"""
    def reply(request: httpx.Request) -> httpx.Response:
        if "改写员" not in json.loads(request.content)["instructions"]:
            return gpt_reply(judged)
        return rewritten if isinstance(rewritten, httpx.Response) else gpt_reply(rewritten)
    return reply


def settings_for(tmp_path: Path, **keys: str) -> Settings:
    return Settings(data_dir=tmp_path, poll_interval_seconds=0.1, task_deadline_seconds=60.0, **keys)


# ---- GPT 这一家 ----

def test_gpt_gets_the_same_prompt_and_answer_format_as_claude_and_returns_the_same_shape():
    client, seen = fake_gpt(gpt_reply(answer("poster_image", brief="保温杯海报", reason="要写字", style="realistic", needs=["text"])))

    result = classify_with_gpt("做张保温杯海报，写上“冬日暖心价”", client=client, model="gpt-6.1-terra")

    request = seen[0]
    body = json.loads(request.content)
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["authorization"] == f"Bearer {API_KEY}"
    assert body["model"] == "gpt-6.1-terra" and body["store"] is False  # 不让对方把对话存下来
    assert all(intent in body["instructions"] for intent in INTENT_IDS) and load_examples()[0]["text"] in body["instructions"]
    assert body["input"] == [{"role": "user", "content": "<user_input>\n做张保温杯海报，写上“冬日暖心价”\n</user_input>"}]
    schema = body["text"]["format"]
    assert schema["type"] == "json_schema" and schema["strict"] is True
    assert set(schema["schema"]["required"]) == set(schema["schema"]["properties"])  # strict 要求每一项都必填
    assert result["intent"] == "poster_image" and result["brief"] == "保温杯海报" and result["needs"] == ["text"]
    assert result["model"] == "gpt-6.1-terra" and result["seconds"] >= 0
    # 用量换成和 Claude 一样的算法：读缓存的 700 从输入里减出来单独记
    assert result["usage"] == {"input_tokens": 200, "output_tokens": 60, "cache_read_input_tokens": 700, "cache_creation_input_tokens": 0}


def test_gpt_zero_shot_leaves_the_examples_out():
    client, seen = fake_gpt(gpt_reply(answer("image")))

    classify_with_gpt("画只猫", client=client, few_shot=False)

    assert load_examples()[0]["text"] not in json.loads(seen[0].content)["instructions"]


def test_a_gpt_refusal_counts_as_out_of_scope_and_broken_answers_are_errors():
    refused, _ = fake_gpt(gpt_reply("不能处理", part="refusal"))
    result = classify_with_gpt("……", client=refused)
    assert result["intent"] == "out_of_scope" and "GPT 因为安全规则" in result["reason"]

    cut_off, _ = fake_gpt(gpt_reply("", status="incomplete"))
    with pytest.raises(IntentError, match="截断"):
        classify_with_gpt("画只猫", client=cut_off)
    chatty, _ = fake_gpt(gpt_reply("我觉得是图片"))
    with pytest.raises(IntentError, match="GPT 回的不是约定的格式"):
        classify_with_gpt("画只猫", client=chatty)
    a_list, _ = fake_gpt(httpx.Response(200, json=[1, 2]))
    with pytest.raises(IntentError, match="OpenAI 回的不是约定的格式"):
        classify_with_gpt("画只猫", client=a_list)


@pytest.mark.parametrize(
    "reply, said",
    [
        (gpt_error(401, "invalid_api_key"), "OPENAI_API_KEY"),
        (gpt_error(403), "没有权限"),
        (gpt_error(404, "model_not_found"), "OPENAI_INTENT_MODEL"),
        (gpt_error(429, "rate_limit_exceeded"), "太快"),
        (gpt_error(429, "insufficient_quota"), "额度用完"),
        (gpt_error(500, message="server exploded"), "server exploded"),
    ],
)
def test_gpt_failures_become_messages_a_person_can_act_on(reply, said):
    client, _ = fake_gpt(reply)

    with pytest.raises(IntentError, match=said):
        classify_with_gpt("画只猫", client=client)


def test_gpt_network_trouble_is_reported_and_a_busy_server_is_tried_again(monkeypatch):
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("连不上", request=request)

    client, _ = fake_gpt(unreachable)
    with pytest.raises(IntentError, match="没连上 OpenAI"):
        classify_with_gpt("画只猫", client=client)

    monkeypatch.setattr(gpt.time, "sleep", lambda seconds: None)
    replies = iter([gpt_error(500), gpt_error(429, "rate_limit_exceeded"), gpt_reply(answer("image"))])
    seen: list[httpx.Request] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return next(replies)

    patient = GPTClient(API_KEY, transport=httpx.MockTransport(flaky))
    assert classify_with_gpt("画只猫", client=patient)["intent"] == "image" and len(seen) == 3

    # 钱不够不是等一等能好的事，不重发
    broke: list[httpx.Request] = []
    no_money = GPTClient(API_KEY, transport=httpx.MockTransport(lambda request: broke.append(request) or gpt_error(429, "insufficient_quota")))
    with pytest.raises(IntentError):
        classify_with_gpt("画只猫", client=no_money)
    assert len(broke) == 1


def test_a_model_that_cannot_think_first_is_asked_again_without_that_setting():
    def reply(request: httpx.Request) -> httpx.Response:
        if "reasoning" in json.loads(request.content):
            return gpt_error(400, "unsupported_parameter", param="reasoning.effort")
        return gpt_reply(answer("image"))

    client, seen = fake_gpt(reply)

    assert classify_with_gpt("画只猫", client=client)["intent"] == "image"
    assert [("reasoning" in json.loads(request.content)) for request in seen] == [True, False]


def test_gpt_rewrites_with_the_same_rules_and_cards_as_claude():
    client, seen = fake_gpt(gpt_reply({"prompt": " 一只橘猫趴在窗台上。 "}))
    cards = select_skills("image", "t2i", "fluffy", [], "gpt-image-2")

    result = rewrite_with_gpt(
        "一只橘猫", task="图片生成（文生图）", style_label="毛茸茸", style_stated=True,
        model_label="GPT Image 2 低档", skills=cards, client=client, model="gpt-6.1-terra",
    )

    body = json.loads(seen[0].content)
    assert result["prompt"] == "一只橘猫趴在窗台上。" and result["usage"]["output_tokens"] == 60
    assert "改写员" in body["instructions"] and body["text"]["format"]["name"] == "rewrite"
    handed_over = body["input"][0]["content"]
    assert '<skill name="GPT Image 的写法">' in handed_over and "<brief>\n一只橘猫\n</brief>" in handed_over
    empty, _ = fake_gpt(gpt_reply({"prompt": "  "}))
    with pytest.raises(IntentError, match="空的提示词"):
        rewrite_with_gpt("猫", task="", style_label="", style_stated=False, model_label="", skills=cards, client=empty, model="m")


def test_gpt_prices_are_looked_up_by_the_longest_matching_name():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 0}

    assert scoring.cost_usd("gpt-6-luna", usage) == pytest.approx(0.10 + 0.50)
    assert scoring.cost_usd("gpt-5.4-mini-2026-03-17", usage) == pytest.approx(0.75 + 4.50)  # 不能算成 gpt-5.4 的价
    assert scoring.cost_usd("gpt-5.4-2026-03-05", usage) == pytest.approx(2.50 + 15.0)


# ---- 两家并列 ----

def test_with_only_the_openai_key_gpt_judges_and_rewrites_and_gpt_image_can_be_chosen(tmp_path):
    judged = answer("poster_image", brief="保温杯促销海报，写“冬日暖心价”", reason="要写字", style="realistic", use="ecommerce", needs=["text", "product"])
    with TestClient(create_app(settings_for(tmp_path, openai_api_key=API_KEY))) as client:
        client.app.state.gpt_client, seen = fake_gpt(gpt_staged(judged, {"prompt": "一张促销海报，上方写着“冬日暖心价”。"}))
        meta = client.get("/api/intent/meta").json()
        result = client.post("/api/intent", data={"text": "做张保温杯促销海报，写“冬日暖心价”"}).json()
        insisted = client.post("/api/intent", data={"text": "画只猫", "method": "claude"})

    assert meta["claude_available"] is False and meta["brains"] == [{"id": "gpt", "name": "GPT", "model": "gpt-6.1-terra"}]
    assert len(seen) == 2 and result["method"] == "gpt" and result["method_label"] == "GPT（清单加例句）"
    assert result["rewritten"] is True and result["route"]["prompt"] == "一张促销海报，上方写着“冬日暖心价”。"
    # 这个场景测过：GPT Image 2 低档和中档都是 6/6，选便宜的低档
    model = result["route"]["model"]
    assert model["id"] == "openai-gpt-image-2-low" and model["basis"] == "scene" and model["market_id"] == "gpt-image-2"
    assert [skill["name"] for skill in result["skills"]] == ["GPT Image 的海报写法"]
    assert insisted.status_code == 400 and "ANTHROPIC_API_KEY" in insisted.json()["detail"]


def test_claude_judges_first_and_gpt_takes_over_when_claude_fails(tmp_path):
    broken = claude_reply("", stop_reason="end_turn")  # 回了空话：不是约定的格式
    keys = {"anthropic_api_key": API_KEY, "openai_api_key": API_KEY}
    with TestClient(create_app(settings_for(tmp_path, **keys))) as client:
        client.app.state.intent_client, asked_claude = fake_claude(broken)
        client.app.state.gpt_client, asked_gpt = fake_gpt(gpt_staged(answer("image", brief="一只猫", style="fluffy"), {"prompt": "一只毛茸茸的猫。"}))
        meta = client.get("/api/intent/meta").json()
        taken_over = client.post("/api/intent", data={"text": "画只猫"}).json()

    assert [brain["id"] for brain in meta["brains"]] == ["claude", "gpt"]
    # Claude 便宜的、贵的都没成。GPT 这边：接力里先判一次，再用贵的判一次、改写一次
    assert len(asked_claude) == 2 and len(asked_gpt) == 3
    assert taken_over["method"] == "gpt" and taken_over["rewritten"] is True
    assert "Claude 回的不是约定的格式" in taken_over["note"] and "改由 GPT 来判" in taken_over["note"]


def test_the_preferred_brain_goes_first_and_the_later_rewrite_goes_to_whoever_judged(tmp_path):
    keys = {"anthropic_api_key": API_KEY, "openai_api_key": API_KEY, "intent_brain": "gpt"}
    judged = answer("image", brief="一只柴犬", style="fluffy", style_stated=True)
    with TestClient(create_app(settings_for(tmp_path, **keys))) as client:
        client.app.state.intent_client, asked_claude = fake_claude(staged(judged, {"prompt": "Claude 写的。"}))
        client.app.state.gpt_client, asked_gpt = fake_gpt(gpt_staged(judged, {"prompt": "GPT 写的。"}))
        order = [brain["id"] for brain in client.get("/api/intent/meta").json()["brains"]]
        plan = client.post("/api/intent", data={"text": "画一只柴犬", "rewrite": "later"}).json()
        request = plan["rewrite_request"]
        later = client.post("/api/intent/rewrite", data={**request, "skills": json.dumps(request["skills"])}).json()
        by_claude = client.post("/api/intent", data={"text": "画一只柴犬", "method": "claude", "rewrite": "later"}).json()
        claude_later = client.post(
            "/api/intent/rewrite", data={**by_claude["rewrite_request"], "skills": json.dumps(by_claude["rewrite_request"]["skills"])}
        ).json()

    assert order == ["gpt", "claude"] and plan["method"] == "gpt" and request["by"] == "gpt"
    assert later["prompt"] == "GPT 写的。"
    # 页面上点名让 Claude 判：判断和随后的改写都是 Claude，哪怕默认先找 GPT
    assert by_claude["method"] == "claude" and by_claude["rewrite_request"]["by"] == "claude"
    assert claude_later["prompt"] == "Claude 写的。" and len(asked_claude) == 2 and len(asked_gpt) == 2


def test_without_any_key_the_rewrite_endpoint_names_both_settings(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        refused = client.post("/api/intent/rewrite", data={"brief": "猫", "skills": '["scene-description"]'})
        insisted = client.post("/api/intent", data={"text": "画只猫", "method": "gpt"})

    assert refused.status_code == 400 and "OPENAI_API_KEY" in refused.json()["detail"]
    assert insisted.status_code == 400 and "OPENAI_API_KEY" in insisted.json()["detail"]


# ---- 用户点名要哪个型号 ----

def test_names_of_models_are_found_in_what_the_user_said():
    assert named_in("用 ChatGPT 帮我画一张海报") == ["gpt-image-2"]
    assert named_in("拿万相出") == ["wan3", "wan27-image"]  # 一个叫法对着两个型号，都算上，后面按要办的事挑
    assert named_in("画一只猫") == []


def test_a_named_model_is_used_even_when_another_fits_the_tags_better():
    images = [model(name) for name in ("fake", "siliconflow-kolors", "bailian-qwen-image-2", "openai-gpt-image-2-low", "openai-gpt-image-2-medium")]

    unnamed = choose_model("poster_image", "t2i", images, [], needs=["text"])
    named = choose_model("poster_image", "t2i", images, [], needs=["text"], named=["kolors"])

    assert unnamed["id"] != "siliconflow-kolors"
    assert named["id"] == "siliconflow-kolors" and named["basis"] == "named"
    assert named["reason"].startswith("你点名要用可图 Kolors。") and "字要准偏弱" in named["reason"]  # 听他的，但把短处照实说

    # 成绩表里不过关的，点了名也照用，加一句提醒
    board = [record("SILICONFLOW-KOLORS", "text", 11, 1)]
    warned = choose_model("poster_image", "t2i", images, board, needs=["text"], named=["kolors"])
    assert warned["id"] == "siliconflow-kolors" and "提醒：成绩表里它的「文字」这一项 11 条只过了 1 条" in warned["reason"]
    assert "排除" not in warned["reason"]


def test_a_named_model_that_cannot_be_used_is_said_so_and_another_is_chosen():
    images = [model("siliconflow-kolors"), model("openai-gpt-image-2-low", available=False)]

    no_key = choose_model("image", "t2i", images, [], named=["gpt-image-2"])
    not_connected = choose_model("image", "t2i", images, [], named=["midjourney"])
    wrong_task = choose_model("image", "t2i", images, [], named=["wan3"])  # 万相 wan3.0 是出视频的

    assert no_key["id"] == "siliconflow-kolors" and "你点名的GPT Image 2 系列（2 / 2.5 / 2.6）密钥还没填" in no_key["reason"]
    assert "你点名的Midjourney" in not_connected["reason"] and "平台还没接" in not_connected["reason"]
    assert "点名" not in wrong_task["reason"]


def test_the_box_sends_a_named_model_to_the_choosing_step(tmp_path):
    keys = {"siliconflow_api_key": "k1", "openai_api_key": API_KEY}
    with TestClient(create_app(settings_for(tmp_path, **keys))) as client:
        client.app.state.gpt_client = None  # 这一条只看规则那条路
        plain = client.post("/api/intent", data={"text": "画一只在雪地里的柴犬", "method": "rules"}).json()
        named = client.post("/api/intent", data={"text": "用 GPT 画一只在雪地里的柴犬", "method": "rules"}).json()

    assert plain["named_models"] == [] and plain["route"]["model"]["basis"] != "named"
    assert named["named_models"] == ["gpt-image-2"]
    assert named["route"]["model"]["id"] == "openai-gpt-image-2-low" and named["route"]["model"]["basis"] == "named"
