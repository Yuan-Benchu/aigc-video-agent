"""意图识别的自动测试。不联网：Claude 那边用一个假装成 Anthropic 服务器的函数回话，
请求照样经过官方 SDK，所以发出去的内容（型号、提示词、回话格式）也一并查到。
"""

from __future__ import annotations

import json
from pathlib import Path

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.intent import scoring
from app.intent.catalog import FILM_IDS, INTENT_IDS, route_for
from app.intent.choose import choose_model, fit_params
from app.intent.claude import FALLBACK_BETA, IntentError, build_client, classify_with_claude, system_prompt
from app.intent.market import load_market, market_id_of, rank, why
from app.intent.offline import classify_by_nearest, classify_by_rules, join_turns, load_examples, read_slots
from app.intent.rewrite import rewrite_with_claude
from app.intent.skills import SKILLS, select_skills
from app.intent.tags import NEED_IDS, STYLE_IDS, clean_tags, labels_of, read_tags
from app.main import create_app
from app.providers.catalog import build_model_listings

API_KEY = "test-key-not-real"
CASES = json.loads((PROJECT_ROOT / "docs" / "intent" / "cases.json").read_text(encoding="utf-8"))


def answer(intent: str, **fields) -> dict:
    return {
        "intent": intent, "reason": "测试", "brief": "", "uses_reference_image": False,
        "hold": False, "question": "", "choices": [], "duration_seconds": 0, "shot_count": 0, "shots_said": False, "aspect_ratio": "",
        "style": "", "style_stated": False, "use": "", "needs": [], "models_wanted": [], "models_refused": [], **fields,
    }


def claude_reply(payload: dict | str, stop_reason: str = "end_turn", model: str = "claude-opus-5-5") -> httpx2.Response:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return httpx2.Response(200, json={
        "id": "msg_test", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 900, "output_tokens": 60},
    })


def fake_claude(reply) -> tuple[anthropic.Anthropic, list[httpx2.Request]]:
    """一个连假服务器的 Claude 客户端，和它收到的请求。reply 是固定的回话，或者一个按请求回话的函数。"""
    seen: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return reply(request) if callable(reply) else reply

    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    return build_client(API_KEY, http_client=http_client, max_retries=0), seen


def settings_for(tmp_path: Path, **keys: str) -> Settings:
    return Settings(data_dir=tmp_path, poll_interval_seconds=0.1, task_deadline_seconds=60.0, **keys)


# ---- 能办的事、考卷 ----

def test_every_intent_leads_somewhere():
    for intent in INTENT_IDS:
        assert route_for(intent, "一只猫")["say"]
    assert route_for("image", "一只猫", uses_reference_image=True)["capability"] == "i2i"
    assert route_for("video_clip", "一只猫")["capability"] == "t2v"
    for film in FILM_IDS:  # 三类成片都去分镜工坊，并说清是哪一类
        assert route_for(film, "卖杯子")["brief"] == "卖杯子" and route_for(film)["kind"] == film
    assert route_for("clarify", question="要图还是视频？")["say"] == "要图还是视频？"


def test_exam_paper_is_well_formed_and_not_leaked_into_the_examples():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids))
    for intent in INTENT_IDS:
        assert sum(case["expected"] == intent for case in CASES) == 7
    example_texts = {item["text"] for item in load_examples()}
    assert not example_texts & {case["text"] for case in CASES}  # 例句不能是考题，不然等于看着答案考
    assert {item["intent"] for item in load_examples()} == set(INTENT_IDS)


# ---- 不联网的两种做法 ----

def test_rules_follow_the_keywords_and_say_which_one():
    result = classify_by_rules("帮我做一张春节海报，写上新年快乐")
    assert result["intent"] == "poster_image" and "海报" in result["reason"]
    assert result["brief"] == "做一张春节海报，写上新年快乐"  # 客套话去掉了，内容没动
    assert classify_by_rules("把这张图变成水彩风")["uses_reference_image"] is True
    assert classify_by_rules("查一下明天的天气")["intent"] == "out_of_scope"
    assert classify_by_rules("帮我弄一个")["intent"] == "clarify"
    assert classify_by_rules("嗯嗯好的")["intent"] == "out_of_scope"


def test_nearest_finds_the_closest_example_and_gives_up_on_strangers():
    example = load_examples()[0]
    assert classify_by_nearest(example["text"])["intent"] == example["intent"]
    assert classify_by_nearest("qwertyuiop")["intent"] == "out_of_scope"


# ---- 评分 ----

def rows_from(predict) -> list[dict]:
    return [{"id": case["id"], "expected": case["expected"], "predicted": predict(case)} for case in CASES]


def test_scoring_gives_full_marks_to_the_answer_key_and_little_to_a_constant():
    perfect = scoring.score(rows_from(lambda case: case["expected"]))
    assert perfect["accuracy"] == 1.0 and perfect["confusions"] == [] and perfect["wrongly_refused"] == 0.0

    lazy = scoring.score(rows_from(lambda case: "out_of_scope"))  # 什么都说办不了
    assert lazy["correct"] == 7 and lazy["accuracy"] == 0.1
    assert lazy["wrongly_refused"] == 1.0  # 准确率还有一成多，但这一项把它揭穿了
    assert lazy["per_intent"]["out_of_scope"] == {"cases": 7, "recall": 1.0, "precision": 0.1}


def test_scoring_counts_reference_only_where_the_intent_was_right():
    rows = [
        {"id": "a", "expected": "image", "predicted": "image", "expected_reference": True, "predicted_reference": True},
        {"id": "b", "expected": "image", "predicted": "image", "expected_reference": True, "predicted_reference": False},
        {"id": "c", "expected": "image", "predicted": "video_clip", "expected_reference": True, "predicted_reference": False},
    ]
    assert scoring.score(rows)["reference"] == {"cases": 2, "accuracy": 0.5}


def test_cost_follows_the_price_list_and_refuses_to_guess():
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000, "cache_read_input_tokens": 1_000_000}
    assert scoring.cost_usd("claude-opus-5-5", usage) == pytest.approx(4.0 + 2.0 + 0.20)
    assert scoring.cost_usd("some-unknown-model", usage) is None


# ---- Claude ----

def test_claude_request_carries_the_catalog_the_examples_and_the_answer_format():
    client, seen = fake_claude(claude_reply(answer("ad_video", brief="保温杯的带货视频", reason="提到带货")))

    result = classify_with_claude("帮我给保温杯做条带货视频", client=client)

    assert result["intent"] == "ad_video" and result["brief"] == "保温杯的带货视频"
    assert result["usage"]["input_tokens"] == 900 and result["model"] == "claude-opus-5-5"
    body = json.loads(seen[0].content)
    assert body["model"] == "claude-opus-5-5"
    system = body["system"][0]["text"]
    assert all(intent in system for intent in INTENT_IDS)  # 能办的事都写进了提示词
    assert load_examples()[0]["text"] in system  # 例句也在
    assert "<user_input>\n帮我给保温杯做条带货视频\n</user_input>" == body["messages"][0]["content"]
    assert body["output_config"]["format"]["schema"]["properties"]["intent"]["enum"] == list(INTENT_IDS)
    assert body["output_config"]["effort"] == "low"
    # 这个型号可能因为安全规则不回话，所以带上「换个型号再试」的参数
    assert body["fallbacks"] == "default" and FALLBACK_BETA in seen[0].headers["anthropic-beta"]
    # 用的是传进去的那把密钥，连的是官方地址：没被这台机器上别的 ANTHROPIC_ 变量带偏
    assert seen[0].headers["authorization"] == f"Bearer {API_KEY}" and seen[0].url.host == "api.anthropic.com"


def test_zero_shot_leaves_the_examples_out_and_haiku_gets_no_fallback():
    client, seen = fake_claude(claude_reply(answer("image"), model="claude-haiku-5-5"))

    classify_with_claude("画只猫", client=client, model="claude-haiku-5-5", few_shot=False)

    body = json.loads(seen[0].content)
    assert load_examples()[0]["text"] not in body["system"][0]["text"]
    assert "fallbacks" not in body and "anthropic-beta" not in seen[0].headers
    assert system_prompt(few_shot=False) in system_prompt(few_shot=True)  # 两版只差例句那一段


def test_a_refusal_counts_as_out_of_scope_and_a_cut_off_answer_is_an_error():
    refusing, _ = fake_claude(claude_reply("", stop_reason="refusal"))
    assert classify_with_claude("……", client=refusing)["intent"] == "out_of_scope"

    cut_off, _ = fake_claude(claude_reply('{"intent": "ima', stop_reason="max_tokens"))
    with pytest.raises(IntentError, match="截断"):
        classify_with_claude("画只猫", client=cut_off)


def test_claude_failures_become_messages_a_person_can_act_on():
    unauthorized = httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
    client, _ = fake_claude(unauthorized)
    with pytest.raises(IntentError, match="ANTHROPIC_API_KEY") as caught:
        classify_with_claude("画只猫", client=client)
    assert API_KEY not in str(caught.value)  # 出错说明里不能带出密钥

    web_page = httpx2.Response(200, text="<html>请先登录</html>", headers={"content-type": "text/html"})  # 网络中间有东西拦着
    for odd in (claude_reply("我觉得是图片"), web_page):
        client, _ = fake_claude(odd)
        with pytest.raises(IntentError, match="不是约定的格式"):
            classify_with_claude("画只猫", client=client)


# ---- 对话框的接口 ----

def test_without_a_key_the_box_falls_back_to_rules_and_says_so(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        meta = client.get("/api/intent/meta").json()
        response = client.post("/api/intent", data={"text": "  画一只在雪地里的柴犬  "})
        insisted = client.post("/api/intent", data={"text": "画只猫", "method": "claude"})

    assert meta["claude_available"] is False and len(meta["intents"]) == len(INTENT_IDS)
    result = response.json()
    assert result["intent"] == "image" and result["label"] == "图片生成" and result["method"] == "rules"
    assert "密钥" in result["note"]
    assert result["route"]["tab"] == "tasks" and result["route"]["capability"] == "t2i"
    assert result["route"]["prompt"] == "画一只在雪地里的柴犬"
    assert insisted.status_code == 400 and "ANTHROPIC_API_KEY" in insisted.json()["detail"]


def test_with_a_key_the_box_judges_first_then_rewrites_with_the_chosen_skills(tmp_path):
    judged = answer(
        "video_clip", brief="旗子飘起来", uses_reference_image=True, reason="说了这张图",
        style="realistic", use="other", needs=["identity"],
    )
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, seen = fake_claude(staged(judged, {"prompt": "旗子在风里缓缓展开。"}))
        result = client.post("/api/intent", data={"text": "让这张图里的旗子飘起来"}).json()

    assert len(seen) == 2  # 一次判断，一次改写
    handed_over = json.loads(seen[1].content)["messages"][0]["content"]
    assert '<skill name="让图动起来">' in handed_over and "<brief>\n旗子飘起来\n</brief>" in handed_over
    assert result["rewritten"] is True and result["brief"] == "旗子飘起来"
    assert result["route"]["prompt"] == "旗子在风里缓缓展开。"
    assert [skill["name"] for skill in result["skills"]] == ["让图动起来"]
    assert result["tag_labels"] == {"style": "写实", "use": "其他", "needs": ["和参考图一致"]}
    assert [step["step"] for step in result["steps"]] == ["判断", "改写"]
    assert result["method"] == "claude" and result["note"] == "" and result["seconds"] >= 0
    assert result["route"]["capability"] == "i2v" and result["route"]["needs_upload"] is True
    assert "传上来" in result["route"]["say"]


def test_when_claude_fails_the_box_still_answers_and_tells_why(tmp_path):
    broken = httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, _ = fake_claude(broken)
        fallen_back = client.post("/api/intent", data={"text": "看看成绩表"}).json()
        insisted = client.post("/api/intent", data={"text": "看看成绩表", "method": "claude"})

    assert fallen_back["method"] == "rules" and fallen_back["intent"] == "evaluate"
    assert "密钥" in fallen_back["note"] and "按关键词猜的" in fallen_back["note"]
    assert fallen_back["needs_confirmation"] is True  # 不是大模型判的，不会自己开始生成
    assert insisted.status_code == 502


def test_the_box_refuses_empty_overlong_and_unknown_requests(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        assert client.post("/api/intent", data={"text": "   "}).status_code == 400
        assert client.post("/api/intent", data={"text": "猫" * 501}).status_code == 400
        assert client.post("/api/intent", data={"text": "画只猫", "method": "magic"}).status_code == 400


# ---- 考试脚本 ----

def test_the_exam_never_asks_a_paid_question_twice_and_keeps_errors_out_of_the_score(tmp_path, monkeypatch):
    from scripts import evaluate_intent

    asked: list[str] = []

    def fake_recognize(text, method, client, model, history=None, attachments=0, corrected=""):
        asked.append(text)
        if text == CASES[0]["text"] and asked.count(text) == 1:
            raise IntentError("没连上")  # 第一题头一回出错
        expected = next(case["expected"] for case in CASES if case["text"] == text)
        return {**answer(expected), "method": method, "model": model, "seconds": 1.0,
                "usage": {"input_tokens": 1000, "output_tokens": 50}}

    monkeypatch.setattr(evaluate_intent, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(evaluate_intent, "recognize", fake_recognize)
    monkeypatch.setattr(evaluate_intent, "load_settings", lambda: settings_for(tmp_path, anthropic_api_key=API_KEY))

    first = evaluate_intent.examine("claude", "claude-opus-5-5", limit=0, fresh=False)
    second = evaluate_intent.examine("claude", "claude-opus-5-5", limit=0, fresh=False)

    total = len(CASES)
    assert first["errors"] == 1 and first["cases"] == total - 1 and first["accuracy"] == 1.0  # 出错的那题不算答错
    assert second["asked_now"] == 1 and second["errors"] == 0 and second["cases"] == total  # 只补问出错的那一题
    assert len(asked) == total + 1
    assert second["spend"]["calls"] == total and second["spend"]["usd_per_call"] == pytest.approx(0.005)
    assert json.loads((tmp_path / "claude@claude-opus-5-5.json").read_text(encoding="utf-8"))["correct"] == total


# ---- 多轮、传图、改写提示词 ----

def test_a_follow_up_is_read_together_with_what_was_said_before():
    history = [{"role": "user", "text": "帮我做个宣传"}, {"role": "assistant", "text": "想要一张图，还是一段视频？"}]
    assert classify_by_rules("帮我做个宣传")["intent"] == "clarify"
    answered = classify_by_rules(join_turns(history, "要一段视频，卖保温杯"))
    assert answered["intent"] == "video_clip" and "保温杯" in answered["prompt"]


def test_duration_and_ratio_are_read_out_of_the_sentence():
    assert read_slots("做一条 15 秒竖屏的") == {"duration_seconds": 15, "aspect_ratio": "9:16"}
    assert read_slots("一分钟左右，16比9") == {"duration_seconds": 60, "aspect_ratio": "16:9"}
    assert read_slots("30s 的 TVC")["duration_seconds"] == 30
    assert read_slots("画只猫") == {"duration_seconds": 0, "aspect_ratio": ""}


def test_claude_sees_the_earlier_turns_and_the_attachment_and_returns_tags_but_no_rewrite():
    reply = claude_reply(answer(
        "video_clip", brief="卖保温杯的视频", duration_seconds=10, aspect_ratio="9:16", uses_reference_image=True,
        style="realistic", style_stated=False, use="ecommerce", needs=["product", "identity"],
    ))
    client, seen = fake_claude(reply)
    history = [{"role": "user", "text": "帮我做个宣传"}, {"role": "assistant", "text": "图还是视频？"}]
    result = classify_with_claude("视频，10 秒竖屏，卖保温杯", client=client, history=history, attachments=1)

    content = json.loads(seen[0].content)["messages"][0]["content"]
    assert "<earlier_turns>" in content and "<user>帮我做个宣传</user>" in content
    assert "用户传了 1 张图" in content and content.endswith("</user_input>")
    assert result["prompt"] == result["brief"] == "卖保温杯的视频"  # 这一步不改写
    assert (result["style"], result["style_stated"], result["use"]) == ("realistic", False, "ecommerce")
    assert result["needs"] == ["identity", "product"]  # 顺序按标签表里的来
    assert result["duration_seconds"] == 10 and result["aspect_ratio"] == "9:16"
    schema = json.loads(seen[0].content)["output_config"]["format"]["schema"]
    assert "prompt" not in schema["properties"] and "16:9" in schema["properties"]["aspect_ratio"]["enum"]
    assert {"style", "style_stated", "use", "needs"} <= set(schema["required"])
    assert schema["properties"]["style"]["enum"] == ["", *STYLE_IDS]
    assert schema["properties"]["needs"]["items"]["enum"] == list(NEED_IDS)


def model(model_id: str, capability: str = "t2i", available: bool = True, params: list | None = None) -> dict:
    return {
        "id": model_id, "label": model_id.upper(), "available": available,
        "capabilities": [{"value": capability, "params": params or []}],
    }


def record(label: str, dimension: str, checked: int, passed: int) -> dict:
    return {"group": label, "dimensions": {dimension: {"checked": checked, "passed": passed}}}


def test_the_model_is_chosen_from_the_scoreboard_when_there_is_enough_of_it():
    models = [model("fake"), model("siliconflow-kolors"), model("bailian-qwen-image-2"), model("no-key", available=False)]
    board = [record("SILICONFLOW-KOLORS", "text", 11, 1), record("BAILIAN-QWEN-IMAGE-2", "text", 4, 3), record("NO-KEY", "text", 9, 9)]

    chosen = choose_model("poster_image", "t2i", models, board)
    assert chosen["id"] == "bailian-qwen-image-2" and chosen["basis"] == "scoreboard"
    assert "4 条过了 3 条" in chosen["reason"]


def test_without_enough_scores_the_default_order_is_used_and_says_it_is_provisional():
    models = [model("fake"), model("siliconflow-kolors"), model("bailian-qwen-image-2")]
    board = [record("SILICONFLOW-KOLORS", "text", 11, 1), record("BAILIAN-QWEN-IMAGE-2", "text", 2, 2)]

    chosen = choose_model("poster_image", "t2i", models, board)
    assert chosen["id"] == "bailian-qwen-image-2" and chosen["basis"] == "default"
    assert "11 条只过了 1 条，排除" in chosen["reason"] and "暂定" in chosen["reason"]

    only_fake = choose_model("image", "t2i", [model("fake"), model("no-key", available=False)], [])
    assert only_fake["id"] == "fake" and only_fake["basis"] == "only"
    assert choose_model("video_clip", "t2v", [model("fake")], []) is None  # 这个假型号没登记 t2v


def test_duration_and_ratio_are_fitted_to_what_the_model_offers():
    video = model("v", "t2v", params=[
        {"name": "duration", "options": [2, 3, 5, 10]}, {"name": "ratio", "options": ["16:9", "9:16", "1:1"]},
        {"name": "resolution", "options": ["480P", "720P"]},
    ])
    assert fit_params(video, "t2v", 4, "9:16") == {"duration": 5, "ratio": "9:16"}
    assert fit_params(video, "t2v", 30, "") == {"duration": 10}  # 要的比最长的一档还长，取最长
    assert fit_params(video, "t2v") == {}  # 用户没说的不动

    image = model("i", params=[{"name": "image_size", "options": ["1024x1024", "1280x720", "720x1280"]}])
    assert fit_params(image, "t2i", 0, "9:16") == {"image_size": "720x1280"}
    stars = model("s", params=[{"name": "size", "options": ["1024*1024", "2688*1536", "1536*2688"]}])
    assert fit_params(stars, "t2i", 0, "16:9") == {"size": "2688*1536"}
    named = model("n", params=[{"name": "size", "options": ["1K", "2K"]}])
    assert fit_params(named, "t2i", 0, "16:9") == {}  # 这种档位不是宽高，不乱选


def test_the_box_carries_the_conversation_the_attachment_and_the_chosen_model(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        first = client.post("/api/intent", data={"text": "帮我做个宣传"}).json()
        history = json.dumps([{"role": "user", "text": "帮我做个宣传"}, {"role": "assistant", "text": first["route"]["say"]}])
        second = client.post("/api/intent", data={"text": "要一张图，竖屏的", "history": history}).json()
        with_image = client.post("/api/intent", data={"text": "把背景换成雪山的图", "attachments": "1"}).json()
        mentioned = client.post("/api/intent", data={"text": "把这张照片的背景换成雪山"}).json()
        broken = client.post("/api/intent", data={"text": "画只猫", "history": "不是 JSON"})

    assert first["intent"] == "clarify" and "route" in first
    assert second["intent"] == "image" and second["aspect_ratio"] == "9:16"
    assert second["route"]["capability"] == "t2i" and second["route"]["model"]["id"] == "fake"  # 测试里没填真密钥
    assert with_image["route"]["capability"] == "i2i" and with_image["route"]["needs_upload"] is False
    assert mentioned["route"]["capability"] == "i2i" and mentioned["route"]["needs_upload"] is True
    assert broken.status_code == 400


# ---- 分类标签、型号优缺点表、skill 卡片、分两步改写 ----

def test_rules_stick_tags_from_the_words_in_the_sentence():
    dance = classify_by_rules("来个 5 秒的小视频，日漫风的少女在樱花下跳舞")
    assert dance["style"] == "japanese_anime" and dance["style_stated"] is True and dance["needs"] == ["big_motion"]

    poster = classify_by_rules("帮我做一张保温杯的海报，写上全场五折")
    assert poster["style"] == "realistic" and poster["style_stated"] is False  # 没说画风：给一个起手类别，并标明是推荐的
    assert poster["use"] == "ecommerce" and poster["needs"] == ["text", "product"]  # 海报一定要字准

    assert classify_by_rules("给这款保温杯做一条 15 秒的带货视频")["needs"] == ["multi_shot", "long", "product"]
    refused = classify_by_rules("帮我写一段 Python 爬虫")
    assert (refused["style"], refused["use"], refused["needs"]) == ("", "", [])  # 不生成的事不贴标签


def test_tags_from_the_model_are_tidied_before_use():
    assert clean_tags("fluffy", True, "social", ["product", "text", "text", "胡说"]) == {
        "style": "fluffy", "style_stated": True, "use": "social", "needs": ["text", "product"],
    }
    assert clean_tags("水墨", True, "别的", None) == {"style": "", "style_stated": False, "use": "", "needs": []}
    assert read_tags("画一只毛茸茸的小狗")["style"] == "fluffy"
    assert labels_of({"style": "anime_3d", "use": "character", "needs": ["camera"]}) == {
        "style": "3D 动漫", "use": "角色人物", "needs": ["明确运镜"],
    }


def test_the_market_table_only_uses_known_tags_levels_and_connected_ids(tmp_path):
    connected = {listing.provider.name for listing in build_model_listings(settings_for(tmp_path))}
    entries = load_market()
    assert len({entry["id"] for entry in entries}) == len(entries)
    for entry in entries:
        assert set(entry["capabilities"]) <= {"t2i", "i2i", "t2v", "i2v"} and entry["capabilities"]
        assert set(entry["styles"]) <= set(STYLE_IDS) and set(entry["needs"]) <= set(NEED_IDS)
        assert set(entry["styles"].values()) | set(entry["needs"].values()) <= {"强", "中", "弱"}
        assert set(entry["provider_ids"]) <= connected  # 写着「平台里能用」的，平台里得真有
        assert entry["sources"]  # 每个型号都得说资料是哪来的
        assert set(entry.get("arena", {})) <= set(entry["capabilities"])
        assert set(entry.get("measured", {})) <= set(entry["styles"]) | set(entry["needs"])  # 实测的格子得真评了档
    assert {capability for entry in entries for capability in entry["capabilities"]} == {"t2i", "i2i", "t2v", "i2v"}
    assert connected - {"fake"} <= {provider for entry in entries for provider in entry["provider_ids"]}  # 接进来的型号都得在表里
    assert market_id_of("bailian-wan3-video") == "wan3" and market_id_of("fake") == ""


def test_ranking_follows_the_tags_and_says_what_it_does_not_know():
    by_sound = rank("t2v", needs=["audio"])
    assert by_sound[0]["id"] == "minimax-h3" and by_sound[0]["good"] == ["要声音"]
    row = next(item for item in rank("t2v", "fluffy") if item["id"] == "wan3")
    assert row["unknown"] == ["毛茸茸"] and "没查到可靠的对比" in why(row)  # 没依据就说没依据，不装懂
    assert all(item["id"] != "vidu-q4" for item in rank("t2v"))  # 只能图生的型号不出现在文生的排名里


def test_image_models_are_ranked_by_text_and_identity_and_say_what_was_measured():
    posters = [model(name) for name in ("fake", "siliconflow-kolors", "bailian-qwen-image-2", "bailian-wan27-image")]
    poster = choose_model("poster_image", "t2i", posters, [], style="realistic", needs=["text"])
    assert poster["id"] == "bailian-qwen-image-2" and poster["basis"] == "market" and poster["market_id"] == "qwen-image-2"
    assert "字要准是它的强项" in poster["reason"] and "写实没查到可靠的对比" in poster["reason"]
    assert poster["market_best"]["name"].startswith("GPT Image 2") and poster["market_best"]["status"] == "平台还没接"

    # 改图要留住原图里的人：Kolors 实测留不住，排到后面；理由里写明这一项是自己试出来的
    edits = [model(name, "i2i") for name in ("siliconflow-kolors", "bailian-qwen-image-2")]
    edit = choose_model("image", "i2i", edits, [], needs=["identity"])
    assert edit["id"] == "bailian-qwen-image-2" and "和参考图一致是本平台自己试出来的" in edit["reason"]
    kolors = next(row for row in rank("i2i", needs=["identity"]) if row["id"] == "kolors")
    assert kolors["bad"] == ["和参考图一致"] and kolors["measured"] == ["和参考图一致"]

    # 动漫：平台里能用的几个都没依据，照实说，并指出资料上更对口的是谁
    anime = choose_model("image", "t2i", posters, [], style="anime")
    assert anime["basis"] == "default" and anime["market_best"]["name"] == "Seedream 5.0 Pro"
    assert [row["name"] for row in anime["comparison"] if row["picked"]] == ["可图 Kolors"]  # 选中的没进前几名也要在表里
    assert len(anime["comparison"]) == 6


def test_the_model_follows_the_tags_and_a_better_one_elsewhere_is_named():
    models = [model("fake", "t2v"), model("bailian-wan3-video", "t2v"), model("siliconflow-minimax-h3", "t2v")]

    with_sound = choose_model("video_clip", "t2v", models, [], needs=["audio"])
    assert with_sound["id"] == "siliconflow-minimax-h3" and with_sound["basis"] == "market"
    assert "要声音是它的强项" in with_sound["reason"] and "不是本平台实测" in with_sound["reason"]
    assert with_sound["market_id"] == "minimax-h3" and with_sound["market_best"] is None
    assert [row["name"] for row in with_sound["comparison"] if row["picked"]] == ["MiniMax H3（海螺 3.0）"]

    fluffy = choose_model("video_clip", "t2v", models, [], style="fluffy")
    assert fluffy["id"] == "siliconflow-minimax-h3" and fluffy["basis"] == "default"  # 两个都没依据，分不出先后，用默认排在前面的
    assert fluffy["market_best"]["name"] == "Seedance 2.5" and fluffy["market_best"]["status"] == "平台还没接"

    # 总分打平时看谁更对标签：wan3.0 画面稳定过了关（加分），但用户点名要声音，声音是 H3 的强项
    steady = [record("BAILIAN-WAN3-VIDEO", "stability", 5, 3)]
    tied = choose_model("video_clip", "t2v", models, steady, needs=["audio"])
    assert tied["id"] == "siliconflow-minimax-h3" and tied["basis"] == "market"
    assert choose_model("video_clip", "t2v", models, steady)["id"] == "bailian-wan3-video"  # 没点名要什么时，实测过关的优先

    # 实测压过资料：资料上 H3 的声音更强，但它在成绩表里没过关，就排除
    board = [record("SILICONFLOW-MINIMAX-H3", "stability", 6, 1)]
    measured = choose_model("video_clip", "t2v", models, board, needs=["audio"])
    assert measured["id"] == "bailian-wan3-video" and "6 条只过了 1 条，排除" in measured["reason"]


def test_skills_are_picked_by_task_style_need_and_model():
    names = lambda *args: [skill.name for skill in select_skills(*args)]  # noqa: E731
    assert names("video_clip", "t2v", "japanese_anime", ["big_motion", "camera", "audio"], "minimax-h3") == [
        "画面描述", "日式动漫起手", "大动作", "运镜", "MiniMax H3 的写法",  # 最多五张：需求的让位，型号的留着
    ]
    assert names("video_clip", "i2v", "realistic", ["identity"], "wan3") == ["让图动起来", "万相 wan3.0 的写法"]
    assert names("poster_image", "t2i", "cartoon", ["text"], "") == ["海报排字", "画面描述", "美式卡通起手"]
    # GPT Image 2 自己会排版：画海报只给它一张卡片。改海报、画没有字的图，照旧
    assert names("poster_image", "t2i", "realistic", ["text", "product"], "gpt-image-2") == ["GPT Image 的海报写法"]
    assert names("poster_image", "i2i", "realistic", ["text"], "gpt-image-2") == ["海报排字", "照着图改", "写实起手", "GPT Image 的写法"]
    assert names("image", "t2i", "fluffy", [], "gpt-image-2") == ["画面描述", "毛茸茸起手", "GPT Image 的写法"]
    # 成片这一步只写大纲，三类各有一张卡片；画风、构图留到拆镜头和出图时
    assert names("ad_video", "", "cinematic", ["long"], "") == ["广告大纲"]
    assert names("short_drama", "", "cinematic", ["long"], "") == ["短剧大纲"]
    assert names("film") == ["讲解和记录大纲"]
    assert names("evaluate") == []
    assert {skill.styles[0] for skill in SKILLS if skill.styles} == set(STYLE_IDS)  # 七个画风各有一张起手卡片
    assert all(skill.rules and skill.source and skill.does for skill in SKILLS)


def staged(judged: dict, rewritten, writer: str = "改写员") -> callable:
    """假服务器：第一步（判断）回 judged，第二步（改写或写大纲）回 rewritten。靠提示词分辨是哪一步。"""
    def reply(request: httpx2.Request) -> httpx2.Response:
        system = json.loads(request.content)["system"][0]["text"]
        if writer not in system:
            return claude_reply(judged)
        return rewritten if isinstance(rewritten, httpx2.Response) else claude_reply(rewritten)
    return reply


def test_rewriting_is_a_second_request_that_carries_the_chosen_skills():
    client, seen = fake_claude(claude_reply({"prompt": " 一只橘猫趴在窗台上。 "}))
    cards = select_skills("image", "t2i", "fluffy", [], "")

    result = rewrite_with_claude(
        "橘猫趴在窗台上", task="图片生成（文生图）", style_label="毛茸茸", style_stated=False,
        model_label="Kolors", skills=cards, client=client, model="claude-haiku-5-5",
    )

    assert result["prompt"] == "一只橘猫趴在窗台上。" and result["usage"]["output_tokens"] == 60
    body = json.loads(seen[0].content)
    message = body["messages"][0]["content"]
    assert "<style>毛茸茸（平台推荐）</style>" in message and "<model>Kolors</model>" in message
    assert '<skill name="毛茸茸起手">' in message and "<brief>\n橘猫趴在窗台上\n</brief>" in message
    assert body["output_config"]["format"]["schema"]["required"] == ["prompt"]

    empty, _ = fake_claude(claude_reply({"prompt": "  "}))
    with pytest.raises(IntentError, match="空的"):
        rewrite_with_claude("猫", task="图片生成", style_label="", style_stated=False, model_label="", skills=cards, client=empty, model="claude-haiku-5-5")


def test_when_rewriting_fails_the_plan_still_stands_with_the_users_own_words(tmp_path):
    judged = answer("image", brief="一只柴犬", style="fluffy", use="other")
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, seen = fake_claude(staged(judged, claude_reply("", stop_reason="refusal")))
        result = client.post("/api/intent", data={"text": "画一只柴犬"}).json()

    assert len(seen) == 2 and result["intent"] == "image" and result["rewritten"] is False
    assert result["route"]["prompt"] == "一只柴犬" and "没有润色" in result["note"]
    assert result["route"]["model"]["id"] == "fake" and result["skills"]  # 型号和 skill 照样给


def test_the_plan_for_an_ad_carries_tags_skills_and_advice_for_the_video_step(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        meta = client.get("/api/intent/meta").json()
        result = client.post("/api/intent", data={"text": "给这款保温杯做一条 15 秒的带货视频，要有开箱和特写"}).json()

    assert [style["label"] for style in meta["styles"]] == ["写实", "动漫", "日式动漫", "3D 动漫", "毛茸茸", "美式卡通", "电影"]
    assert result["intent"] == "ad_video" and result["route"]["tab"] == "storyboard"
    assert result["tag_labels"] == {"style": "写实", "use": "电商带货", "needs": ["多镜头", "时长长", "商品质感"]}
    assert result["scene"] == "ecommerce_ad" and result["scene_label"] == "电商广告视频"
    assert [skill["name"] for skill in result["skills"]] == ["广告大纲"]
    assert result["rewritten"] is False  # 没填密钥：标签、skill、型号建议都有，只是不写大纲
    # 成片要两个型号：出分镜图的和出视频的，都带着理由
    assert set(result["route"]["model_advice"]) == {"image", "video"}
    assert all(advice["id"] and "comparison" in advice for advice in result["route"]["model_advice"].values())
    assert result["route"]["shot_count"] == 3


def test_the_page_gets_the_plan_first_and_asks_for_the_rewrite_afterwards(tmp_path):
    judged = answer("image", brief="一只柴犬", style="fluffy", style_stated=True, use="other")
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, seen = fake_claude(staged(judged, {"prompt": "一只毛茸茸的柴犬坐在雪地里。"}))
        plan = client.post("/api/intent", data={"text": "画一只毛茸茸的柴犬", "rewrite": "later"}).json()
        asked_so_far = len(seen)
        request = plan["rewrite_request"]
        later = client.post("/api/intent/rewrite", data={**request, "skills": json.dumps(request["skills"])})
        unknown_card = client.post("/api/intent/rewrite", data={"brief": "猫", "skills": '["no-such-card"]'})
        no_cards = client.post("/api/intent/rewrite", data={"brief": "猫"})

    # 第一趟只判断：方案、型号、skill 都有了，提示词先是原话
    assert asked_so_far == 1 and plan["rewritten"] is False and plan["route"]["prompt"] == "一只柴犬"
    assert request["style"] == "fluffy" and request["style_stated"] is True and request["skills"]
    # 第二趟只改写，带的就是第一趟挑好的那几张卡片
    assert later.status_code == 200 and later.json()["prompt"] == "一只毛茸茸的柴犬坐在雪地里。"
    handed_over = json.loads(seen[1].content)["messages"][0]["content"]
    assert "<style>毛茸茸（用户指定）</style>" in handed_over and '<skill name="毛茸茸起手">' in handed_over
    assert unknown_card.status_code == 400 and no_cards.status_code == 400


def test_without_a_key_there_is_nothing_to_rewrite_later(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as client:
        plan = client.post("/api/intent", data={"text": "画一只柴犬", "rewrite": "later"}).json()
        refused = client.post("/api/intent/rewrite", data={"brief": "猫", "skills": '["scene-description"]'})

    assert plan["rewrite_request"] is None and plan["rewritten"] is False
    assert refused.status_code == 400 and "ANTHROPIC_API_KEY" in refused.json()["detail"]


def test_a_stated_style_beats_the_name_of_the_genre():
    # 「动漫插画」是作品的叫法，「欧式写实风格」才是用户点的画风：说明里写着以后者为准
    assert "作品的叫法" in system_prompt(few_shot=False)
    by_rules = classify_by_rules("给我做一个动漫插画，要求是欧式写实风格的")
    assert (by_rules["style"], by_rules["style_stated"]) == ("realistic", True)
    assert classify_by_rules("画一张动漫插画")["style"] == "anime"  # 只有体裁的叫法时照旧


def test_the_reason_says_why_this_model_and_why_not_each_of_the_others():
    names = ("fake", "siliconflow-kolors", "bailian-qwen-image-2", "bailian-wan27-image")
    models = [model(name) for name in names] + [model("openai-gpt-image-2-low", available=False)]
    board = [record("SILICONFLOW-KOLORS", "adherence", 25, 14), record("BAILIAN-WAN27-IMAGE", "adherence", 6, 1)]

    chosen = choose_model("image", "t2i", models, board, style="anime")
    assert chosen["id"] == "siliconflow-kolors" and chosen["basis"] == "scoreboard"
    assert chosen["headline"].startswith("平台里能用的型号中，它实测过关") and "25 条过了 14 条" in chosen["reason"]
    told = "\n".join(chosen["why_not"])
    assert "BAILIAN-QWEN-IMAGE-2：「照提示词做」这一项评过的还不到 3 条" in told  # 没测够的：说没测够
    assert "BAILIAN-WAN27-IMAGE：「照提示词做」这一项实测 6 条只过了 1 条，没过关。" in told  # 没过关的：带上成绩
    assert "OPENAI-GPT-IMAGE-2-LOW：接进平台了，但密钥还没填" in told
    assert "Seedream 5.0 Pro：资料上比它更对口" in told and told.rstrip().endswith("但平台还没接。")
    assert "FAKE" not in told and "SILICONFLOW-KOLORS：" not in told  # 演示型号和选中的那个不在「没选」里

    # 分不出先后时也照实说，说法一样的型号并成一行
    tied = choose_model("image", "t2i", [model(name) for name in names], [], style="anime")
    assert tied["basis"] == "default" and tied["headline"] == ""
    assert any("和它分不出先后，按暂定的默认顺序排在后面" in line for line in tied["why_not"])
    # 用户点了名：别的不用逐个解释
    named = choose_model("image", "t2i", models, board, style="anime", named=["qwen-image-2"])
    assert named["id"] == "bailian-qwen-image-2"
    assert any(line.endswith("你点了名，这次只在点名的型号里挑。") for line in named["why_not"])
    only_fake = choose_model("image", "t2i", [model("fake")], [])
    assert only_fake["why_not"] == [] and only_fake["headline"] == ""


def test_the_conversation_is_remembered_after_a_plan_and_after_it_was_submitted(tmp_path):
    from app.intent.offline import SUBMITTED_NOTE

    judged = answer("image", brief="动漫插画，欧式写实风格，浅粉色调", style="realistic", style_stated=True, use="other", needs=[])

    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, seen = fake_claude(claude_reply(judged))
        meta = client.get("/api/intent/meta").json()
        first = client.post("/api/intent", data={"text": "给我做一个动漫插画，要求是欧式写实风格的", "method": "claude", "rewrite": "later"}).json()
        # 页面记下的是 memo：走哪条流程、定的画风、合起来的内容；点了生成以后再补一句「已提交」
        assert first["memo"].startswith("走「文生图」。画风：写实（用户指定）。内容：动漫插画，欧式写实风格")
        history = json.dumps([
            {"role": "user", "text": "给我做一个动漫插画，要求是欧式写实风格的"},
            {"role": "assistant", "text": first["memo"]},
            {"role": "assistant", "text": meta["submitted_note"]},
        ])
        client.post("/api/intent", data={"text": "我喜欢粉色色调的", "method": "claude", "history": history, "rewrite": "later"})

    assert meta["submitted_note"] == SUBMITTED_NOTE
    content = json.loads(seen[-1].content)["messages"][0]["content"]
    assert "<user>给我做一个动漫插画，要求是欧式写实风格的</user>" in content  # 提交过的那一段还在
    assert "画风：写实（用户指定）" in content and f"<assistant>{SUBMITTED_NOTE}</assistant>" in content
    assert "提交生成以后也一样" in json.loads(seen[-1].content)["system"][0]["text"]
    # 本机规则分不清「接着改」和「另做一件」，提交过的那一段不往后带
    turns = [{"role": "user", "text": "画一只白猫"}, {"role": "assistant", "text": SUBMITTED_NOTE}]
    assert join_turns(turns, "做一段狗的视频") == "做一段狗的视频"
    assert join_turns(turns[:1], "要竖屏的") == "画一只白猫；要竖屏的"
