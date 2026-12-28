"""两级接力的测试：两家便宜的先判，说法一样就用，不一样再问贵的。不联网，两家都是假服务器，靠请求里的型号分辨是谁。"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import anthropic
import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from app.intent import gpt
from app.intent.claude import REQUEST_TIMEOUT_SECONDS, build_client, read_judgement
from app.intent.gpt import GPTClient
from app.intent.relay import QUICK_WAIT_SECONDS, SENIOR_WAIT_SECONDS, agreed
from app.main import create_app
from scripts import evaluate_intent, evaluate_reading
from scripts.evaluate_fields import FIELDS_DIR, flows, is_right, summary
from scripts.evaluate_intent import CELLS, HEARD
from tests.test_gpt_intent import API_KEY, fake_gpt, gpt_error, gpt_reply, settings_for
from tests.test_intent import answer, claude_reply, fake_claude

HAIKU, OPUS, LUNA, TERRA = "claude-haiku-5-5", "claude-opus-5-5", "gpt-6-luna", "gpt-6.1-terra"
BOTH_KEYS = {"anthropic_api_key": API_KEY, "openai_api_key": API_KEY}


def model_of(request) -> str:
    return json.loads(request.content)["model"]


def is_writing(request) -> bool:
    return "改写员" in request.content.decode("utf-8")


def claude_says(judged: dict, prompt: str = "Claude 写的。"):
    """judged 是 {型号: 它的判断，或者现成的回话}。改写那一步回 prompt。"""
    def reply(request):
        if is_writing(request):
            return claude_reply({"prompt": prompt}, model=model_of(request))
        said = judged[model_of(request)]
        return claude_reply(said, model=model_of(request)) if isinstance(said, dict) else said
    return fake_claude(reply)


def gpt_says(judged: dict, prompt: str = "GPT 写的。"):
    def reply(request):
        if is_writing(request):
            return gpt_reply({"prompt": prompt}, model_name=model_of(request))
        said = judged[model_of(request)]
        return gpt_reply(said, model_name=model_of(request)) if isinstance(said, dict) else said
    return fake_gpt(reply)


@pytest.fixture
def studio(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, **BOTH_KEYS))) as client:
        yield client


def connect(client: TestClient, claude: dict, gpt_side: dict) -> tuple[list, list]:
    client.app.state.intent_client, asked_claude = claude_says(claude)
    client.app.state.gpt_client, asked_gpt = gpt_says(gpt_side)
    return asked_claude, asked_gpt


def test_when_both_agree_tags_come_from_gpt_and_the_wording_from_claude(studio):
    asked_claude, asked_gpt = connect(
        studio,
        {HAIKU: answer("image", brief="海报的底图，不要任何文字，深蓝色星空", use="", reason="Claude 的理由")},
        {LUNA: answer("image", brief="深蓝色星空", style="realistic", use="scenery", reason="GPT 的理由")},
    )

    plan = studio.post("/api/intent", data={"text": "帮我做个海报的底图，不要任何文字，深蓝色星空"}).json()

    assert [model_of(request) for request in asked_claude] == [HAIKU, OPUS]  # 先判的是便宜的，改写还是原来那个贵的
    assert [model_of(request) for request in asked_gpt] == [LUNA]
    assert plan["brief"] == "海报的底图，不要任何文字，深蓝色星空" and plan["use"] == "scenery"  # 各取各的长处
    assert plan["route"]["prompt"] == "Claude 写的。"
    # 页面写清是谁判的、各等了多久；没有提醒，不挡着「仅自动生成免费任务」
    assert plan["method"] == "relay" and plan["method_label"] == f"{HAIKU} 和 {LUNA} 说法一样" and plan["note"] == ""
    assert [step["step"] for step in plan["steps"]] == [f"判断（{HAIKU}）", f"判断（{LUNA}）", "改写"]
    assert plan["steps"][1]["usage"]["cache_read_input_tokens"] == 700


def test_a_question_to_ask_back_also_comes_from_claude(studio):
    connect(studio, {HAIKU: answer("clarify", question="要一张图，还是一段视频？")}, {LUNA: answer("clarify", question="做什么内容？")})

    plan = studio.post("/api/intent", data={"text": "做个好看的"}).json()

    assert plan["intent"] == "clarify" and plan["route"]["say"] == "要一张图，还是一段视频？"

    connect(studio, {HAIKU: answer("clarify", question="")}, {LUNA: answer("clarify", question="想好了再告诉我？")})
    assert studio.post("/api/intent", data={"text": "还没想好，你先等等"}).json()["route"]["say"] == "想好了再告诉我？"


def test_when_they_disagree_the_senior_decides_and_says_so(studio):
    asked_claude, asked_gpt = connect(
        studio,
        {HAIKU: answer("out_of_scope"), OPUS: answer("recut", reason="只动其中一截")},
        {LUNA: answer("recut")},
    )

    plan = studio.post("/api/intent", data={"text": "vlog 里有一截拍到路人正脸了，拿个空镜给我顶上"}).json()

    assert [model_of(request) for request in asked_claude] == [HAIKU, OPUS] and len(asked_gpt) == 1
    assert plan["intent"] == "recut" and plan["reason"] == "只动其中一截"
    assert plan["method_label"] == f"{HAIKU} 和 {LUNA} 说法不一样，{OPUS} 定的" and plan["note"] == ""
    assert len(plan["steps"]) == 3 and plan["steps"][2]["step"] == f"判断（{OPUS}）"


@pytest.mark.parametrize("trouble, said", [
    (gpt_error(500, message="server exploded"), "server exploded"),
    (gpt_error(429, "insufficient_quota"), "额度用完"),
])
def test_when_one_of_them_does_not_come_back_the_old_way_takes_over(studio, trouble, said):
    asked_claude, asked_gpt = connect(studio, {HAIKU: answer("image", brief="猫"), OPUS: answer("image", brief="一只猫")}, {LUNA: trouble})

    plan = studio.post("/api/intent", data={"text": "画只猫"}).json()

    assert plan["method"] == "claude" and plan["brief"] == "一只猫"  # 只有一家的说法不算数，照老办法问贵的
    assert plan["note"].startswith(f"{LUNA} 没判成：") and said in plan["note"] and "改由 Claude 来判" in plan["note"]
    assert [model_of(request) for request in asked_claude] == [HAIKU, OPUS, OPUS] and len(asked_gpt) == 1


@pytest.mark.parametrize("trouble, said", [(httpx.ConnectError, "没连上 OpenAI"), (httpx.ReadTimeout, "太久没回话")])
def test_when_the_line_drops_or_nobody_answers_in_time_the_old_way_takes_over(studio, trouble, said):
    def silent(request):
        raise trouble("断线", request=request)

    studio.app.state.intent_client, _ = claude_says({HAIKU: answer("image"), OPUS: answer("image", brief="一只猫")})
    studio.app.state.gpt_client, _ = fake_gpt(silent)
    plan = studio.post("/api/intent", data={"text": "画只猫"}).json()

    assert plan["method"] == "claude" and plan["brief"] == "一只猫" and said in plan["note"]


def test_when_a_whole_company_is_down_the_other_one_answers_and_rules_come_last(studio):
    empty = claude_reply("")  # Claude 两个型号回的都不是约定的格式
    connect(studio, {HAIKU: empty, OPUS: empty}, {LUNA: answer("image"), TERRA: answer("image", brief="GPT 判的猫")})
    by_gpt = studio.post("/api/intent", data={"text": "画只猫"}).json()

    connect(studio, {HAIKU: empty, OPUS: empty}, {LUNA: gpt_error(500), TERRA: gpt_error(500)})
    by_rules = studio.post("/api/intent", data={"text": "画只猫"}).json()

    assert by_gpt["method"] == "gpt" and by_gpt["brief"] == "GPT 判的猫" and by_gpt["route"]["prompt"] == "GPT 写的。"
    assert by_rules["method"] == "rules" and by_rules["intent"] == "image" and "按关键词猜的" in by_rules["note"]


def test_the_two_are_asked_at_the_same_time_not_one_after_the_other(studio):
    together = threading.Barrier(2, timeout=10)  # 两家都到了才放行：要是排着队问，这里会一直等到出错

    def meet(reply):
        together.wait()
        return reply

    studio.app.state.intent_client, _ = fake_claude(lambda request: meet(claude_reply(answer("clarify", question="图还是视频？"), model=HAIKU)))
    studio.app.state.gpt_client, _ = fake_gpt(lambda request: meet(gpt_reply(answer("clarify"), model_name=LUNA)))

    assert studio.post("/api/intent", data={"text": "帮我做个宣传"}).json()["method"] == "relay"


def test_the_quick_ones_are_not_waited_for_long_and_not_asked_twice(studio, monkeypatch):
    monkeypatch.setattr(gpt.time, "sleep", lambda seconds: None)
    seen = []

    def busy(request):
        seen.append((model_of(request), request.extensions["timeout"]["read"]))
        return gpt_error(500)

    studio.app.state.intent_client, asked_claude = fake_claude(claude_reply("", stop_reason="refusal"))
    studio.app.state.gpt_client = GPTClient(API_KEY, transport=httpx.MockTransport(busy))  # 平时出错会重发两次
    studio.post("/api/intent", data={"text": "画只猫"})

    assert seen == [(LUNA, QUICK_WAIT_SECONDS)]
    assert asked_claude[0].extensions["timeout"]["read"] == QUICK_WAIT_SECONDS
    assert asked_claude[1].extensions["timeout"]["read"] == REQUEST_TIMEOUT_SECONDS  # 只有一家没回来，不是断网：贵的照平时那样等


def test_when_neither_quick_one_comes_back_the_senior_ones_are_asked_only_once(studio, monkeypatch):
    """两家都没回来多半是断网了：再一家家试三遍、每遍等一分钟，人要干等六分钟。"""
    monkeypatch.setattr(gpt.time, "sleep", lambda seconds: None)
    seen = []

    def silent(request):
        seen.append((model_of(request), request.extensions["timeout"]["read"]))
        raise (httpx2 if "claude" in model_of(request) else httpx).ReadTimeout("一直不回话", request=request)

    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(silent))
    studio.app.state.intent_client = build_client(API_KEY, http_client=http_client)  # 平时没回来会再发两次
    studio.app.state.gpt_client = GPTClient(API_KEY, transport=httpx.MockTransport(silent))
    plan = studio.post("/api/intent", data={"text": "画只猫"}).json()

    assert sorted(seen) == sorted([(HAIKU, QUICK_WAIT_SECONDS), (LUNA, QUICK_WAIT_SECONDS), (OPUS, SENIOR_WAIT_SECONDS), (TERRA, SENIOR_WAIT_SECONDS)])
    assert plan["method"] == "rules" and "没连上 Claude" in plan["note"] and "太久没回话" in plan["note"]


ODD_REPLIES = {
    "Claude 那边回了一页网页": ({HAIKU: httpx2.Response(200, text="<html>请先登录</html>", headers={"content-type": "text/html"})}, {}),
    "GPT 那边回了一个列表": ({}, {LUNA: httpx.Response(200, json=[1, 2])}),
    "GPT 那边回的里面是空的": ({}, {LUNA: httpx.Response(200, json={"status": "completed", "output": [None]})}),
}


@pytest.mark.parametrize("claude_side, gpt_side", ODD_REPLIES.values(), ids=ODD_REPLIES)
def test_an_odd_reply_from_a_quick_one_only_means_asking_the_senior(studio, claude_side, gpt_side):
    judged = answer("image", brief="一只猫")
    connect(studio, {HAIKU: judged, OPUS: judged, **claude_side}, {LUNA: judged, TERRA: judged, **gpt_side})

    plan = studio.post("/api/intent", data={"text": "画只猫"}).json()

    assert plan["method"] == "claude" and plan["brief"] == "一只猫"
    assert " 没判成：" in plan["note"] and "改由 Claude 来判" in plan["note"]


def test_a_reply_without_a_token_count_is_still_an_answer(studio):
    judged = answer("image", brief="一只猫")
    bare = json.loads(claude_reply(judged, model=HAIKU).content)
    del bare["usage"]
    connect(studio, {HAIKU: httpx2.Response(200, json=bare), OPUS: judged}, {LUNA: judged})

    plan = studio.post("/api/intent", data={"text": "画只猫", "rewrite": "later"}).json()

    assert plan["method"] == "relay" and plan["steps"][0]["usage"]["input_tokens"] == 0


def test_when_the_senior_cannot_write_the_other_company_writes_unless_one_was_picked(studio):
    """贵的那家只在写稿时报错：判断照样是接力判的，稿子换另一家写，并且说出来。用户点名选了谁，就只用谁。"""
    judged, busy = answer("image", brief="一只猫"), httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    studio.app.state.intent_client, asked_claude = fake_claude(lambda request: busy if is_writing(request) else claude_reply(judged, model=model_of(request)))
    studio.app.state.gpt_client, asked_gpt = gpt_says({LUNA: judged})

    def write(plan: dict):
        return studio.post("/api/intent/rewrite", data={**plan["rewrite_request"], "skills": json.dumps(plan["rewrite_request"]["skills"])})

    planned = studio.post("/api/intent", data={"text": "画只猫", "rewrite": "later"}).json()
    written = write(planned)
    assert planned["method"] == "relay" and planned["rewrite_request"]["by"] == "claude"
    assert written.json()["prompt"] == "GPT 写的。" and written.json()["note"] == "Claude 接口报错（529）：Overloaded。这次改由 GPT 来写。"
    assert model_of(asked_gpt[-1]) == TERRA

    at_once = studio.post("/api/intent", data={"text": "画只猫"}).json()  # 不分两次问的走法也一样
    assert at_once["route"]["prompt"] == "GPT 写的。" and "改由 GPT 来写" in at_once["note"]

    picked = studio.post("/api/intent", data={"text": "画只猫", "method": "claude", "rewrite": "later"}).json()
    corrected = studio.post("/api/intent/correct", data={"plan_id": picked["plan_id"], "intent": "video_clip"}).json()
    refused = [write(plan) for plan in (picked, corrected)]
    assert [reply.status_code for reply in refused] == [502, 502] and "Overloaded" in refused[0].json()["detail"]

    studio.app.state.gpt_client, _ = fake_gpt(gpt_error(500, message="server exploded"))
    nobody = write(planned)
    assert nobody.status_code == 502 and "Overloaded" in nobody.json()["detail"] and "server exploded" in nobody.json()["detail"]


def test_the_relay_steps_aside_when_told_who_goes_first_or_when_a_key_is_missing(tmp_path):
    for index, keys in enumerate((BOTH_KEYS, {**BOTH_KEYS, "intent_brain": "claude"}, {"openai_api_key": API_KEY}, {})):
        with TestClient(create_app(settings_for(tmp_path / str(index), **keys))) as client:
            assert client.get("/api/intent/meta").json()["relay"] == ([HAIKU, LUNA] if index == 0 else [])


def test_a_hand_picked_judge_does_not_go_through_the_relay(studio):
    judged = answer("image", brief="一只猫")
    asked_claude, asked_gpt = connect(studio, {OPUS: judged}, {TERRA: judged})

    by_claude = studio.post("/api/intent", data={"text": "画只猫", "method": "claude", "rewrite": "later"}).json()
    by_gpt = studio.post("/api/intent", data={"text": "画只猫", "method": "gpt", "rewrite": "later"}).json()
    by_rules = studio.post("/api/intent", data={"text": "画只猫", "method": "rules"}).json()
    unknown = studio.post("/api/intent", data={"text": "画只猫", "method": "relay"})

    assert by_claude["method_label"] == "Claude（清单加例句）" and by_gpt["method_label"] == "GPT（清单加例句）"
    assert [step["step"] for step in by_claude["steps"]] == ["判断"] and by_rules["method"] == "rules"
    assert len(asked_claude) == 1 and len(asked_gpt) == 1
    assert unknown.status_code == 400  # 接力是自动模式里的做法，不能点名


def corrected_to(studio, plan: dict, intent: str) -> dict:
    return studio.post("/api/intent/correct", data={"plan_id": plan["plan_id"], "intent": intent}).json()


def test_correcting_a_plan_from_the_relay_still_gets_it_rewritten(studio):
    connect(studio, {HAIKU: answer("video_clip", brief="小猫追毛线球")}, {LUNA: answer("video_clip")})
    plan = studio.post("/api/intent", data={"text": "小猫追毛线球", "rewrite": "later"}).json()

    asked_claude, _ = connect(studio, {HAIKU: answer("image", brief="小猫追毛线球", style="fluffy")}, {LUNA: answer("image", style="anime", use="social")})
    corrected = corrected_to(studio, plan, "image")

    assert corrected["intent"] == "image" and corrected["rewrite_request"]["by"] == "claude"
    assert corrected["method"] == "relay" and len(corrected["steps"]) == 2 and corrected["style"] == "anime"  # 两家照改正后的类别各想一遍
    assert corrected["reason"] == "你改成了「图片生成」。" and corrected["note"] == ""
    assert "<user_correction>image（图片生成）</user_correction>" in asked_claude[0].content.decode("utf-8")


def test_an_answer_that_ignores_the_correction_is_not_used(studio):
    """它还坚持原来的类别，画风、用途就都是空的。有一家照着填了就用那一家；都没有，请贵的；还没有，沿用上一次的，并说出来。"""
    connect(studio, {HAIKU: answer("clarify", question="拍什么？")}, {LUNA: answer("clarify", question="拍什么？")})
    plan = studio.post("/api/intent", data={"text": "小猫追毛线球", "rewrite": "later"}).json()
    stubborn, obeyed = answer("clarify", question="拍什么？"), answer("image", brief="小猫追毛线球", style="fluffy", use="social")

    connect(studio, {HAIKU: stubborn}, {LUNA: obeyed})
    one = corrected_to(studio, plan, "image")
    assert (one["style"], one["use"], one["note"], one["method_label"]) == ("fluffy", "social", "", f"{LUNA} 填的")

    connect(studio, {HAIKU: stubborn, OPUS: obeyed}, {LUNA: stubborn})
    assert corrected_to(studio, plan, "image")["style"] == "fluffy"

    connect(studio, {HAIKU: stubborn, OPUS: stubborn}, {LUNA: stubborn, TERRA: stubborn})
    none = corrected_to(studio, plan, "image")
    assert none["intent"] == "image" and none["style"] and "沿用上一次的" in none["note"] and "猜的" not in none["note"]


def test_correcting_a_plan_still_works_when_nobody_answers(studio):
    connect(studio, {HAIKU: answer("video_clip", brief="小猫追毛线球", style="fluffy", use="social")}, {LUNA: answer("video_clip", style="fluffy", use="social")})
    plan = studio.post("/api/intent", data={"text": "小猫追毛线球", "rewrite": "later"}).json()
    connect(studio, {HAIKU: claude_reply(""), OPUS: claude_reply("")}, {LUNA: gpt_error(500), TERRA: gpt_error(500)})
    corrected = corrected_to(studio, plan, "image")
    assert (corrected["intent"], corrected["brief"], corrected["style"]) == ("image", "小猫追毛线球", "fluffy")
    assert corrected["note"].endswith("大模型没能照这一类重填，画风、用途这些沿用上一次的。") and "猜的" not in corrected["note"]


def test_a_model_either_of_them_heard_refused_is_not_used(studio):
    connect(studio, {HAIKU: answer("image", brief="一只猫", models_refused=["kolors"])}, {LUNA: answer("image", models_wanted=["kolors", "flux"])})
    plan = studio.post("/api/intent", data={"text": "画只猫，别用可图", "rewrite": "later"}).json()
    assert plan["excluded_models"] == ["kolors"] and plan["named_models"] == ["flux"]


def test_what_was_asked_for_early_on_is_kept_in_the_record(studio):
    """对话只带最近几轮。时长、比例、点名的型号不写在内容里，跟着平台的记录往后带。"""
    asked = answer("video_clip", brief="小猫追毛线球", style="fluffy", duration_seconds=8, aspect_ratio="9:16", models_refused=["wan3"], models_wanted=["minimax-h3"])
    connect(studio, {HAIKU: asked}, {LUNA: asked})
    memo = studio.post("/api/intent", data={"text": "小猫追毛线球，竖屏 8 秒，用海螺，不要万相", "rewrite": "later"}).json()["memo"]
    assert "用户说过：8 秒，9:16，点名用 MiniMax H3（海螺 3.0），不要用 通义万相 wan3.0。" in memo and memo.endswith("内容：小猫追毛线球")


def test_when_either_of_them_hears_wait_nothing_starts_by_itself(studio):
    connect(studio, {HAIKU: answer("image", brief="一只猫", hold=True)}, {LUNA: answer("image", brief="一只猫")})
    assert studio.post("/api/intent", data={"text": "画只猫，出之前先给我看看", "rewrite": "later"}).json()["hold"] is True


def test_the_conversation_reaches_both_of_them(studio):
    judged = answer("image", brief="海边的猫", style="anime", style_stated=True)
    asked_claude, asked_gpt = connect(studio, {HAIKU: judged}, {LUNA: judged})
    history = json.dumps([{"role": "user", "text": "画一只海边的猫"}, {"role": "assistant", "text": "走「文生图」。画风：写实（平台推荐）。内容：海边的猫"}])

    studio.post("/api/intent", data={"text": "画风换成动漫", "history": history, "attachments": "1", "rewrite": "later"})

    for request in (*asked_claude, *asked_gpt):
        told = request.content.decode("utf-8")
        assert "画一只海边的猫" in told and "画风换成动漫" in told and "用户传了 1 张图" in told


# ---- 考试脚本 ----

def test_the_exam_keeps_every_answer_and_adds_up_each_call_at_its_own_price(monkeypatch):
    said = {HAIKU: answer("out_of_scope", shot_count=0), LUNA: answer("recut", shot_count=0), OPUS: answer("recut", shot_count=0)}
    monkeypatch.setattr(evaluate_intent, "recognize", lambda text, method, client, model, history, attachments, corrected: {
        **read_judgement(json.dumps(said[model]), "", {}), "method": method, "model": model, "seconds": 1.0, "usage": {"input_tokens": 1_000_000, "output_tokens": 0},
    })
    pretend = SimpleNamespace(with_options=lambda **options: None)
    state = SimpleNamespace(deepseek_client=None, deepseek_model="", intent_client=pretend, intent_model=OPUS, gpt_client=pretend, gpt_model=TERRA,
                            gemini_client=None, gemini_model="", intent_brain="")

    row = evaluate_intent.answer_row({"id": "a", "text": "换掉一截", "expected": "recut"}, evaluate_intent.ask_relay(state, {"text": "换掉一截"}))
    cost = evaluate_intent.spend_of([row, row])

    assert row["predicted"] == "recut" and {call["model"]: call["intent"] for call in row["calls"]} == {
        HAIKU: "out_of_scope", LUNA: "recut", OPUS: "recut"}
    assert cost["calls"] == 6 and cost["usd_per_call"] == pytest.approx(0.1 + 0.1 + 4.0)  # 一句话三次加起来，不是三次的平均
    assert evaluate_intent.run_name("relay", "随便什么", "blind") == "relay+blind"


def test_cells_are_marked_by_the_key_and_a_silent_key_means_everyone_agreed():
    needs = {"must": ["text"], "may": ["product"]}
    assert is_right(needs, "needs", ["text"]) and is_right(needs, "needs", ["product", "text"])
    assert not is_right(needs, "needs", ["product"]) and not is_right(needs, "needs", ["text", "draft"])  # 漏贴、多贴都不算对

    brief = {"keep": [["慢放", "慢动作"], ["现摘 38一篮"]]}
    assert is_right(brief, "brief", "慢动作，写上“现摘 38一篮”") and not is_right(brief, "brief", "写上“现摘 38一篮”")
    assert not is_right(brief, "brief", "慢放，写上“现摘，38一篮”")  # 要写在图上的字，多一个逗号也不行

    assert is_right({"ok": [7, 8]}, "duration_seconds", 8) and not is_right({"ok": [7, 8]}, "duration_seconds", 0)
    assert is_right(None, "use", "随便什么")


def test_published_cell_scores_can_be_recomputed_from_the_stored_answers():
    """说明文档里的数抄自这两份成绩，成绩要能从仓库里的答卷和标准答案重算出来。"""
    for paper in ("blind", "practice"):
        stored = json.loads((FIELDS_DIR / f"{paper}.json").read_text(encoding="utf-8"))
        assert json.loads(json.dumps(summary(paper))) == stored
    assert {who: sum(marks.values()) for who, marks in flows().items()} == {HAIKU: 25, LUNA: 26, OPUS: 26, "relay": 26}
    key = json.loads((FIELDS_DIR / "key.json").read_text(encoding="utf-8"))["blind"]
    assert len(key) == 60 and all(set(CELLS) < set(cells) for cells in key.values())  # 盲卷每一格都先标好了
    loosened = [rule for cells in key.values() for cell, rule in cells.items() if cell in CELLS and "first" in rule]
    assert len(loosened) == 10 and all(rule["why"].startswith("后来放宽") for rule in loosened)  # 看完答案才放宽的，都写了理由、留着原来的


def test_published_reading_scores_can_be_recomputed_from_the_stored_answers():
    stored = json.loads((evaluate_reading.READING_DIR / "scores.json").read_text(encoding="utf-8"))
    assert json.loads(json.dumps(evaluate_reading.scores("exam"))) == stored
    assert (stored["cases"], stored[evaluate_reading.WORDS], stored[evaluate_reading.MODEL]) == (48, 37, 47)


def test_the_relay_on_paper_is_the_relay_in_the_code():
    """答卷里记着两家各自的原答案，照现在的代码重合一遍，要和当时存下来的最后结果一样。"""
    rows = [row for paper in ("", "+blind", "+turns", "+holdout", "+holdout-turns", "+flows")
            for row in evaluate_intent.read_rows(evaluate_intent.RESULTS_DIR / f"relay{paper}.jsonl")]
    for row in rows:
        by = {"claude" if call["model"] == HAIKU else "gpt": {**call, "prompt": call["brief"]} for call in row["calls"] if call["model"] != OPUS}
        merged = agreed(by)
        final = merged or row["calls"][-1]
        assert (len(row["calls"]) == 2) == (merged is not None)
        assert final["intent"] == row["predicted"] and all(final[cell] == row[cell] for cell in ("question", *CELLS, *HEARD))
