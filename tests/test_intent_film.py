"""成片这条路：用户说的镜头数、时长、比例带得到分镜页，大纲写到的都有镜头拍，改正类别不带旧标签。不联网。"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.intent import routes
from app.intent.catalog import GENERATING_IDS
from app.intent.choose import parameter_adjustments
from app.intent.claude import OUTPUT_SCHEMA, read_judgement, system_prompt
from app.intent.offline import SUBMITTED_NOTE, classify_by_rules, corrected_kind, load_examples, read_shot_count
from app.intent.outline import DEFAULT_SHOTS, FIELDS, has_outline, instructions_for, labels_to_shoot, schema_for
from app.main import create_app
from app.storyboard.planner import plan_with_model
from app.storyboard.script import check_script
from tests.test_intent import API_KEY, answer, claude_reply, fake_claude, settings_for, staged

DRAMA = "拍个竖屏的短剧，一分钟，六个镜头，女孩发现室友偷偷替她还了房租"
OUTLINE = "片名：没寄出的信\n主角：老邮差\n想要什么：送完最后一封信\n遇到什么：收信人搬走了\n转折：信是写给他自己的\n结尾：他坐在台阶上拆信\n调子：电影"


@pytest.fixture
def client(tmp_path):
    """三家的密钥都填了假的：型号都算能用，但测试里谁也不会真去调。"""
    keys = {"siliconflow_api_key": "x", "bailian_api_key": "x", "bailian_workspace_id": "x"}
    with TestClient(create_app(settings_for(tmp_path, **keys))) as test_client:
        yield test_client


def ask(client, text: str) -> dict:
    return client.post("/api/intent", data={"text": text, "method": "rules", "rewrite": "later"}).json()


# ---- 镜头数、时长、比例 ----

@pytest.mark.parametrize(("text", "count"), [
    ("六个镜头", 6), ("三四个镜头", 4), ("分三幕", 3), ("12 个镜头", 12), ("十二个场景", 12),
    ("第二个镜头不满意", 0), ("磨粉、注水各一个镜头", 0), ("几个镜头", 0), ("标题「三个镜头」", 0), ("画只猫", 0),
])
def test_shot_count_is_read_only_when_the_user_gave_one(text, count):
    assert read_shot_count(text) == count


def test_what_the_user_asked_for_reaches_the_storyboard(client):
    route = ask(client, DRAMA)["route"]
    assert route["shot_count"] == 6
    assert route["film_params"] == {"aspect_ratio": "9:16", "duration_seconds": 60}
    assert "adjustments" not in route  # 6 镜、每镜 10 秒，凑得上，不打扰

    plain = ask(client, "给这款保温杯做一条带货视频")["route"]
    assert plain["shot_count"] == DEFAULT_SHOTS["ad_video"] and plain["film_params"] == {"aspect_ratio": "", "duration_seconds": 0}

    # 建项目时带过去，存在项目里，页面拿它填每一镜的参数
    made = client.post("/api/storyboards", data={"brief": "x", "shots_text": "一只猫", "film_params": json.dumps(route["film_params"])}).json()
    assert client.get(f"/api/storyboards/{made['storyboard']['id']}").json()["storyboard"]["film_params"] == route["film_params"]


def test_what_cannot_be_met_is_said_out_loud(client):
    eight = ask(client, "拍个短剧，八个镜头，女孩发现室友偷偷替她还了房租")["route"]
    assert eight["shot_count"] == 6 and "要求 8 个镜头" in eight["adjustments"][0]

    long = ask(client, "拍个三分钟的短剧，女孩发现室友偷偷替她还了房租")["route"]
    each = 15 if "minimax" in long["model_advice"]["video"]["id"] else 10  # 推荐的型号一镜最长能出几秒
    assert long["adjustments"] == [f"要求 180 秒，按 4 个镜头、每镜最长 {each} 秒，大约 {each * 4} 秒，要更长就加镜头。"]


def test_the_model_reports_the_shot_count_too():
    assert "shot_count" in OUTPUT_SCHEMA["required"] and "- shot_count：" in system_prompt(few_shot=False)
    judged = read_judgement(json.dumps(answer("film", shot_count=5)), "Claude", {})
    assert judged["shot_count"] == 5
    assert "6 个左右的镜头" in instructions_for("ad_video", 6) and "3 个左右的镜头" in instructions_for("ad_video")


# ---- 选型号 ----

@pytest.mark.parametrize("text", [DRAMA, "给这款保温杯做一条 15 秒的带货视频", "做个科普视频，讲月亮为什么有圆缺"])
def test_models_for_single_shots_are_not_chosen_by_what_the_whole_film_needs(client, monkeypatch, text):
    asked = []
    real = routes.choose_model

    def spy(*args, **kwargs):
        asked.append(args[5])
        return real(*args, **kwargs)

    monkeypatch.setattr(routes, "choose_model", spy)
    result = ask(client, text)
    assert len(asked) == 2 and not {"multi_shot", "long"} & {need for needs in asked for need in needs}
    assert {"multi_shot", "long"} <= set(result["needs"])  # 标签本身还在，页面照样看得到


# ---- 成片还是单段 ----

@pytest.mark.parametrize(("text", "intent"), [
    ("给我的奶茶店做个宣传视频", "ad_video"),  # 只说了叫法，没说几镜、多长
    ("三个女孩在天台跳街舞，四个镜头", "film"),  # 有人物，没情节
    ("让这张照片动起来，20 秒", "video_clip"),  # 只有一个画面，多长都是单段
    ("海浪拍沙滩的视频，一个画面不切，20 秒", "video_clip"),
    ("做条一分钟的视频", "clarify"),  # 没说拍什么
    ("做条竖屏的短视频，30 秒", "clarify"),
    ("把我拍的十几段露营视频剪成一条", "out_of_scope"),  # 手里的素材要剪接，办不了
    ("一分钟的视频，海边从日出到夜景", "film"),
    # 「一个画面」「一镜到底」前面跟着每、第、不要，说的恰恰是好几个画面
    ("做条宣传片，四个镜头，每个镜头一个画面", "ad_video"),
    ("拍个短剧，不要一镜到底，分六个镜头", "short_drama"),
    ("科普视频，第一个画面是火山，第二个画面是岩浆", "film"),
    ("旅行片，每段一个画面", "film"),
    ("给保温杯做条带货视频，一镜到底", "ad_video"),  # 叫法本身就是成片
    ("一镜到底拍海浪，40 秒", "video_clip"),
    ("做条六个镜头的视频", "clarify"),  # 只多说了镜头数，还是没说拍什么
])
def test_film_or_single_clip(text, intent):
    assert classify_by_rules(text)["intent"] == intent


def test_the_prompt_asks_the_model_to_work_out_what_the_person_wants():
    prompt = system_prompt(few_shot=False)
    assert "揣摩他真正想得到什么" in prompt and "不要看某个词出没出现" in prompt
    assert "叫法本身就算数" not in prompt  # 不再给它一张「出现哪个词就判哪一类」的表
    assert list(OUTPUT_SCHEMA["properties"])[:2] == ["reason", "intent"]  # 先想明白，再定类别
    kinds = [item["intent"] for item in load_examples()]
    assert {kinds.count(kind) for kind in kinds} == {3}


# ---- 改正类别 ----

def test_correcting_the_kind_starts_from_the_tags_before_the_house_rules(client):
    def fix(plan: dict, intent: str) -> dict:
        return client.post("/api/intent/correct", data={"plan_id": plan["plan_id"], "intent": intent}).json()

    drama = ask(client, "做个小剧场，手工皂卖不出去的老板娘逆袭")
    assert drama["use"] == "story"
    ad = fix(drama, "ad_video")
    assert (ad["use"], ad["scene"]) == ("ecommerce", "ecommerce_ad")
    clip = fix(drama, "video_clip")
    assert clip["needs"] == [] and "多镜头" not in clip["route"]["model"]["reason"]
    assert fix(clip, "short_drama")["use"] == "story"  # 改两次也一样

    poster = ask(client, "做张中秋海报，写上「月满人团圆」")
    assert poster["needs"] == ["text"] and fix(poster, "image")["needs"] == []


@pytest.mark.parametrize(("text", "was", "should_be", "slots"), [
    ("我拍了三段竖屏视频，帮我剪成一条 30 秒的", "out_of_scope", "film", (30, "9:16", 4)),
    ("帮我翻译这张竖屏香水广告的字幕，30 秒", "out_of_scope", "ad_video", (30, "9:16", 3)),
    ("做条一分钟的竖屏视频，六个镜头", "clarify", "short_drama", (60, "9:16", 6)),
])
def test_what_was_said_is_not_lost_when_a_question_is_corrected(client, text, was, should_be, slots):
    plan = ask(client, text)
    assert plan["intent"] == was
    route = client.post("/api/intent/correct", data={"plan_id": plan["plan_id"], "intent": should_be}).json()["route"]
    assert (route["film_params"]["duration_seconds"], route["film_params"]["aspect_ratio"], route["shot_count"]) == slots


@pytest.mark.parametrize(("then", "intent"), [
    ("背景换成雪地", "image"),
    ("画风换成动漫", "image"),
    ("还是做成短剧吧", "short_drama"),  # 又点名要别的，改正就不算了
    ("改成海报，标题写「找毛线球」", "poster_image"),
])
def test_the_corrected_kind_holds_for_the_next_sentence(client, then, intent):
    history = [
        {"role": "user", "text": "做一个小猫找毛线球的短剧视频"}, {"role": "assistant", "text": "已打开分镜工坊"},
        {"role": "user", "text": "应该是图片生成"}, {"role": "assistant", "text": "走「文生图」。"},
    ]
    result = client.post("/api/intent", data={"text": then, "method": "rules", "history": json.dumps(history)}).json()
    assert result["intent"] == intent and "应该是" not in result["brief"] and "毛线球" in result["brief"]


def test_a_correction_ends_when_the_plan_is_submitted():
    fixed = [{"role": "user", "text": "小猫的宣传片"}, {"role": "user", "text": "应该是短剧视频生成"}]
    assert corrected_kind(fixed, "要四个镜头，视频短一点") == "short_drama"
    assert corrected_kind([*fixed, {"role": "assistant", "text": SUBMITTED_NOTE}], "背景换成雪地") == ""
    assert corrected_kind(fixed, "重新来，画一只狗") == corrected_kind([], "画一只猫") == ""


def test_a_picture_already_uploaded_is_used_after_the_kind_is_corrected(client):
    drama = client.post("/api/intent", data={"text": "拍个短剧，女孩在雨里等车", "method": "rules", "attachments": 1}).json()
    assert drama["uses_reference_image"] is False
    fixed = client.post("/api/intent/correct", data={"plan_id": drama["plan_id"], "intent": "image", "attachments": 1}).json()
    assert fixed["route"]["capability"] == "i2i" and fixed["route"]["needs_upload"] is False
    assert fixed["uses_reference_image"] is True and "identity" in fixed["needs"]


def test_the_next_sentence_remembers_which_plan_it_follows(client):
    first = ask(client, DRAMA)
    again = client.post("/api/intent", data={"text": "画风换成动漫", "method": "rules", "follows": first["plan_id"]}).json()
    store = client.app.state.feedback_store
    assert store.get_plan(first["plan_id"])["result"]["follows"] == ""
    assert store.get_plan(again["plan_id"])["result"]["follows"] == first["plan_id"]


def test_a_ratio_that_looks_the_same_is_not_worth_a_warning():
    assert parameter_adjustments({"size": "1536*2688"}, 0, "9:16") == []  # 只差 1.6%
    assert "最接近的可选尺寸为 1024x1536" in parameter_adjustments({"size": "1024x1536"}, 0, "9:16")[0]


def test_plans_saved_before_this_change_can_still_be_corrected(client):
    plan = ask(client, "做条护手霜的带货视频，三个镜头")
    store = client.app.state.feedback_store
    old = store.get_plan(plan["plan_id"])
    result = {key: value for key, value in old["result"].items() if key not in ("own_tags", "shot_count")}
    store.add_plan("old", at=1.0, text=old["text"], intent=old["intent"], scene=old["scene"], recommended={}, draft_kind="", draft="", result=result)
    fixed = client.post("/api/intent/correct", data={"plan_id": "old", "intent": "short_drama"})
    assert fixed.status_code == 200 and fixed.json()["route"]["shot_count"] == 4


def test_the_suggested_style_follows_the_final_use():
    drama = classify_by_rules(DRAMA)  # 句子里有「女孩」，按关键词是角色人物，会推荐动漫
    assert (drama["use"], drama["style"], drama["style_stated"]) == ("story", "cinematic", False)
    assert classify_by_rules("来个女孩的头像")["style"] == "anime"
    # 主角是小动物的故事先用毛茸茸，和提示词里说的一样；故事里还有人的照旧
    assert classify_by_rules("讲一只小猫的小故事，竖屏，30 秒")["style"] == "fluffy"
    assert classify_by_rules("拍个短剧，女孩捡到一只小猫")["style"] == "cinematic"
    assert classify_by_rules("拍个短剧，水墨风，一只小猫找家")["style"] == "anime"


@pytest.mark.parametrize("style", ["", "动漫风", "毛茸茸的"])
def test_a_clip_goes_to_a_model_that_can_run_that_long(client, style):
    model = ask(client, f"海边日落的视频，{style}，15 秒")["route"]["model"]
    assert "minimax" in model["id"] and "时长长是它的强项" in model["reason"]
    assert model["headline"] == "平台里能用的型号中，只有它一次能出 15 秒。" and "分不出先后" not in model["reason"]
    assert any("一次最多出 10 秒，不够你要的 15 秒" in line for line in model["why_not"])
    far = ask(client, f"一镜到底拍海浪，{style}，40 秒")["route"]  # 都不够长：照样给一个，差多少说清楚
    assert far["model"] and "要求 40 秒" in far["adjustments"][0]
    named = ask(client, "用万相拍一段海边日落的视频，15 秒")["route"]
    assert "wan3" in named["model"]["id"]  # 点了名的听他的


# ---- 大纲 ----

@pytest.mark.parametrize("kind", FIELDS)
def test_questions_for_the_user_stay_out_of_the_outline(tmp_path, kind):
    cells = {name: f"{label}的内容" for name, label, _ in FIELDS[kind]}
    judged = answer(kind, brief="一款保温杯", style="realistic", use="ecommerce", uses_reference_image=True, shot_count=5)
    assert "ask" in schema_for(kind)["required"]
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, seen = fake_claude(staged(judged, {**cells, "ask": "它有什么卖点？"}, "大纲编写员"))
        whole = client.post("/api/intent", data={"text": "拍一款保温杯"}).json()
        first = client.post("/api/intent", data={"text": "拍一款保温杯", "rewrite": "later"}).json()
        request = first["rewrite_request"]
        later = client.post("/api/intent/rewrite", data={**request, "skills": json.dumps(request["skills"])}).json()

    assert whole["route"]["ask"] == later["ask"] == "它有什么卖点？"
    assert "卖点？" not in whole["route"]["brief"] and "卖点？" not in later["prompt"]
    assert whole["route"]["outline_ready"] is True and first["route"]["outline_ready"] is False
    assert "先看大纲" in first["route"]["say"]  # 页面马上接着写大纲
    for call in (seen[1], seen[3]):  # 有参考图、要拆几镜，都带给写大纲的那一步
        body = json.loads(call.content)
        assert "<reference_image>" in body["messages"][0]["content"] and "5 个左右的镜头" in body["system"][0]["text"]


def test_an_ad_without_selling_points_has_an_honest_way_to_be_written():
    rules = instructions_for("ad_video")
    assert "没给卖点" in rules and "不写给用户的留言" in rules and "和参考图一样" in rules


def test_without_an_outline_the_page_is_told_so(client, tmp_path):
    plan = ask(client, "讲一只小猫的小故事，竖屏，30 秒")
    assert plan["route"]["outline_ready"] is False and "先把这句话补成大纲" in plan["route"]["say"]

    judged = answer("short_drama", brief="一只小猫的故事", style="fluffy", use="story")
    with TestClient(create_app(settings_for(tmp_path / "b", anthropic_api_key=API_KEY))) as other:
        other.app.state.intent_client, _ = fake_claude(staged(judged, claude_reply("", stop_reason="refusal"), "大纲编写员"))
        failed = other.post("/api/intent", data={"text": "讲一只小猫的小故事"}).json()
    assert "大纲没写成，用的是你的原话" in failed["note"] and failed["route"]["outline_ready"] is False


# ---- 拆镜头 ----

def split(brief: str, kind: str, shots: list[dict], count: int = 4) -> tuple[dict, str]:
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["messages"][0]["content"][-1]["text"])
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"shots": shots}, ensure_ascii=False)}}]})

    return plan_with_model(brief, count, api_key="x", kind=kind, transport=httpx.MockTransport(handle)), seen[0]


def test_the_outline_is_recognized_by_its_cells():
    assert labels_to_shoot("short_drama", OUTLINE) == ["主角", "想要什么", "遇到什么", "转折", "结尾"]
    assert has_outline("short_drama", OUTLINE)
    assert not has_outline("short_drama", "讲一只小猫的小故事") and not has_outline("", OUTLINE)
    assert "转折" not in labels_to_shoot("short_drama", OUTLINE.replace("信是写给他自己的", ""))  # 空着的格子不算


def test_every_cell_of_the_outline_has_to_be_filmed_and_the_missing_ones_are_listed():
    shots = [
        {"shot_size": "全景", "scene": "老邮差推着车", "motion": "", "covers": ["主角", "想要什么"]},
        {"shot_size": "近景", "scene": "空房子门口", "motion": "", "covers": "遇到什么"},
        {"shot_size": "特写", "scene": "拆开的信封", "motion": "", "covers": ["结尾", "没有这一格"]},
    ]
    plan, prompt = split(OUTLINE, "short_drama", shots, 3)
    assert "一件都不许丢" in prompt and "并进同一镜" in prompt and '"covers"' in prompt and "转折" in prompt
    assert [shot["covers"] for shot in plan["shots"]] == [["主角", "想要什么"], ["遇到什么"], ["结尾"]]

    numbered = [{**shot, "index": index} for index, shot in enumerate(plan["shots"], start=1)]
    check = check_script(numbered, "short_drama", OUTLINE)
    assert check["uncovered"] == ["转折"] and check["passed"] is False
    assert check["words"] == ["大纲里的「转折」没有镜头拍到。"]
    # 自己写的镜头、早先拆的项目没有这份标记，不乱报
    bare = [{key: value for key, value in shot.items() if key != "covers"} for shot in numbered]
    assert check_script(bare, "short_drama", OUTLINE)["uncovered"] == []


@pytest.mark.parametrize("kind", FIELDS)
def test_a_bare_sentence_is_split_without_rules_about_the_outline(kind):
    plan, prompt = split("讲一只小猫的小故事", kind, [{"scene": "小猫"}])
    assert "大纲" not in prompt and "可以补" in prompt and "covers" not in prompt
    assert "covers" not in plan["shots"][0]


def test_the_check_on_the_page_uses_the_outline(client):
    client.app.state.judge_api_key = "x"
    shots = [{"shot_size": "全景", "scene": "老邮差推着车", "covers": ["主角"]}, {"shot_size": "近景", "scene": "空房子", "covers": ["遇到什么"]}]
    client.app.state.judge_transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"shots": shots})}}]})
    )
    made = client.post("/api/storyboards", data={"brief": OUTLINE, "mode": "model", "shot_count": 2, "kind": "short_drama"}).json()
    assert made["storyboard"]["script_check"]["uncovered"] == ["想要什么", "转折", "结尾"]


def test_what_the_model_filled_in_is_not_changed_here():
    for kind in GENERATING_IDS:
        judged = read_judgement(json.dumps(answer(kind, style="anime", use="other", duration_seconds=30, uses_reference_image=True)), "Claude", {})
        assert (judged["style"], judged["style_stated"], judged["use"], judged["needs"]) == ("anime", False, "other", [])
