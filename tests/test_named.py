"""用户点名要拍的，从写大纲一路带到分镜页：定几镜、编号交给拆镜头的模型、漏了补一次、还漏的写在页面上。不联网。"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.intent.outline import FIELDS, labels_to_shoot, named_to_shoot, shots_for, tidy_named
from app.intent.offline import SHOTS_SAID
from app.main import create_app
from app.storyboard import planner
from app.storyboard.planner import GPT_MODEL, PlanError, plan_with_model
from app.storyboard.script import check_script, filmed_in
from scripts import evaluate_outline
from tests.test_gpt_intent import fake_gpt, gpt_error, gpt_reply
from tests.test_intent import API_KEY, answer, claude_reply, fake_claude, settings_for, staged

BASKET = "\n".join([
    "片名：爷爷的竹篮", "讲什么：一只竹篮怎么编出来，给小学生看", "开头：爷爷上山，砍下一根青竹扛回家",
    "中间：院子里，爷爷把竹子劈成细长的篾条，再起底、收口", "结尾：傍晚，爷爷坐在门槛上抽旱烟", "调子：写实，要安静",
])
NAMED = ["爷爷", "上山砍竹", "劈篾", "起底", "收口", "坐在门槛上抽旱烟", "给小学生看", "要安静", "五个镜头"]
TO_SHOOT = NAMED[:6]


def shot(scene: str, named: list | None = None, **fields) -> dict:
    return {"shot_size": "", "scene": scene, "motion": "", "covers": ["开头", "中间", "结尾"], "named": named or [], **fields}


def numbered(shots: list[dict]) -> list[dict]:
    return [{**item, "index": index} for index, item in enumerate(shots, start=1)]


def server(*replies: list[dict] | int) -> tuple[httpx.MockTransport, list[dict]]:
    """拆镜头的假服务器，按先后回这几份镜头；给的是数字就回这个错误码。另回收到的请求。"""
    seen: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        reply = replies[len(seen) - 1]
        if isinstance(reply, int):
            return httpx.Response(reply, text="出错了")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({"shots": reply}, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 500},
        })

    return httpx.MockTransport(handle), seen


def split(*replies, named: list[str] | None = None, count: int = 2) -> tuple[dict, list[dict]]:
    transport, seen = server(*replies)
    return plan_with_model(BASKET, count, api_key=API_KEY, kind="film", named=NAMED if named is None else named, transport=transport), seen


# ---- 清单里哪些要拍，要拆几镜 ----

def test_only_what_can_be_seen_needs_a_shot():
    assert named_to_shoot("film", BASKET, NAMED) == TO_SHOOT  # 给谁看、什么感觉、几个镜头都不是画面；「劈篾」拆开写也认得
    assert named_to_shoot("film", "一句没分格子的话，爷爷上山砍竹", NAMED) == []


def test_only_a_bare_count_is_left_out_not_a_thing_with_a_number_in_it():
    outline = BASKET.replace("再起底、收口", "再看三幕舞剧谢幕，老街的两个场景")
    asked = ["三幕舞剧谢幕", "老街的两个场景", "五个镜头", "分成三幕", "大概八个镜头左右"]
    assert named_to_shoot("film", outline, asked) == asked[:2]


def test_what_the_user_deletes_from_the_outline_is_no_longer_asked_for():
    edited = BASKET.replace("再起底、收口", "再刮青")
    assert named_to_shoot("film", edited, NAMED) == ["爷爷", "上山砍竹", "劈篾", "坐在门槛上抽旱烟"]
    # 一格里另起一行接着写的，还算这一格
    assert "收口" in named_to_shoot("film", BASKET.replace("再起底、收口", "\n再起底\n再收口"), NAMED)


@pytest.mark.parametrize(("kind", "count", "shots"), [
    ("ad_video", 0, 3), ("ad_video", 4, 3), ("ad_video", 5, 4), ("short_drama", 5, 4), ("film", 7, 5), ("film", 9, 6), ("film", 20, 6),
])
def test_more_shots_only_when_the_usual_number_cannot_hold_them(kind, count, shots):
    assert shots_for(kind, [str(number) for number in range(count)]) == shots


@pytest.mark.parametrize(("words", "said"), [
    ("8个镜头左右", True), ("分三段说", True), ("一步一个镜头", True), ("镜头别超过10个", True), ("检测 试驾 过户三个场景", True),
    ("一镜到底拍一支香水广告", True), ("给我们市做一条十几个镜头的宣传片", True), ("镜头要多，10来个镜头", True), ("二十多个镜头", True),
    ("拍三场戏", True), ("一镜拍完", True), ("第二个镜头换掉，其他留着", False), ("第十二个镜头", False), ("第2幕再快一点", False),
    ("十来个人围着火锅", False), ("画面里有三个人", False), ("多用长镜头", False),
    ("门头、锅底、毛肚下锅都得有", False), ("拍一段视频，三十秒", False), ("翻垭口碰上一场大雪", False), ("分镜你排", False),
])
def test_a_list_of_things_is_not_a_number_of_shots(words, said):
    """本机兜底时认镜头数的规则。平时由大模型说。"""
    assert bool(SHOTS_SAID.search(words)) is said


def test_the_list_is_tidied():
    assert tidy_named([" 门头 ", "", "锅底", "门头", 3]) == ["门头", "锅底", "3"]


def test_the_product_itself_is_not_a_missing_shot():
    ad = "\n".join(f"{label}：内容" for _, label, _ in FIELDS["ad_video"])
    assert labels_to_shoot("ad_video", ad) == ["开头三秒", "怎么拍出好处", "结尾"]


def test_the_outline_step_hands_the_list_on(tmp_path):
    cells = {name: BASKET.split(f"{label}：")[1].split("\n")[0] for name, label, _ in FIELDS["film"]}
    judged = answer("film", brief="爷爷编竹篮", style="realistic", use="other")
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, _ = fake_claude(staged(judged, {"named": NAMED, **cells, "ask": ""}, "大纲编写员"))
        request = client.post("/api/intent", data={"text": "记录爷爷编竹篮", "rewrite": "later"}).json()["rewrite_request"]
        written = client.post("/api/intent/rewrite", data={**request, "skills": json.dumps(request["skills"])}).json()
    assert (written["named"], written["to_shoot"], written["shot_count"]) == (NAMED, TO_SHOOT, 4)
    assert "给小学生看" not in written["prompt"].split("开头")[1]  # 清单不进大纲正文


# ---- 拆镜头 ----

def test_the_list_is_numbered_and_every_shot_says_what_it_films():
    plan, seen = split([shot("爷爷上山砍竹", [1, 2]), shot("院子里", ["3", 4, 5, 6, 99])])
    prompt = seen[0]["messages"][0]["content"][-1]["text"]
    assert "1. 爷爷\n2. 上山砍竹\n3. 劈篾" in prompt and '"where"' in prompt and "给小学生看" not in prompt.split("用户点名：")[1]
    assert [item["named"] for item in plan["shots"]] == [["爷爷", "上山砍竹"], ["劈篾", "起底", "收口", "坐在门槛上抽旱烟"]]
    assert (plan["named"], plan["rounds"], plan["tokens_in"], len(seen)) == (TO_SHOOT, 1, 900, 1)  # 一样没漏，不多问


def test_what_is_missing_is_asked_for_once_more():
    first = [shot("爷爷上山砍竹", [1, 2]), shot("院子里", [3, 4])]
    plan, seen = split(first, [shot("爷爷上山砍竹", [1, 2]), shot("院子里", [3, 4, 5, 6])])
    assert (plan["rounds"], plan["tokens_in"], plan["tokens_out"]) == (2, 1800, 1000)
    answered, asked = seen[1]["messages"][1:]
    assert answered["role"] == "assistant" and "爷爷上山砍竹" in answered["content"]
    assert "用户点名的「收口」「坐在门槛上抽旱烟」" in asked["content"] and "起底" not in asked["content"]
    assert check_script(numbered(plan["shots"]), "film", BASKET, plan["named"])["named_missing"] == []


@pytest.mark.parametrize("second", [
    [shot("爷爷上山砍竹", [1, 2])],  # 第二版漏得更多
    500,  # 第二次断了
])
def test_the_better_of_the_two_is_kept(second):
    plan, seen = split([shot("爷爷上山砍竹", [1, 2]), shot("院子里", [3, 4, 5])], second)
    assert len(plan["shots"]) == 2 and len(seen) == 2  # 只补一次，断了也不再试
    # 补过还漏的，写在分镜页上
    check = check_script(numbered(plan["shots"]), "film", BASKET, plan["named"])
    assert check["named_missing"] == ["坐在门槛上抽旱烟"] and check["passed"] is False
    assert "你点名的「坐在门槛上抽旱烟」没有镜头拍到，在合适的那一镜里写上。" in check["words"]


def test_a_cell_nobody_films_is_asked_for_too():
    named = [1, 2, 3, 4, 5, 6]
    plan, seen = split([shot("爷爷上山", named, covers=["开头"]), shot("院子里", covers=["中间"])], [shot("爷爷上山", named), shot("门槛上")])
    assert "大纲里的「结尾」" in seen[1]["messages"][2]["content"] and "用户点名的" not in seen[1]["messages"][2]["content"]
    assert plan["shots"][1]["scene"] == "门槛上"


def test_without_a_list_nothing_changes():
    plan, seen = split([shot("爷爷上山"), shot("院子里")], named=[])
    prompt = seen[0]["messages"][0]["content"][-1]["text"]
    assert "点名" not in prompt and '"where"' not in prompt and len(seen) == 1
    assert plan["named"] == [] and "named" not in plan["shots"][0]


FULL = {"subject": "爷爷", "style": "写实", "shots": [shot("爷爷上山砍竹", [1, 2, 3, 4, 5, 6])]}


def split_by(gpt=None, qwen=None, claude=None) -> dict:
    return planner.plan(
        BASKET, 1, gpt=gpt, api_key=API_KEY if qwen else "", transport=qwen, claude=claude, claude_model="claude-opus-5-5", kind="film", named=NAMED,
    )


def test_the_cheap_gpt_goes_first_and_the_next_one_steps_in_when_it_fails():
    gpt, asked = fake_gpt(gpt_reply(FULL, model_name=GPT_MODEL))
    transport, qwen_asked = server(FULL["shots"], FULL["shots"])
    plan = split_by(gpt, transport)
    assert (plan["model"], plan["shots"][0]["named"], plan["tokens_in"], plan["tokens_out"]) == (GPT_MODEL, TO_SHOOT, 900, 60)
    assert qwen_asked == [] and "2. 上山砍竹" in json.loads(asked[0].content)["input"][0]["content"][0]["text"]

    broke, _ = fake_gpt(gpt_error(429, "insufficient_quota"))
    assert split_by(broke, transport)["model"] == planner.DEFAULT_JUDGE_MODEL
    claude, _ = fake_claude(claude_reply(FULL))
    assert split_by(broke, server(500)[0], claude)["model"] == "claude-opus-5-5"
    with pytest.raises(PlanError, match=f"{GPT_MODEL} 没拆成：OpenAI 账户的额度用完了"):  # 后面没人了，就说这一家为什么没成
        split_by(broke)
    with pytest.raises(PlanError, match="先在 .env 里填"):
        split_by()


def test_every_model_is_asked_once_more_with_what_it_missed():
    first, second = {"shots": [shot("爷爷上山砍竹", [1, 2, 3, 4])]}, FULL
    gpt, asked = fake_gpt(lambda request: gpt_reply(first if len(json.loads(request.content)["input"]) == 1 else second))
    claude, claude_asked = fake_claude(lambda request: claude_reply(first if len(json.loads(request.content)["messages"]) == 1 else second))
    for plan, bodies, turns in ((split_by(gpt), asked, "input"), (split_by(claude=claude), claude_asked, "messages")):
        assert (plan["rounds"], plan["shots"][0]["named"], plan["named"], plan["usage"]["output_tokens"]) == (2, TO_SHOOT, TO_SHOOT, 120)
        assert "「收口」" in json.loads(bodies[1].content)[turns][2]["content"]  # 两次的用量加在一起


def test_the_reference_picture_reaches_gpt_too():
    gpt, asked = fake_gpt(gpt_reply(FULL))
    planner.plan_with_gpt(BASKET, 1, client=gpt, material_image=(b"image-bytes", "jpg"), kind="film", named=NAMED)
    picture, text = json.loads(asked[0].content)["input"][0]["content"]
    assert picture == {"type": "input_image", "image_url": "data:image/jpeg;base64,aW1hZ2UtYnl0ZXM="} and planner.WITH_MATERIAL in text["text"]


# ---- 分镜页 ----

def test_a_shot_loses_what_the_user_edits_out():
    drafted = {"scene": "院子里，爷爷把青竹劈成细篾", "motion": "镜头推近"}
    marked = {**drafted, "named": ["劈篾", "刮青"], "draft": drafted}  # 「刮青」这几个字没写进去，是模型说拍到了
    assert filmed_in(marked, ["爷爷", "劈篾", "刮青", "收口"]) == ["爷爷", "劈篾", "刮青"]
    assert filmed_in({**marked, "motion": "镜头拉远"}, ["劈篾", "刮青"]) == ["劈篾", "刮青"]  # 改的是别的，照旧算拍到
    assert filmed_in({**marked, "scene": "院子里空无一人"}, ["劈篾", "刮青"]) == ["刮青"]  # 原来写着、现在没了的不算


def test_the_page_says_which_named_thing_is_missing(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, siliconflow_api_key=API_KEY))) as client:
        client.app.state.judge_transport, _ = server(*[[shot("爷爷上山砍竹", [1, 2]), shot("院子里", [3, 4, 5])]] * 2)
        fields = {"brief": BASKET, "mode": "model", "shot_count": 2, "kind": "film", "named": json.dumps(NAMED)}
        project = client.post("/api/storyboards", data=fields).json()["storyboard"]
        assert project["named"] == TO_SHOOT and project["shots"][1]["named"] == ["劈篾", "起底", "收口"]
        assert project["script_check"]["named_missing"] == ["坐在门槛上抽旱烟"]

        # 人在哪一镜里写上这几个字，提醒就没了；把本来拍到的改没了，又会提醒
        def edit(scene: str) -> dict:
            return client.put(f"/api/storyboards/{project['id']}/shots/2", data={"scene": scene, "motion": ""}).json()["storyboard"]

        fixed = edit("院子里，爷爷坐在门槛上抽旱烟，脚边是劈好的篾和起底、收口用的刀")
        assert fixed["script_check"]["named_missing"] == [] and "坐在门槛上抽旱烟" in fixed["shots"][1]["named"]

        by_hand = client.post("/api/storyboards", data={"brief": BASKET, "shots_text": "爷爷上山", "kind": "film", "named": json.dumps(NAMED)}).json()
        assert by_hand["storyboard"]["named"] == [] and by_hand["storyboard"]["script_check"]["named_missing"] == []
        for wrong in ("门头", '{"1": "门头"}'):
            assert client.post("/api/storyboards", data={**fields, "named": wrong}).status_code == 400


def test_more_shots_change_what_the_user_is_warned_about(tmp_path):
    """用户要 90 秒、没说几镜：点名的多就加镜头，总长平摊到每一镜，提醒的话跟着重算。"""
    named = [*NAMED[:6], "爷爷上山", "院子里", "傍晚"]  # 九样，要 6 镜
    cells = {name: BASKET.split(f"{label}：")[1].split("\n")[0] for name, label, _ in FIELDS["film"]}
    judged = answer("film", brief="爷爷编竹篮", style="realistic", use="other", duration_seconds=90)
    keys = {"siliconflow_api_key": "x", "bailian_api_key": "x", "bailian_workspace_id": "x", "anthropic_api_key": API_KEY}
    with TestClient(create_app(settings_for(tmp_path, **keys))) as client:
        client.app.state.intent_client, _ = fake_claude(staged(judged, {"named": named, **cells, "ask": ""}, "大纲编写员"))
        first = client.post("/api/intent", data={"text": "记录爷爷编竹篮", "rewrite": "later"}).json()
        assert first["route"]["shot_count"] == 4 and "按 4 个镜头" in first["route"]["adjustments"][0]
        request = first["rewrite_request"]
        written = client.post("/api/intent/rewrite", data={**request, "skills": json.dumps(request["skills"])}).json()
        assert (written["shot_count"], written["adjustments"]) == (6, [])  # 6 镜、每镜 15 秒，凑得上

        at_once = client.post("/api/intent", data={"text": "记录爷爷编竹篮", "rewrite": "now"}).json()["route"]
        assert (at_once["shot_count"], at_once["adjustments"], at_once["named"]) == (6, [], named)

        judged["shot_count"] = 3  # 用户自己说了几镜就听他的
        client.app.state.intent_client, _ = fake_claude(staged(judged, {"named": named, **cells, "ask": ""}, "大纲编写员"))
        at_once = client.post("/api/intent", data={"text": "记录爷爷编竹篮，三个镜头", "rewrite": "now"}).json()["route"]
        assert at_once["shot_count"] == 3 and "按 3 个镜头" in at_once["adjustments"][0]


def test_things_the_user_listed_are_not_reported_as_shots_he_asked_for(tmp_path):
    """用户一样样点名、没提镜头，判断那一步也会读成「7 个镜头」。镜头数照用，但不能说成是他要求的。"""
    judged = answer("film", brief="爷爷编竹篮", style="realistic", use="other", shot_count=7)
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))) as client:
        client.app.state.intent_client, _ = fake_claude(staged(judged, {"named": []}, "大纲编写员"))

        def plan(text: str) -> dict:
            return client.post("/api/intent", data={"text": text, "rewrite": "later"}).json()

        listed = plan("记录爷爷编竹篮，砍竹、劈篾、刮青、起底、收口、挑去卖、抽旱烟")
        assert (listed["shots_said"], listed["route"]["shot_count"], listed["route"].get("adjustments")) == (False, 6, None)
        judged["shots_said"] = True  # 是不是他说的，由大模型来定
        asked = plan("记录爷爷编竹篮，七个镜头")
        assert asked["shots_said"] is True and "要求 7 个镜头" in asked["route"]["adjustments"][0]


# ---- 成绩能从仓库里的文件重算 ----

def test_the_reported_scores_can_be_counted_again_from_the_files():
    reported = json.loads((evaluate_outline.DOCS / "summary.json").read_text(encoding="utf-8"))
    counted = json.loads(json.dumps(evaluate_outline.summarize()))
    for name in ("current", "previous", "before", "versions", "script_duels", "named_line", "checker", "fresh"):
        assert counted[name] == reported[name], name
