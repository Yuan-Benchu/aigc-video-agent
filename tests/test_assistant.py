"""助手怎么想、怎么用工具：前后文摆得对不对、稿子和手改看不看得到、没成怎么办、换一家接着办。不联网。"""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from app.assistant import turn
from app.assistant.minds import half_written
from app.assistant.prompt import system_prompt
from app.assistant.library import SkillLibrary
from app.assistant.tools import TOOLS
from app.assistant.turn import MAX_STEPS, PUT_AWAY, split_choices
from app.main import create_app
from app.storyboard.planner import image_prompt, video_prompt
from tests.fake_minds import Script, fake_gpt
from tests.test_conversations import Talk, client  # noqa: F401
from tests.test_intent import settings_for

LINE = {"who": "女儿", "text": "这房子朝南。", "manner": "赔着笑"}
SCRIPT = {
    "change_note": "初稿", "kind": "short_drama", "title": "买家", "logline": "女儿偷偷卖老房子，买家是她爸雇来的", "audience": "离家的年轻人",
    "seconds": 12, "aspect_ratio": "9:16", "style": "写实，暖光",
    "characters": [{"name": "女儿", "look": "三十岁，短发，灰大衣", "want": "把房子卖掉", "voice": "快"}, {"name": "小马", "look": "二十岁，西装大两号", "want": "别露馅", "voice": "结巴"}],
    "beats": [
        {"seconds": 5, "place": "老房子门口", "picture": "女儿推开掉漆的木门", "lines": [LINE], "sound": "门轴响"},
        {"seconds": 7, "place": "客厅", "picture": "小马攥着手心的小抄", "lines": [{"who": "小马", "text": "我全款。", "manner": "紧张"}], "sound": ""},
    ],
    "must_have": [],
}
SHOT = {"seconds": 6, "size": "中景", "camera": "机位齐胸，慢慢推近", "scene": "女儿站在掉漆的木门前，手搭着门把", "motion": "女儿推开门，侧身让出路",
        "in_frame": ["女儿"], "lines": [LINE], "sound": "门轴响", "link": "", "beats": [1]}
BOARD = {
    "change_note": "初稿", "script_id": "script-1", "kind": "short_drama", "title": "买家", "seconds": 12, "aspect_ratio": "9:16", "style": "写实，暖光",
    "characters": [{"name": one["name"], "look": one["look"]} for one in SCRIPT["characters"]],
    "shots": [SHOT, {**SHOT, "size": "近景", "scene": "小马低头看着手心，汗湿的小抄", "motion": "小马抬头，硬挤出笑", "in_frame": ["小马"],
                     "lines": SCRIPT["beats"][1]["lines"], "sound": "", "link": "顺着女儿的视线", "beats": [2]}],
    "must_have": [],
}


@pytest.fixture
def talk(client):  # noqa: F811
    return Talk(client)


def ask(talk: Talk, text: str, *steps, **fields) -> list[dict]:
    """说一句，助手照 steps 演。回这一轮新添的记录。"""
    before = talk.client.get(talk.root)
    drawn = len(before.json()["items"]) if before.status_code == 200 else 0
    talk.plays(*steps)
    talk.say(text, request_id=f"{drawn}-{text}", **fields)
    talk.listen()
    return talk.items()[drawn:]


def last_words(talk: Talk, back: int = 1) -> str:
    """它收到的最近一次提问里，用户那句话连同摆在一起的东西。"""
    for message in reversed(talk.script.asked[-back]["messages"]):
        if message["role"] == "user" and message["content"][0]["type"] != "tool_result":
            return message["content"][-1]["text"]
    raise AssertionError("没有用户的话")


# ---- 写稿：想一步、做一步、看结果 ----

def test_it_writes_checks_fixes_and_then_talks(talk):
    crowded = {**SCRIPT, "beats": [{**SCRIPT["beats"][0], "seconds": 1}, SCRIPT["beats"][1]]}
    items = ask(
        talk, "写个短剧",
        {"say": "我先写一稿。", "use": [("write_script", crowded)]},
        {"use": [("edit_paper", {"paper_id": "script-1", "change_note": "放宽第一格", "changes": [{"op": "replace", "row": 1, "value": {"seconds": 5}}]})]},
        {"say": "写好了。<choices>拆成分镜|结尾再狠一点</choices>"},
    )
    assert [item["type"] for item in items] == ["said", "note", "step", "step", "reply"]
    first, second = items[2]["paper"], items[3]["paper"]
    assert first["checks"] and second["version"] == 2 and second["id"] == "script-1" and not second["checks"]
    told = talk.script.asked[1]["messages"][-1]["content"][0]["content"][0]["text"]
    assert "第 1 版" in told and first["checks"][0] in told  # 核对出的毛病它看得到，才会自己去改
    assert items[4]["text"] == "写好了。" and items[4]["choices"] == ["拆成分镜", "结尾再狠一点"]
    assert items[4]["yuan"] > 0 and items[4]["model"] == "claude-opus-5-6"


def test_a_badly_filled_form_goes_back_with_the_reason(talk):
    items = ask(talk, "写", {"use": [("write_script", {"title": "买家"})]}, {"use": [("edit_paper", '{"paper_id": "script-1", "chan')]},
                {"use": [("nothing_like_this", {})]}, {"say": "算了。"})
    assert [item["ok"] for item in items if item["type"] == "step"] == [False, False, False]
    results = [message["content"][0] for message in talk.script.asked[-1]["messages"] if message["content"][0]["type"] == "tool_result"]
    assert all(result["is_error"] for result in results)
    said = [result["content"][0]["text"] for result in results]
    assert "还缺这几格" in said[0] and "读不出来" in said[1] and "没有 nothing_like_this" in said[2]


def test_it_cannot_think_in_circles_forever(talk):
    items = ask(talk, "写", *[{"use": [("open_page", {"page": "evaluate"})]}] * (MAX_STEPS + 5))
    assert items[-1]["type"] == "problem" and len(talk.script.asked) == MAX_STEPS


# ---- 前后文 ----

def test_every_turn_carries_the_papers_as_they_are_now(talk):
    ask(talk, "写个短剧", {"use": [("write_script", SCRIPT)]}, {"say": "写好了。"})
    paper = talk.client.get(f"{talk.root}/papers/script-1").json()["paper"]
    paper["content"]["beats"][1]["lines"][0]["text"] = "我、我全款！"
    talk.client.put(f"{talk.root}/papers/script-1", data={"content": json.dumps(paper["content"]), "base": 1})
    ask(talk, "第二格再好笑一点", {"say": "行。"}, quote=json.dumps({"paper": "script-1", "row": 2}))
    seen = last_words(talk)
    assert "我、我全款！" in seen and "<hand_edits>" in seen and "我全款。" in seen.split("<hand_edits>")[1]  # 改之前、改之后都说清楚
    assert "《买家》（script-1）第 2 格" in seen and seen.endswith("第二格再好笑一点")
    ask(talk, "谢了", {"say": "不客气。"})
    assert "<hand_edits>" not in last_words(talk)  # 说过一次就不再说，稿子的最新版里反正有


def test_what_was_said_before_is_still_there_in_order(talk):
    ask(talk, "以后不要旁白", {"say": "记住了。"})
    for number in range(12):  # 以前只带最近几轮，聊久了会忘
        ask(talk, f"第 {number} 句", {"say": f"第 {number} 答"})
    history = talk.script.asked[-1]["messages"]
    assert history[0]["content"][0]["text"] == "以后不要旁白" and len(history) == 25
    assert [message["role"] for message in history] == ["user", "assistant"] * 12 + ["user"]


def test_skill_cards_are_put_away_after_the_turn(client, tmp_path):  # noqa: F811
    card = tmp_path / "library" / "drama"
    card.mkdir(parents=True)
    (card / "SKILL.md").write_text("---\nname: drama\ndescription: 写短剧\n---\n# 短剧\n先写人想要什么。", encoding="utf-8")
    client.app.state.skills = SkillLibrary([tmp_path / "library"])
    talk = Talk(client)
    items = ask(talk, "写", {"use": [("read_skill", {"skill": "drama"})]}, {"say": "读完了。"})
    assert items[1]["label"] == "读技能：短剧" and items[1]["skill"] == {"id": "drama", "title": "短剧", "library": "library", "file": "SKILL.md"}
    assert "drama（短剧）：写短剧" in talk.script.asked[0]["system"][0]["text"]
    assert "先写人想要什么" in json.dumps(talk.script.asked[1]["messages"], ensure_ascii=False)
    ask(talk, "再说", {"say": "嗯。"})
    told = json.dumps(talk.script.asked[-1]["messages"], ensure_ascii=False)
    assert "先写人想要什么" not in told and PUT_AWAY in told


def test_the_unchanging_part_is_word_for_word_the_same(talk):
    """规矩和工具一个字都不能变，对方才记得住、才便宜；会变的都跟着用户的话走。"""
    ask(talk, "以后都竖屏", {"use": [("remember", {"text": "视频都用竖屏 9:16"})]}, {"say": "记下了。"})
    ask(talk, "写个短剧", {"use": [("write_script", SCRIPT)]}, {"say": "写好了。"})
    ask(talk, "谢了", {"say": "嗯。"})
    first, *others = talk.script.asked
    assert all((other["system"], other["tools"]) == (first["system"], first["tools"]) for other in others)
    assert "1. 视频都用竖屏 9:16" in last_words(talk)


def test_a_habit_is_remembered_in_the_next_conversation_and_can_be_forgotten(talk):
    items = ask(talk, "以后都竖屏", {"use": [("remember", {"text": "视频都用竖屏 9:16"})]}, {"say": "记下了。"})
    assert items[1]["remembered"] == "视频都用竖屏 9:16"
    other = Talk(talk.client, conversation_id="f" * 32)
    ask(other, "写个短剧", {"say": "好。"})
    assert "视频都用竖屏 9:16" in last_words(other)
    kept = talk.client.get("/api/assistant/memory").json()["items"]
    assert talk.client.delete(f"/api/assistant/memory/{kept[0]['id']}").json()["items"] == []
    assert talk.client.delete("/api/assistant/memory/99").status_code == 404


# ---- 出图、送进工坊 ----

def judged(kind: str) -> dict:
    """贴标签那一步的回话，和 test_intent.py 里一个样子。"""
    from tests.test_intent import answer

    return answer(kind, brief="一只猫坐在窗台上", style="anime")


def test_a_picture_is_only_planned_until_the_person_clicks(talk, monkeypatch):
    from app.assistant import tools

    monkeypatch.setattr(tools, "judge_automatically", lambda state, text, turns, attachments, corrected="": (
        {**tools_result(corrected), "brief": text}, None, ""))
    items = ask(talk, "画只猫", {"use": [("prepare_generation", {"kind": "image", "request": "一只猫坐在窗台上，动漫", "uses_picture": False, "start_now": False})]}, {"say": "点开始就出。"})
    plan = items[1]["plan"]
    assert plan["route"]["capability"] == "t2i" and plan["route"]["prompt"] == "一只猫坐在窗台上，动漫" and plan["start_now"] is False
    assert talk.client.get("/api/tasks").json()["tasks"] == []
    talk.client.post("/api/tasks", data={"model": "fake", "capability": "t2i", "prompt": "猫", "request_id": "t", "plan_id": plan["plan_id"]})
    talk.post("/submitted", plan_id=plan["plan_id"], message="已提交")
    until_done(talk, plan["plan_id"])
    assert talk.client.get(talk.root).json()["used"] == [plan["plan_id"]]
    ask(talk, "那张图画得怎么样", {"use": [("look_at_result", {"result_id": "r1"})]}, {"say": "挺好。"})
    asked = last_words(talk, 2)
    assert "r1 图片：出好了" in asked and "他照方案点了开始生成" in asked
    shown = talk.script.asked[-1]["messages"][-1]["content"][0]["content"]
    assert [part["type"] for part in shown] == ["text", "image"]  # 它真的看到了那张图


def tools_result(kind: str) -> dict:
    from app.intent.offline import judge_locally

    return {**judge_locally("一只猫", "rules", [], 0), "intent": kind, "method": "rules"}


def until_done(talk: Talk, plan_id: str) -> None:
    from tests.test_conversations import until

    until(lambda: any(task["plan_id"] == plan_id and task["status"] == "succeeded" for task in talk.client.get("/api/tasks").json()["tasks"]))


def test_a_storyboard_becomes_a_workshop_project(talk):
    ask(talk, "写", {"use": [("write_script", SCRIPT)]}, {"use": [("write_storyboard", BOARD)]}, {"say": "都好了。"})
    items = ask(talk, "开拍吧", {"use": [("open_workshop", {"paper_id": "storyboard-1"})]}, {"say": "送过去了。"})
    sent = items[1]["project"]
    project = talk.client.get(f"/api/storyboards/{sent['id']}").json()["storyboard"]
    assert (project["title"], project["kind"], sent["shots"]) == ("买家", "short_drama", 2) and project["brief"].startswith("片名") is False
    girl, boy = project["shots"]
    assert girl["speech"] == "女儿（赔着笑）：这房子朝南。\n声音：门轴响" and girl["seconds"] == 6
    assert "灰大衣" in girl["image_prompt"] and "西装大两号" not in girl["image_prompt"] and "西装大两号" in boy["image_prompt"]  # 不在场的人不画进来
    assert "这房子朝南" in girl["video_prompt"] and "没有配乐" in girl["video_prompt"]
    again = talk.client.post(f"{talk.root}/papers/storyboard-1/project").json()["project"]
    assert again["id"] == sent["id"]  # 同一版送两次还是那个项目
    assert talk.client.post(f"{talk.root}/papers/script-1/project").status_code == 400  # 剧本要先拆成分镜
    edited = talk.client.put(f"/api/storyboards/{sent['id']}/shots/1", data={"scene": "女儿", "motion": "推门", "speech": "女儿：请进。"}).json()["storyboard"]
    assert edited["shots"][0]["speech"] == "女儿：请进。" and edited["shots"][1]["speech"] == boy["speech"]


def test_the_record_keeps_the_assistants_own_draft_so_edits_can_be_measured(talk):
    ask(talk, "写", {"use": [("write_script", SCRIPT)]}, {"use": [("write_storyboard", BOARD)]}, {"say": "都好了。"})
    paper = talk.client.get(f"{talk.root}/papers/script-1").json()["paper"]
    paper["content"]["beats"][0]["picture"] = "女儿踹开木门"
    talk.client.put(f"{talk.root}/papers/script-1", data={"content": json.dumps(paper["content"]), "base": 1})
    sent = talk.client.post(f"{talk.root}/papers/storyboard-1/project").json()["project"]
    project = talk.client.get(f"/api/storyboards/{sent['id']}").json()["storyboard"]
    draft = talk.client.app.state.feedback_store.get_plan(project["plan_id"])["draft"]
    assert "推开掉漆的木门" in draft and "踹开木门" in project["brief"]


def test_it_never_writes_over_what_the_person_just_changed(talk):
    ask(talk, "写", {"use": [("write_script", SCRIPT)]}, {"say": "好了。"})

    def person_edits_meanwhile(_):
        paper = talk.client.get(f"{talk.root}/papers/script-1").json()["paper"]
        paper["content"]["title"] = "我起的名字"
        talk.client.put(f"{talk.root}/papers/script-1", data={"content": json.dumps(paper["content"]), "base": paper["revision"]})
        return {"use": [("write_script", {**SCRIPT, "paper_id": "script-1", "change_note": "重写"})]}

    edit = ("edit_paper", {"paper_id": "script-1", "change_note": "改调子", "changes": [{"op": "set", "value": {"style": "冷调"}}]})
    items = ask(talk, "重写一遍", person_edits_meanwhile, {"use": [("read_paper", {"paper_id": "script-1"})]}, {"use": [edit]}, {"say": "改法摆出来了，你点同意我就改。"})
    refused, read, asked = [item for item in items if item["type"] == "step"]
    assert not refused["ok"] and read["ok"] and asked["ok"] and "paper" not in asked
    assert "没有存" in json.dumps(talk.script.asked[-1]["messages"], ensure_ascii=False)

    path, proposal = f"{talk.root}/papers/script-1", asked["proposal"]
    now = talk.client.get(path).json()["paper"]
    assert (now["title"], now["content"]["style"], now["proposal"]) == ("我起的名字", SCRIPT["style"], proposal["id"])
    assert talk.client.get(f"{path}/proposals/{proposal['id']}").json()["paper"]["content"]["style"] == "冷调"
    agreed = talk.client.post(f"{path}/proposals/{proposal['id']}", data={"agreed": "true"}).json()["paper"]
    assert (agreed["title"], agreed["content"]["style"]) == ("我起的名字", "冷调")
    assert talk.client.post(f"{path}/proposals/{proposal['id']}", data={"agreed": "true"}).status_code == 409  # 连点两下不会改两次
    ask(talk, "谢了", {"say": "不客气。"})
    assert "同意了你对《我起的名字》的改法" in last_words(talk) and "locked=" in last_words(talk)


def hand_edit(talk, **cells):
    path = f"{talk.root}/papers/script-1"
    paper = talk.client.get(path).json()["paper"]
    assert talk.client.put(path, data={"content": json.dumps({**paper["content"], **cells}), "base": paper["revision"]}).status_code == 200


def test_it_cannot_get_around_the_lock_with_a_second_copy(talk):
    ask(talk, "写", {"use": [("write_script", SCRIPT)]}, {"say": "好了。"})
    hand_edit(talk, logline="我自己写的")
    items = ask(talk, "拆分镜吧", {"use": [("write_script", SCRIPT)]}, {"use": [("write_script", {**SCRIPT, "title": "第二集"})]}, {"say": "好。"})
    assert [item["ok"] for item in items if item["type"] == "step"] == [False, True]  # 同名的不许顶替，写下一集可以
    assert talk.client.get(f"{talk.root}/papers/script-1").json()["paper"]["content"]["logline"] == "我自己写的"


def test_a_storyboard_from_an_edited_script_uses_only_their_words(talk):
    ask(talk, "写", {"use": [("write_script", SCRIPT)]}, {"say": "好了。"})
    beats = json.loads(json.dumps(SCRIPT["beats"]))
    beats[1]["lines"][0]["text"] = "我、我全款！"
    hand_edit(talk, beats=beats)
    shots = json.loads(json.dumps(BOARD["shots"]))
    shots[1]["lines"][0]["text"] = "我、我全款！"
    extra = [shots[0], {**shots[1], "lines": [*shots[1]["lines"], {"who": "女儿", "text": "真的假的", "manner": ""}]}]
    items = ask(talk, "拆分镜", {"use": [("write_storyboard", BOARD)]}, {"use": [("write_storyboard", {**BOARD, "shots": extra})]},
                {"use": [("write_storyboard", {**BOARD, "shots": shots})]}, {"say": "好了。"})
    assert [item["ok"] for item in items if item["type"] == "step"] == [False, False, True]  # 照旧台词写的、多编一句的，都不收


def test_two_tabs_editing_the_same_version_cannot_lose_each_others_words(talk):
    ask(talk, "写", {"use": [("write_script", SCRIPT)]}, {"say": "好了。"})
    paper = talk.client.get(f"{talk.root}/papers/script-1").json()["paper"]

    def save(title: str, base: int):
        return talk.client.put(f"{talk.root}/papers/script-1", data={"content": json.dumps({**paper["content"], "title": title}), "base": base})

    both_saw = save("第一次改", paper["revision"]).json()["paper"]["revision"]  # 两个标签页拿到的都是这一份
    assert save("左边改的", both_saw).status_code == 200
    late = save("右边改的", both_saw)
    assert late.status_code == 409 and talk.client.get(f"{talk.root}/papers/script-1").json()["paper"]["title"] == "左边改的"


def test_sending_again_after_another_hand_edit_makes_a_new_project(talk):
    ask(talk, "写", {"use": [("write_storyboard", {**BOARD, "script_id": ""})]}, {"say": "好了。"})
    sent = []
    for scene in ("女儿站在门外", "女儿站在雨里"):
        paper = talk.client.get(f"{talk.root}/papers/storyboard-1").json()["paper"]
        paper["content"]["shots"][0]["scene"] = scene
        talk.client.put(f"{talk.root}/papers/storyboard-1", data={"content": json.dumps(paper["content"]), "base": paper["revision"]})
        sent.append(talk.client.post(f"{talk.root}/papers/storyboard-1/project").json()["project"]["id"])
    assert sent[0] != sent[1]
    assert talk.client.get(f"/api/storyboards/{sent[1]}").json()["storyboard"]["shots"][0]["scene"] == "女儿站在雨里"


def test_a_very_long_talk_stops_carrying_the_oldest_drafts(talk, monkeypatch):
    monkeypatch.setattr(turn, "OLD_DRAFT_CHARS", len(json.dumps(SCRIPT, ensure_ascii=False)) + 20)
    for number in range(4):
        ask(talk, f"第 {number} 份", {"use": [("write_script", {**SCRIPT, "title": f"片子{number}"})]}, {"say": "好了。"})
    ask(talk, "聊聊", {"say": "嗯。"})
    drafts = [block["input"] for message in talk.script.asked[-1]["messages"] if message["role"] == "assistant" for block in message["content"] if block["type"] == "tool_use"]
    assert ["beats" in draft for draft in drafts] == [False, False, False, True] and drafts[0] == {"title": "片子0", "change_note": "初稿"}


def test_a_line_that_drops_halfway_is_not_paid_for_again(talk):
    """写到一半断线：不重头再要一遍，换另一家接着办。"""
    half = {"use": [("write_script", SCRIPT)]}
    backup = Script({"say": "接着办完了。"})
    talk.client.app.state.gpt_client = fake_gpt(backup)
    items = ask(talk, "写", {**half, "cut": httpx2.ReadError("断了")})
    assert items[-1]["type"] == "reply" and "断了线" in items[-1]["aside"] and len(talk.script.asked) == 1
    dropped = Script({**half, "cut": httpx.RemoteProtocolError("断了")})
    talk.client.app.state.gpt_client = fake_gpt(dropped, retries=2)
    items = ask(talk, "再写", who="gpt")
    assert items[-1]["type"] == "problem" or items[-1]["type"] == "reply"
    assert len(dropped.asked) == 2  # 只有这一家时再给一次机会，不是接口那一层自己又重发两遍


def test_old_projects_prompt_the_same_as_before():
    shot = {"shot_size": "中景", "scene": "猫在窗台", "motion": "猫伸爪"}
    assert image_prompt({"subject": "灰猫", "style": "水彩"}, shot) == "中景，猫在窗台，灰猫，水彩" and video_prompt(shot) == "猫伸爪"
    assert "灰猫" in image_prompt({"subject": "灰猫", "style": ""}, {**shot, "in_frame": ["老鼠"]})  # 名字对不上，整段带上


# ---- 换一家、没接上 ----

def test_when_claude_does_not_answer_gpt_takes_over_the_same_turn(talk):
    backup = Script({"say": "接着说完了。"})
    talk.client.app.state.gpt_client = fake_gpt(backup)
    items = ask(talk, "写", {"use": [("write_script", SCRIPT)]}, 529)
    assert [item["type"] for item in items] == ["said", "step", "reply"]
    assert "Claude 接口报错（529）" in items[-1]["aside"] and "GPT" in items[-1]["aside"] and items[-1]["model"] == "gpt-6.2-sol"
    kinds = [item.get("type", "message") for item in backup.asked[0]["input"]]
    assert kinds == ["message", "function_call", "function_call_output"]  # 前一家已经写好的，它看得到，不再写一遍
    assert "第 1 版" in backup.asked[0]["input"][-1]["output"]


def test_gpt_can_do_the_whole_job_and_only_the_chosen_one_is_asked(talk):
    script = Script({"say": "先写。", "use": [("write_script", SCRIPT)]}, {"say": "好了。<choices>拆分镜|改改</choices>"})
    talk.client.app.state.gpt_client = fake_gpt(script)
    items = ask(talk, "写", who="gpt")
    assert [item["type"] for item in items] == ["said", "note", "step", "reply"] and items[-1]["choices"] == ["拆分镜", "改改"]
    assert talk.script.asked == [] and items[-1]["aside"] == ""
    assert items[2]["paper"]["title"] == "买家" and script.asked[1]["input"][1]["type"] == "message"  # 它自己上一步的原话原样带着


def test_without_any_key_it_says_what_to_do_and_still_guesses_a_picture(tmp_path):
    with TestClient(create_app(settings_for(tmp_path))) as opened:
        talk = Talk(opened)
        opened.app.state.intent_client = None
        items = ask(talk, "画一只橘猫")
        assert items[-1]["type"] == "reply" and ".env" in items[-1]["text"] and items[1]["plan"]["route"]["capability"] == "t2i"
        ask(talk, "再画一只狗")
        kept = [item for item in json.loads(talk.path.read_text(encoding="utf-8"))["items"] if item["type"] == "step"]
        assert len({item["_call"]["id"] for item in kept}) == 2 and all(item["_result"] for item in kept)  # 以后填上密钥，这些要能照原样交给大模型
        assert opened.get("/api/assistant").json() == {"minds": [], "libraries": []}


# ---- 小零件 ----

def test_half_a_script_can_already_be_shown():
    whole = json.dumps(SCRIPT, ensure_ascii=False)
    for end in range(0, len(whole), 7):
        half = half_written(whole[:end])
        assert isinstance(half, dict) and set(half) <= set(SCRIPT)
    assert half_written(whole) == SCRIPT and half_written("不是 JSON") == {}


@pytest.mark.parametrize(("text", "said", "choices"), [
    ("好了。\n<choices>甲|乙</choices>", "好了。", ["甲", "乙"]),
    ("好了。<choices>只有一个</choices>", "好了。", []),
    ("好了。<cho", "好了。", []),
    ("好了。<choices>甲|乙", "好了。", ["甲", "乙"]),
    ("3 < 5，对吧", "3 < 5，对吧", []),
])
def test_ready_made_answers_are_taken_out_of_the_words(text, said, choices):
    assert split_choices(text) == (said, choices)


def test_the_tool_list_is_what_the_interfaces_accept():
    names = [tool.name for tool in TOOLS]
    assert len(set(names)) == len(names)

    def walk(shape: dict) -> None:
        assert set(shape) <= {"type", "description", "enum", "items", "properties", "required", "additionalProperties"}
        assert set(shape.get("required", [])) <= set(shape.get("properties", {}))
        for inner in [*shape.get("properties", {}).values(), *([shape["items"]] if "items" in shape else [])]:
            walk(inner)

    for tool in TOOLS:
        walk(tool.shape)


def test_the_rules_never_mention_a_private_card_or_path():
    """仓库是公开的，技能卡是私有的：没接技能库时，规矩里不能露出任何一张卡的名字。"""
    bare = system_prompt(SkillLibrary([]))
    assert "没有接上技能库" in bare and ":/" not in bare and "jianji" not in bare


def test_settings_read_the_library_folders(monkeypatch, tmp_path):
    from app import config

    monkeypatch.setattr(config, "load_dotenv", lambda *_: None)
    monkeypatch.setenv("SKILL_DIRS", f"{tmp_path / '甲'}; {tmp_path / '乙'} ;")
    monkeypatch.setenv("SKILL_PINNED", "a;b")
    settings = config.load_settings()
    assert settings.skill_dirs == (tmp_path / "甲", tmp_path / "乙") and settings.skill_pinned == ("a", "b")
    assert replace(settings, skill_dirs=()).agent_model == "claude-opus-5-6"
