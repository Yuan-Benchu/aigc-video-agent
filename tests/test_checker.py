"""点名的拍到了没有：拆完镜头另请一家照着原文核。漏了要说得出来，核不成不拖住人。不联网。"""

from __future__ import annotations

import json

import httpx2
import pytest
from fastapi.testclient import TestClient

from app.intent.claude import IntentError
from app.main import create_app
from app.storyboard import checker, planner
from app.storyboard.checker import QUICK_MODEL, find_filmed
from app.storyboard.planner import GPT_MODEL
from app.storyboard.script import check_script
from tests.test_gpt_intent import fake_gpt, gpt_reply
from tests.test_intent import API_KEY, claude_reply, fake_claude, settings_for
from tests.test_named import BASKET, NAMED, TO_SHOOT, numbered, shot

SENIOR = "claude-opus-5-5"
SHOTS = [
    shot("爷爷上山，砍下一根青竹", motion="扛起青竹往回走"),
    shot("院子里，把竹子劈成细长的篾条", motion="编出篮底"),
    shot("老人坐在门槛上", motion="慢慢抽旱烟，镜头拉远"),
]


def said(score: int, quote: str = "", number: int = 0, filmable: bool = True) -> dict:
    return {"filmable": filmable, "quote": quote, "shot": number, "score": score}


CLEAR = said(3, SHOTS[0]["scene"], 1)
NOWHERE = said(1, "编出篮底", 2)
THERE = said(2, "编出篮底", 2)


def which_look(body: dict) -> str:
    """是哪一遍：bare 只给清单和镜头，helped 多给了大纲，senior 是贵的那家。"""
    return "senior" if body["model"] == SENIOR else "helped" if "<outline>" in body["messages"][0]["content"] else "bare"


def checker_that_says(bare, helped=None, senior=None):
    """核对的人是假的。每一遍给一份 {点名的: 回答}，没写到的算明明白白拍到了；也可以给一个出错的回话。"""
    looks = {"bare": bare, "helped": bare if helped is None else helped, "senior": bare if senior is None else senior}

    def reply(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        look = looks[which_look(body)]
        if isinstance(look, Exception):
            raise look
        if isinstance(look, httpx2.Response):
            return look
        asked = [line.partition(". ") for line in asked_of(request).split("<asked>\n")[1].split("\n</asked>")[0].splitlines()]
        return claude_reply({number: look.get(item, CLEAR) for number, _, item in asked})

    return fake_claude(reply)


def asked_of(request: httpx2.Request) -> str:
    return json.loads(request.content)["messages"][0]["content"]


def looks_of(requests: list[httpx2.Request]) -> list[str]:
    return sorted(which_look(json.loads(request.content)) for request in requests)


def look_for(client, *asked: str) -> dict[str, list[int]]:
    return find_filmed(SHOTS, list(asked), BASKET, client=client, senior=SENIOR)[0]


# ---- 一样样找 ----

def test_what_is_written_word_for_word_needs_no_second_opinion():
    client, seen = checker_that_says({})
    assert find_filmed(SHOTS, ["青竹", "抽旱烟"], BASKET, client=client, senior=SENIOR) == ({"青竹": [1], "抽旱烟": [3]}, [])
    assert seen == []


def test_the_cheap_one_looks_twice_and_that_is_enough_when_both_find_it():
    client, seen = checker_that_says({"起底": THERE})
    found, calls = find_filmed(SHOTS, ["青竹", "起底"], BASKET, client=client, senior=SENIOR)
    assert found == {"青竹": [1], "起底": [2]} and looks_of(seen) == ["bare", "helped"]
    assert [(call["model"], call["usage"]["output_tokens"]) for call in calls] == [(QUICK_MODEL, 60)] * 2
    for request in seen:  # 不告诉它拆镜头的模型自己记了什么；字面上就写着的不拿去问；大纲只有一遍给
        assert "named" not in asked_of(request) and "1. 起底\n</asked>" in asked_of(request)
        assert (BASKET in asked_of(request)) is (which_look(json.loads(request.content)) == "helped")


@pytest.mark.parametrize(("bare", "helped", "senior", "shots"), [
    (NOWHERE, NOWHERE, NOWHERE, []), (NOWHERE, THERE, NOWHERE, []), (THERE, NOWHERE, NOWHERE, []),  # 贵的说没有，才算漏
    (NOWHERE, NOWHERE, THERE, [2]), (THERE, NOWHERE, THERE, [2]),
])
def test_when_a_cheap_look_cannot_find_it_the_senior_decides(bare, helped, senior, shots):
    client, seen = checker_that_says({"收口": bare}, {"收口": helped}, {"收口": senior})
    assert look_for(client, "收口", "起底")["收口"] == shots
    last = next(request for request in seen if which_look(json.loads(request.content)) == "senior")
    assert "1. 收口\n</asked>" in asked_of(last) and BASKET in asked_of(last)  # 只问拿不准的那几样


@pytest.mark.parametrize(("quote", "number", "shots"), [
    ("老人坐在门槛上", 3, [3]),
    ("老人坐在门槛上。慢慢抽旱烟", 3, [3]),  # 抄了两截，每一截都在
    ("老人，坐在门槛上", 3, [3]),  # 标点不算
    ("老人坐在门槛上", 1, [3]),  # 第几镜说错了，照原文找到的算
    ("爷爷把篾条收了口", 2, []),  # 原文里没有这句话：是它编的，或者抄的是清单
    ("老人坐在门槛上。爷爷把篾条收了口", 3, []),  # 有一截是编的也不行
    ("", 2, []), ("口", 2, []),
])
def test_the_quote_has_to_be_in_the_shots(quote, number, shots):
    client, _ = checker_that_says({"收口": said(3, quote, number)})
    assert look_for(client, "收口") == {"收口": shots}


def test_what_is_not_meant_to_be_filmed_gets_no_verdict():
    skip = said(0, filmable=False)
    client, seen = checker_that_says({"给小学生看": skip, "不出现外人": skip}, {"给小学生看": skip, "不出现外人": THERE})
    assert look_for(client, "给小学生看", "不出现外人") == {"不出现外人": [2]} and "senior" not in looks_of(seen)
    client, seen = checker_that_says({"给小学生看": NOWHERE}, {"给小学生看": skip}, {"给小学生看": skip})
    assert look_for(client, "给小学生看") == {} and "senior" in looks_of(seen)


@pytest.mark.parametrize("trouble", [
    httpx2.Response(500, json={"error": {"message": "出错了"}}), httpx2.ReadTimeout("慢了"), claude_reply("没有一样漏的"),
    claude_reply({"1": {"score": 3}}), claude_reply({}),
])
@pytest.mark.parametrize("when", ["helped", "senior"])
def test_an_answer_that_cannot_be_used_is_an_error_not_a_verdict(trouble, when):
    client, _ = checker_that_says({"收口": NOWHERE}, **{when: trouble})  # 有一次没成，就不算核过
    with pytest.raises(IntentError):
        look_for(client, "收口")


# ---- 接进拆镜头 ----

FIRST = [shot("爷爷上山砍竹", [1, 2, 6]), shot("院子里，劈篾", [3, 4, 5])]  # 自己记着六样都拍了，其实后三样没写
SECOND = [shot("爷爷上山砍竹", [1, 2]), shot("院子里，劈篾、起底、收口，爷爷坐在门槛上抽旱烟", [3, 4, 5, 6])]
LOST = {item: said(0) for item in TO_SHOOT}


def split_with(claude, *scripts: list[dict]) -> tuple[dict, list]:
    gpt, asked = fake_gpt(lambda request: gpt_reply({"subject": "爷爷", "style": "写实", "shots": scripts[len(json.loads(request.content)["input"]) // 2]}))
    return planner.plan(BASKET, 2, gpt=gpt, claude=claude, claude_model=SENIOR, kind="film", named=NAMED), asked


def test_what_the_splitter_only_claims_to_film_is_found_out_and_asked_for_again():
    claude, looked = checker_that_says(LOST)
    plan, asked = split_with(claude, FIRST, SECOND)
    again = json.loads(asked[1].content)["input"][2]["content"]
    assert "用户点名的「起底」「收口」「坐在门槛上抽旱烟」没有镜头拍到" in again and "劈篾" not in again
    assert (plan["model"], plan["rounds"], plan["checked"], len(asked)) == (GPT_MODEL, 2, True, 2)
    assert plan["shots"][1]["named"] == ["爷爷", *TO_SHOOT[2:]] and check_script(numbered(plan["shots"]), "film", BASKET, plan["named"])["named_missing"] == []
    assert looks_of(looked) == ["bare", "helped", "senior"]  # 第二版字面上都写着了，不用再问
    # 几家价钱不一样，用量各记各的
    assert sorted(call["model"] for call in plan["check_calls"]) == [QUICK_MODEL, QUICK_MODEL, SENIOR] and plan["usage"]["output_tokens"] == 120


def test_what_is_still_missing_after_the_second_try_is_written_on_the_page():
    claude, looked = checker_that_says(LOST)
    plan, asked = split_with(claude, FIRST, FIRST)
    assert (len(asked), len(looked), len(plan["check_calls"])) == (2, 6, 6)  # 一共还是只补一次；核了两回，用量都记着
    assert [item["named"] for item in plan["shots"]] == [["爷爷", "上山砍竹"], ["劈篾"]]
    check = check_script(numbered(plan["shots"]), "film", BASKET, plan["named"], plan["checked"])
    assert check["words"] == ["你点名的「起底」「收口」「坐在门槛上抽旱烟」没有镜头拍到，在合适的那一镜里写上。"]


def test_marks_on_other_shots_stay_once_the_thing_is_found_somewhere():
    claude, _ = checker_that_says({item: THERE for item in TO_SHOOT})
    plan, _ = split_with(claude, [shot("爷爷站在院子里", [1, 4, 5]), shot("编出篮底", [2, 3, 6])])
    assert [item["named"] for item in plan["shots"]] == [["爷爷", "起底", "收口"], ["上山砍竹", "劈篾", "起底", "收口", "坐在门槛上抽旱烟"]]


def test_where_the_checker_has_no_opinion_the_splitters_own_marks_stand():
    claude, _ = checker_that_says({"坐在门槛上抽旱烟": said(0, filmable=False)})
    plan, asked = split_with(claude, [shot("爷爷上山砍竹", [1, 2, 6]), shot("劈篾、起底、收口", [3, 4, 5])])
    assert "坐在门槛上抽旱烟" in plan["shots"][0]["named"] and (plan["rounds"], len(asked)) == (1, 1)


@pytest.mark.parametrize("trouble", [httpx2.Response(429, json={"error": {"message": "太快了"}}), httpx2.ConnectError("断网")])
def test_when_nobody_can_check_it_goes_on_as_before(trouble):
    claude, looked = checker_that_says(trouble)
    plan, asked = split_with(claude, FIRST)
    assert (plan["model"], plan["rounds"], plan["checked"], len(asked)) == (GPT_MODEL, 1, False, 1)
    assert plan["shots"][0]["named"] == ["爷爷", "上山砍竹", "坐在门槛上抽旱烟"]  # 照它自己记的来

    looked.clear()
    plan, asked = split_with(claude, [shot("爷爷上山", [1, 2]), shot("院子里", [3])], SECOND)
    assert (plan["rounds"], plan["checked"]) == (2, False) and len(looked) <= 2  # 第一版就没核成，补要的那版不再等一回


def test_the_one_who_splits_never_checks_itself():
    broke, _ = fake_gpt(gpt_reply("不是 JSON"))
    client, seen = fake_claude(lambda request: claude_reply({"subject": "爷爷", "style": "写实", "shots": FIRST}))
    plan = planner.plan(BASKET, 2, gpt=broke, claude=client, claude_model=SENIOR, kind="film", named=NAMED)
    assert (plan["model"], plan["checked"], len(seen)) == (SENIOR, False, 1)
    unchecked, _ = split_with(None, FIRST)  # 没有 Claude 的密钥，和以前一样，页面上也不说核过
    said = check_script(numbered(unchecked["shots"]), "film", BASKET, unchecked["named"], unchecked["checked"])
    assert unchecked["checked"] is False and said["passed"] and "核过" not in "".join(said["words"])


# ---- 分镜页 ----

def test_the_page_says_it_was_checked_until_somebody_edits_a_shot(tmp_path):
    with TestClient(create_app(settings_for(tmp_path, siliconflow_api_key=API_KEY))) as client:
        state = client.app.state
        state.gpt_client, _ = fake_gpt(gpt_reply({"subject": "爷爷", "style": "写实", "shots": SECOND}))
        state.intent_client, _ = checker_that_says({})
        fields = {"brief": BASKET, "mode": "model", "shot_count": 2, "kind": "film", "named": json.dumps(NAMED)}
        project = client.post("/api/storyboards", data=fields).json()["storyboard"]
        assert project["script_check"]["passed"] and project["script_check"]["words"][-1] == "你点名的 6 样，另请一家模型对着镜头原文核过，没有漏的。"

        edited = client.put(f"/api/storyboards/{project['id']}/shots/1", data={"scene": "爷爷上山砍竹，天刚亮", "motion": ""}).json()["storyboard"]
        assert edited["script_check"]["passed"] and "核过" not in "".join(edited["script_check"]["words"])  # 改过的字没人看过


def test_waiting_is_capped():
    assert checker.WAIT_SECONDS <= 10
