"""改写提示词的对照：题是不是原话、考的是不是平台真在用的那套改写、分怎么算、发布的数能不能重算。不联网。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT
from app.evaluation.records import read_json
from app.intent.scenes import BY_ID as SCENE_BY_ID
from app.intent.skills import select_skills
from app.main import create_app
from scripts import compare_rewrites as pair
from tests.test_intent import API_KEY, answer, claude_reply, fake_claude, settings_for, staged

PAPERS = read_json(pair.QUESTIONS_PATH)
MODEL = "claude-opus-5-5"
POSTER = {"id": "p", "scene": "promo_poster", "expected_texts": ["全场八折"], "checklist": ["一", "二", "三", "四"], "must": [4], "said": ["八折", "红底"]}
PICTURE = {"id": "i", "scene": "other_image", "expected_texts": [], "checklist": ["一", "二", "三", "四"], "must": [], "said": ["猫"]}
JUDGED = answer("poster_image", brief="中秋海报，大字写“月满人团圆”", style="realistic", use="ecommerce", needs=["text"], aspect_ratio="3:4")


def seen(*answers: bool, texts=("全场八折",), broken: bool = False) -> dict:
    """看了三遍，说法都一样的一张图。"""
    return {"status": "succeeded", "quality": True, "rounds": [{"answers": list(answers), "broken": broken, "texts": list(texts)}] * 3}


NOT_MADE = {"status": "failed", "quality": False, "rounds": []}


# ---- 题 ----

def test_the_questions_are_the_users_own_words():
    blind = {row["id"]: row for row in read_json(PROJECT_ROOT / "docs" / "intent" / "blind.json")}
    first, dropped = {row["id"]: row for row in PAPERS["first"]["questions"]}, PAPERS["first"]["dropped"]
    assert first.keys() | dropped.keys() == {key for key, row in blind.items() if row["expected"] in pair.KINDS} and not first.keys() & dropped.keys()
    for key, row in first.items():
        assert row["text"] == blind[key]["text"] and blind[key]["expected"] in SCENE_BY_ID[row["scene"]].intents, key


def test_the_second_paper_is_new():
    """改写法看的是第一轮，报成绩用第二轮：两份题不能重样。"""
    texts = [row["text"] for name in pair.ROUNDS for row in PAPERS[name]["questions"]]
    assert len(set(texts)) == len(texts) == 30
    for row in (row for name in pair.ROUNDS for row in PAPERS[name]["questions"]):
        assert len(row["checklist"]) == 4 and all(1 <= number <= 4 for number in row["must"]) and row["said"], row["id"]
        assert bool(row["expected_texts"]) == ("poster_image" in SCENE_BY_ID[row["scene"]].intents), row["id"]


# ---- 几条路 ----

def test_the_rewrite_is_exactly_what_the_page_would_send(tmp_path):
    """考的得是平台真在用的那套改写：同一句话，页面上发给大模型的两段话，和这里发的一字不差。"""
    replies = staged(JUDGED, {"prompt": "一张中秋促销海报。"})
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY, openai_api_key=API_KEY))) as client:
        client.app.state.intent_client, on_page = fake_claude(replies)
        plan = client.post("/api/intent", data={"text": "做张中秋海报", "method": "claude"}).json()
    assert plan["route"]["model"]["id"] == pair.MODEL.name  # 只填了 OpenAI 的密钥，这个场景平台选的就是低档
    claude, here = fake_claude(replies)
    judged, _ = pair.judge_sentence(claude, MODEL, "做张中秋海报")
    written, _ = pair.rewrite_now(claude, MODEL, judged)
    assert [json.loads(request.content) for request in here] == [json.loads(request.content) for request in on_page] and len(here) == 2
    assert written == {"cards": [card["id"] for card in plan["skills"]], "prompt": plan["prompt"]}


def test_the_old_way_stays_frozen_when_the_rules_change():
    claude, asked = fake_claude(claude_reply({"prompt": "一张海报。"}))
    written, usage = pair.rewrite_before(claude, MODEL, JUDGED)
    body, frozen = json.loads(asked[0].content), read_json(pair.BEFORE_PATH)
    message = body["messages"][0]["content"]
    assert body["system"][0]["text"] == frozen["instructions"] and written["cards"][-1] == "model-gpt-image" and usage[0][0] == MODEL
    assert all(rule in message for key in written["cards"] for rule in frozen["cards"][key]["rules"]) and "不要花哨的艺术字" in message
    assert f"<model>{pair.MODEL.label}</model>" in message and JUDGED["brief"] in message


def test_a_request_that_needs_the_users_picture_is_not_drawn():
    claude, _ = fake_claude(claude_reply(answer("image", brief="换背景", style="realistic", use="other", uses_reference_image=True)))
    with pytest.raises(pair.IntentError):
        pair.judge_sentence(claude, MODEL, "把这张图的背景换掉")


# ---- 算分 ----

def test_what_counts_as_usable():
    def good(question: dict, picture: dict, **override) -> bool:
        return pair.settle(question, picture, override)["usable"]

    assert good(POSTER, seen(True, True, False, True))  # 四条对三条，七成五，够了
    assert not good(POSTER, seen(True, True, True, False))  # 也是三条，但错的是「必须对」的那条：编了没给的价格
    assert not good(POSTER, seen(True, True, True, True, texts=["全场八拆"])) and not good(POSTER, seen(True, True, True, True, broken=True))
    assert not good(POSTER, NOT_MADE)  # 没出成也算一张
    assert good(POSTER, seen(True, True, True, True, texts=["全场八拆"]), dimensions={"text": True})  # 放大看过的说了算
    # 用户没说不许有字，招牌上有字不算错；说了不要字的才算
    assert good(PICTURE, seen(True, True, True, True, texts=["老茶馆"]))
    assert not good({**PICTURE, "no_text": True}, seen(True, True, True, True, texts=["圣诞快乐"]))


def test_a_win_has_to_survive_swapping_sides():
    def result(*winners: str, plain: dict = seen(), now: dict = seen(), **override) -> str:
        return pair.duel_result({"plain": plain, "now": now, "duels": {"now:plain": [{"winner": name} for name in winners]}}, "now:plain", override)

    assert result("now", "now") == "good" and result("plain", "plain") == "bad"
    assert result("now", "plain") == result("now", "") == result("", "") == "same"
    assert result(plain=NOT_MADE) == "good" and result(now=NOT_MADE) == "bad" and result(plain=NOT_MADE, now=NOT_MADE) == "same"
    assert result("plain", "plain", result="good") == "good"  # 裁判把题看错了，以改判的为准


def test_only_words_that_are_really_in_the_rewrite_count_as_kept():
    judge, _ = fake_claude(claude_reply({"quotes": ["写着“全场八折”", "大红色的底"]}, model=pair.JUDGE))
    assert pair.find_said(judge, POSTER, "米色的底，写着“全场八折”。")[0] == ["写着“全场八折”", ""]
    judge, _ = fake_claude(claude_reply({"quotes": []}, model=pair.JUDGE))  # 裁判少答了，按没找到算
    assert pair.find_said(judge, POSTER, "米色的底")[0] == ["", ""]


def test_words_to_be_written_are_checked_letter_by_letter():
    """要写哪几个字，不靠裁判抄对：稿子里一字不差有就算在，差一个字就是丢了。别的几样还得裁判指得出原文。"""
    seat = "写“座位：A区08排12号”"
    assert pair.still_there(seat, "", "一张票，写着“座位：A区08排12号”。") and not pair.still_there(seat, "", "一张票，写着“座位：A区8排12号”。")
    assert pair.still_there("红底", "大红的底子", "大红的底子") and not pair.still_there("红底", "", "红底的海报")


def test_each_way_is_added_up_by_kind():
    def row(key: str, plain: dict, before: dict, winner: str, *quotes: str) -> dict:
        return {"id": key, "plain": plain, "before": before, "prompts": {"before": {"prompt": "一张海报"}},
                "duels": {"before:plain": [{"winner": winner}] * 2}, "said": {"before": list(quotes)}}

    bad, fine = seen(False, False, False, True), seen(True, True, True, True)
    rows = [row("p", bad, fine, "before", "八折", ""), row("i", fine, fine, "plain", "猫")]
    total = pair.summarize("first", rows, [POSTER, PICTURE], {"i/before:plain": {"result": "same"}, "x/plain": {}})
    assert total["total"] == 2 and total["usable"] == {"plain": 1, "before": 2} and total["not_usable"] == {"plain": ["p"], "before": []}
    assert total["duels"] == {"before:plain": {"good": 1, "same": 1, "bad": 0, "gsb": 0.5, "luck": 1.0}}
    assert total["kinds"]["poster_image"]["usable"] == {"plain": 0, "before": 1} and total["kinds"]["image"]["total"] == 1
    assert total["said"] == {"before": {"kept": 2, "total": 3, "lost": ["p：红底"]}} and total["changed"] == ["i/before:plain"]


def test_the_price_is_known_before_starting():
    first = [{"id": "a"}, {"id": "b"}]
    done = {"judged": {}, "plain": {}, "before": {}, "prompts": {"before": {}}, "duels": {"before:plain": []}, "said": {"before": []}}
    assert pair.left_to_do("first", first, {"a": done}) == ["judged", "shot", "shot", "duel", "prompt", "said"]
    assert pair.left_to_do("first", first, {"a": done, "b": done}) == []


# ---- 发布的数 ----

@pytest.mark.parametrize("name", list(pair.ROUNDS))
def test_the_published_numbers_can_be_recomputed_from_the_repository(name):
    result, checked, questions = read_json(pair.RESULT_PATH)[name], read_json(pair.CHECKED_PATH), pair.load_questions(name)
    assert result["questions"] == pair.fingerprint(questions)  # 出图以后题目没有改过
    assert pair.summarize(name, result["rows"], questions, checked) == result["summary"]
    ways, duels = pair.ROUNDS[name]
    for row in result["rows"]:
        assert row["text"] == next(question["text"] for question in questions if question["id"] == row["id"])
        assert len({row[way]["size"] for way in ways}) == 1, row["id"]  # 几条路同一个尺寸
        assert all(len(row[way]["rounds"]) == pair.LOOKS for way in ways if row[way]["status"] == "succeeded")
    usd = sum(pair.cost_usd(model, used) for model, used in result["tokens"].items())
    assert abs(usd - sum(value for key, value in result["usd"].items() if key != "images")) < 0.02


def test_the_exam_used_the_cards_the_platform_picks_now():
    """页面上报的是「现在的改写」：考的时候挑的那几张卡片，得和平台现在挑的一样。"""
    for row in read_json(pair.RESULT_PATH)["second"]["rows"]:
        judged = row["judged"]
        now = select_skills(judged["intent"], "t2i", judged["style"], judged["needs"], pair.MARKET_ID)
        assert [card.id for card in now] == row["prompts"]["now"]["cards"], row["id"]


def test_every_changed_verdict_belongs_to_a_question_and_says_why():
    known = {f"{row['id']}/{spot}" for name, spots in pair.ROUNDS.items() for row in PAPERS[name]["questions"] for spot in (*spots[0], *spots[1])}
    checked = read_json(pair.CHECKED_PATH)
    assert checked.keys() <= known and all(item["why"] and ("dimensions" in item) != ("result" in item) for item in checked.values())
    assert (pair.DOCS / "rewrite.jpg").stat().st_size <= 900_000
