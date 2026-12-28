"""挑最好的一条：淘汰赛怎么排、两两比怎么算赢、特征表指到第几秒、及格线拦谁、投放数据怎么对账，和接口从头走到尾。

不联网：看图模型和认字程序都是假的，各按排好的剧本回话。
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.creative import ask, features, gate, judge, people, pick, ranking, results
from app.creative.ask import QUICK, SENIOR, Meter
from app.evaluation.media import Clip
from app.intent.claude import IntentError
from app.main import create_app
from tests.evaluation_helpers import FPS, box, clip_of, numbered_frames, scripted_engine
from tests.test_intent import API_KEY, claude_reply, fake_claude, settings_for

PERSON = {"who": "赶地铁的上班族", "cares": ["早上装的到下午还烫", "塞包里不漏", "单手能开"], "fears": ["漏一包"], "when": "换季"}
WAIT_SECONDS = 20.0


# ---- 排名次 ----

def strict_judge(strength: dict[str, int], calls: list):
    """假裁判：强的一定赢。calls 记下每一对，和拿不定时请不请贵的。"""
    def play(one: str, other: str, careful: bool) -> dict:
        calls.append((one, other, careful))
        winner = max((one, other), key=strength.get)
        return {"sides": [one, other], "asks": [], "winner": winner, "by": "quick"}
    return play


@pytest.mark.parametrize("count", range(2, 11))
def test_the_two_strongest_come_out_first_whatever_the_order(count):
    for seed in range(20):
        ids = [f"c{number}" for number in range(count)]
        strength = {side: number for number, side in enumerate(ids)}
        random.Random(seed).shuffle(ids)
        calls = []
        outcome = ranking.rank(ids, strict_judge(strength, calls))
        assert outcome["order"][:2] == [f"c{count - 1}", f"c{count - 2}"]
        assert sorted(outcome["order"]) == sorted(ids)
        assert len(calls) == len(outcome["matches"]) <= ranking.most_matches(count)


def test_ten_creatives_take_twelve_matches_not_forty_five():
    assert [ranking.most_matches(count) for count in (0, 1, 2, 4, 10)] == [0, 0, 1, 4, 12]


def test_only_the_road_to_first_place_may_call_the_dear_judge():
    calls = []
    ranking.rank(list("abcd"), strict_judge({"a": 4, "b": 3, "c": 2, "d": 1}, calls))
    assert [careful for *_, careful in calls] == [True, True, True, False]  # 半决赛两对、决赛一对，最后一对是争第二


def test_nothing_or_one_left_needs_no_match():
    assert ranking.rank([], None) == {"order": [], "matches": []}
    assert ranking.rank(["a"], None) == {"order": ["a"], "matches": []}


def tied(hits: dict[str, list[int]]) -> dict:
    return {"sides": list(hits), "asks": [{"better": "", "hits": hits, "why": "", "feature": "", "care": ""}], "winner": "", "by": "quick"}


def test_a_tie_goes_to_the_one_that_meets_more_cares_then_fewer_warnings_then_a_fixed_order():
    assert ranking.advance(tied({"a": [1], "b": [1, 2]}), {}) == "b"
    assert ranking.advance(tied({"a": [1], "b": [2]}), {"a": 1}) == "b"
    assert ranking.advance(tied({"a": [1], "b": [2]}), {}) == ranking.advance(tied({"b": [2], "a": [1]}), {}) == "a"


def test_reasons_come_from_the_matches_it_won_latest_first_and_never_repeat_a_care():
    def won(side: str, other: str, why: str, care: str) -> dict:
        asks = [{"better": side, "why": why, "feature": "演了", "care": care}, {"better": other, "why": "不该出现", "feature": "", "care": "别的"}]
        return {"sides": [side, other], "asks": asks, "winner": side, "advanced": side, "by": "senior"}

    matches = [won("a", "b", "先", "烫"), won("c", "d", "别人的", "漏"), won("a", "c", "后", "漏"), won("a", "e", "又一次", "漏")]
    assert [reason["why"] for reason in ranking.reasons("a", matches)] == ["又一次", "先"]
    assert ranking.reasons("b", matches) == []


# ---- 两两比 ----

TABLE = {
    "kind": "video", "seconds": 8.0, "cuts": [2.0], "pace": 4.0, "texts": [{"text": "横放也不漏", "at": 2.0}], "opening": "杯子横着放进包里",
    "hook": {"what": "杯口朝下晃", "at": 1.0}, "product": {"at": 0.0}, "points": [{"point": "不漏", "shown": True, "at": 2.0}, {"point": "保温", "shown": False, "at": 6.0}],
    "person": None, "tone": "干净", "call": None,
}
ONE, OTHER = judge.Entry("one", TABLE, b"one", 12), judge.Entry("other", TABLE, b"other", 12)


def judged_by(monkeypatch, script):
    """script(左边是谁, 右边是谁, 用的哪一档) → A、B 或 same。回每一次问的是哪一档。"""
    asked = []

    def reply(brains, instructions, parts, schema, meter, models) -> dict:
        first, second = (part for part in parts if isinstance(part, bytes))
        level = "quick" if models is QUICK else "senior"
        asked.append(level)
        better = script(first.decode(), second.decode(), level)
        return {"a_hits": [1, 9], "b_hits": [2], "feature": " 横放不漏 ", "care": 2, "why": "这群人怕漏，A 演了横放不漏。B 没演。", "better": better}

    monkeypatch.setattr(judge, "ask_with_pictures", reply)
    return asked


def test_it_only_wins_when_it_is_chosen_from_both_sides(monkeypatch):
    asked = judged_by(monkeypatch, lambda first, second, level: "A" if first == "other" else "B")
    match = judge.compare(PERSON, ONE, OTHER, [], Meter())
    assert match["winner"] == "other" and match["by"] == "quick" and asked == ["quick", "quick"]


def test_a_judge_that_always_likes_the_left_one_never_decides(monkeypatch):
    asked = judged_by(monkeypatch, lambda *_: "A")
    match = judge.compare(PERSON, ONE, OTHER, [], Meter())
    assert match["winner"] == "" and match["by"] == "senior" and asked == ["quick"] * 2 + ["senior"] * 2


def test_the_dear_judge_settles_what_the_cheap_one_cannot(monkeypatch):
    judged_by(monkeypatch, lambda first, second, level: "A" if level == "quick" or first == "one" else "B")
    assert judge.compare(PERSON, ONE, OTHER, [], Meter())["winner"] == "one"


def test_two_cheap_ties_or_a_match_for_second_place_do_not_call_the_dear_judge(monkeypatch):
    asked = judged_by(monkeypatch, lambda *_: "same")
    assert judge.compare(PERSON, ONE, OTHER, [], Meter())["winner"] == "" and asked == ["quick", "quick"]
    asked = judged_by(monkeypatch, lambda *_: "A")
    assert judge.compare(PERSON, ONE, OTHER, [], Meter(), careful=False)["winner"] == "" and asked == ["quick", "quick"]


def test_every_answer_names_the_care_and_speaks_to_the_client(monkeypatch):
    judged_by(monkeypatch, lambda first, second, level: "A" if first == "one" else "B")
    first = judge.compare(PERSON, ONE, OTHER, [], Meter())["asks"][0]
    assert first["hits"] == {"one": [1], "other": [2]}  # 清单里没有的第 9 号不算
    assert (first["feature"], first["care"]) == ("横放不漏", "塞包里不漏")
    assert first["why"] == "这群人怕漏，这条演了横放不漏。"  # 广告主没见过 A、B


def test_the_judge_sees_the_person_the_numbered_cares_and_both_tables(monkeypatch):
    seen = {}
    monkeypatch.setattr(judge, "ask_with_pictures", lambda brains, instructions, parts, *rest: seen.update(parts=parts) or {
        "a_hits": [], "b_hits": [], "feature": "", "care": 0, "why": "", "better": "same"})
    judge.compare(PERSON, ONE, OTHER, [], Meter())
    words = "\n".join(part for part in seen["parts"] if isinstance(part, str))
    assert "赶地铁的上班族" in words and "2. 塞包里不漏" in words and "- 漏一包" in words
    assert "8 秒，平均 4 秒一切" in words and "不漏，画面演出来了（第 2 秒）；保温，只写了字（第 6 秒）" in words
    assert seen["parts"].count(b"one") == seen["parts"].count(b"other") == 1


# ---- 先想人 ----

def test_people_are_cleaned_the_same_way_whoever_wrote_them():
    group = {**PERSON, "cares": [" 不漏 ", "", "  "], "fears": None, "when": " 换季 "}
    assert people.clean_people([group]) == [{"who": PERSON["who"], "cares": ["不漏"], "fears": [], "when": "换季"}]
    assert people.clean_people([{**PERSON, "who": " "}, {**PERSON, "cares": [""]}]) == []  # 没写是谁，或者没写在乎什么
    assert len(people.clean_people([PERSON] * 3)) == 2


def test_what_the_client_says_comes_first(monkeypatch):
    seen = {}
    monkeypatch.setattr(people, "ask_with_pictures", lambda brains, instructions, parts, *rest: seen.update(message=parts[0]) or {"product": "保温杯，不漏", "people": [PERSON]})
    said = people.think_of_people([], "保温杯，投给上班族", ["同一句", "同一句", "", "长" * 5000], Meter())
    assert said["product"] == "保温杯，投给上班族" and said["people"][0]["who"] == PERSON["who"]
    assert seen["message"].count("同一句") == 1 and len(seen["message"]) < 1500
    assert people.think_of_people([], " ", ["一句"], Meter())["product"] == "保温杯，不漏"


# ---- 问大模型 ----

def test_the_next_house_is_asked_when_the_first_fails_and_the_bill_is_kept_by_model(monkeypatch):
    def reply(brain, instructions, content, schema):
        if brain.id == "claude":
            raise IntentError("Claude 忙。")
        return {"model": brain.model, "content": content}, {"input_tokens": 1_000_000, "output_tokens": 0}

    monkeypatch.setattr(ask, "ask_json_usage", reply)
    house = lambda name: ask.Brain(name, name, "", None, "平时用的", None, None)
    meter = Meter()
    said = ask.ask_with_pictures([house("claude"), house("gemini"), house("gpt")], "", ["字", b"picture"], {}, meter, SENIOR)
    assert said["model"] == SENIOR["gpt"] and [part["type"] for part in said["content"]] == ["input_text", "input_image"]
    assert meter.calls == 1 and meter.usd == pytest.approx(1.0)
    with pytest.raises(IntentError, match="Claude 忙"):
        ask.ask_with_pictures([house("claude")], "", [], {}, meter, QUICK)
    with pytest.raises(IntentError, match="密钥"):
        ask.ask_with_pictures([], "", [], {}, meter, QUICK)


# ---- 拆素材 ----

def test_the_first_three_seconds_each_new_shot_and_the_end_are_all_looked_at():
    times = features.look_times(15.0, [5.0, 9.0])
    assert times[:4] == [0.0, 1.0, 2.0, 3.0] and times[-1] == 14.9 and len(times) == features.CELLS
    assert 5.2 in times and 9.2 in times and times == sorted(times)
    assert features.look_times(2.0, []) == [0.0, 0.5, 1.0, 1.9]  # 片子短，就不硬凑 12 格
    assert len(features.look_times(60.0, [float(at) for at in range(1, 60)])) == features.CELLS


def test_the_model_only_names_a_cell_and_the_program_turns_it_into_seconds(monkeypatch):
    said = {
        "opening": "杯子", "hook": "杯口朝下", "hook_frame": 2, "product_frame": 1, "person": "", "person_frame": 0, "tone": "干净", "call": "点我", "call_frame": 99,
        "points": [{"point": "不漏", "shown": True, "frame": 3}, {"point": " ", "shown": True, "frame": 1}],
        "broken": False, "broken_what": "", "changed": False, "changed_what": "",
    }
    monkeypatch.setattr(features, "ask_with_pictures", lambda *_: said)
    seen = features.look([], b"", [0.0, 1.0, 2.5], 8.0, Meter())
    assert seen["hook"] == {"what": "杯口朝下", "at": 1.0} and seen["product"] == {"at": 0.0} and seen["person"] is None
    assert seen["points"] == [{"point": "不漏", "shown": True, "at": 2.5}]
    assert seen["call"] == {"what": "点我", "at": None}  # 报了一个没有的格号，不替它编秒数
    assert features.look([], b"", [], None, Meter())["product"] == {"at": None}  # 图片没有第几秒
    assert features.look([], b"", [0.0], 8.0, Meter()) and "看得清" in features.describe({**TABLE, "product": {"at": None}})


def script_for(*lines: str | None):
    """每帧一行字，None 是没有字。回（片子，认字程序）。一帧占半秒。"""
    clip = clip_of(numbered_frames(len(lines)))
    slow = Clip(clip.frames, tuple(range(0, len(lines) * 12, 12)), FPS, len(lines) * 12, is_video=True)
    return slow, features.Reader(scripted_engine([[box(line)] if line else [] for line in lines]))


def test_words_are_listed_once_with_the_second_they_first_appear():
    clip, reader = script_for("横放", "横放也不漏", "横放也不漏", "单手就能开", "单手就能开", "晃", None)
    assert features.words_on_screen(clip, reader) == [{"text": "横放也不漏", "at": 0.5}, {"text": "单手就能开", "at": 1.5}]


def test_long_clips_are_read_twice_a_second_not_frame_by_frame():
    frames = tuple(numbered_frames(48))
    clip = Clip(frames, tuple(range(0, 48 * 6, 6)), FPS, 48 * 6, is_video=True)  # 12 秒
    thin = features.thinned(clip)
    assert len(thin.frames) == 25 and thin.duration_seconds == clip.duration_seconds and thin.time_of(24) == clip.time_of(47)


def test_the_sheet_is_wide_enough_and_never_too_large():
    frames = [np.zeros((1280, 720, 3), np.uint8)] * 12
    sheet = features.draw_sheet(frames, [float(at) for at in range(12)])
    assert max(sheet.shape) <= features.SHEET_SIDE + 12 * 40 and sheet.shape[1] > 700


# ---- 及格线 ----

@pytest.mark.parametrize("prompt, texts", [
    ("海报，大字写“买一送一”和“到手价9.9元”，写实", ["买一送一", "到手价9.9元"]),
    ("画面上写“甲乙”、“丙丁”、“甲乙”。", ["甲乙", "丙丁"]),
    ("大字写“手机一起充”。“机”字“木”字旁那一竖不能断，右边写着“几”", ["手机一起充"]),  # 讲笔画的，不是另一行字
    ("标题「秋日上新」，下方写“全场五折”", ["秋日上新", "全场五折"]),
    ("一个叫“小明”的男孩走过来，说“你好”", []),  # 名字和台词不是写在画面上的
    ("海报，大字写“开业大吉”，画面里不要写“买一送一”，也不要出现字幕“全场五折”", ["开业大吉"]),  # 说了不许有的，不能反过来当成该有
])
def test_the_words_asked_for_are_read_from_the_prompt(prompt, texts):
    assert gate.asked_texts(prompt) == texts


def blind_second_look(monkeypatch, copied: list[str] | None) -> None:
    monkeypatch.setattr(gate, "copy_texts", lambda brains, path, spent=None: copied)


def reasons_for(monkeypatch, lines: list[str | None], expected: list[str], copied: list[str] = (), which: int = 0) -> list[str]:
    clip, reader = script_for(*lines)
    blind_second_look(monkeypatch, list(copied))
    sheet = features.cv2.imencode(".jpg", clip.frames[0])[1].tobytes()
    return gate.wrong_texts(gate.suspects(clip, expected, reader), reader, sheet, [])[which]


def test_a_wrong_character_is_caught_with_the_second_it_starts(monkeypatch):
    lines = ["横放也不漏"] * 2 + ["单手就能升"] * 2
    assert reasons_for(monkeypatch, lines, ["横放也不漏", "单手就能开"]) == ["「单手就能开」第 1 秒写成了「单手就能升」"]


def test_the_next_caption_in_the_same_place_is_not_a_mistake(monkeypatch):
    """第二句写错了，对不上任何一句，又出在第一句待过的地方。第一句明明写对过，不能一起赖上。"""
    lines = ["横放也不漏"] * 2 + ["单手就能升"] * 2 + ["杯口干爽"] * 2
    assert len(reasons_for(monkeypatch, lines, ["横放也不漏", "单手就能开", "杯口干爽"])) == 1


def test_a_line_that_never_shows_up_is_a_reason_too_unless_the_second_look_finds_it(monkeypatch):
    assert reasons_for(monkeypatch, [None] * 4, ["横放也不漏"]) == ["「横放也不漏」没写出来"]
    assert reasons_for(monkeypatch, [None] * 4, ["横放也不漏"], ["横放也不漏"]) == []  # 很大的标题，认字程序常整行漏掉


def test_when_the_second_look_never_comes_back_nothing_is_thrown_out(monkeypatch):
    clip, reader = script_for(*["单手就能升"] * 4)
    blind_second_look(monkeypatch, None)
    sheet = features.cv2.imencode(".jpg", clip.frames[0])[1].tobytes()
    reasons, doubts = gate.wrong_texts(gate.suspects(clip, ["单手就能开"], reader), reader, sheet, [])
    assert reasons == [] and len(doubts) == 1 and gate.UNCHECKED in doubts[0]


def test_a_picture_is_checked_word_for_word(monkeypatch):
    clip, reader = clip_of(numbered_frames(1)), features.Reader(scripted_engine([[box("买一送二")]]))
    blind_second_look(monkeypatch, ["买一送二"])
    assert gate.wrong_texts(gate.suspects(clip, ["买一送一"], reader), reader, b"", []) == (["「买一送一」没写对"], [])
    assert gate.suspects(clip, ["买一送二"], reader) == gate.suspects(clip, [], reader) == []


def test_one_character_the_two_readers_disagree_on_is_left_for_a_person_to_look_at(monkeypatch):
    """看图模型会顺着意思把错字抄成对的。只听它的就放过了，只听认字程序的又会冤枉好图。"""
    lines, asked = ["贴着托糟刷"] * 4, ["贴着托槽刷"]
    assert reasons_for(monkeypatch, lines, asked, asked) == []
    assert reasons_for(monkeypatch, lines, asked, asked, which=1) == ["「贴着托槽刷」的「槽」像写成了「糟」"]
    assert reasons_for(monkeypatch, [None] * 4, asked, asked, which=1) == []


def test_it_is_only_broken_when_both_judges_say_so(monkeypatch):
    asked = []
    second = {"broken": True, "broken_what": "第 3 格杯子断开", "changed": False, "changed_what": ""}
    monkeypatch.setattr(gate, "ask_with_pictures", lambda *rest: asked.append(rest[-1]) or second)
    said = lambda **flaws: {"broken": False, "broken_what": "", "changed": False, "changed_what": "", **flaws}
    assert gate.confirmed_flaws(said(), b"", 8.0, 12, [], Meter()) == [] and asked == []
    assert gate.confirmed_flaws(said(broken=True), b"", 8.0, 12, [], Meter()) == ["画坏了：第 3 格杯子断开"] and asked == [SENIOR]
    assert gate.confirmed_flaws(said(changed=True), b"", 8.0, 12, [], Meter()) == []


def test_looks_off_is_a_warning_but_not_matching_the_given_picture_is_out(monkeypatch):
    checks = [{"metric": metric, "passed": False} for metric in ("temporal.brightness_jump_max", "quality.contrast", "consistency.first_frame_ssim")]
    monkeypatch.setattr(gate, "evaluate_media", lambda path, **rest: {"checks": checks})
    assert gate.measured(Path("a.mp4"), None, []) == (["和给模型的那张图对不上"], ["画质没过线", "前后稳定没过线"])
    monkeypatch.setattr(gate, "evaluate_media", lambda path, **rest: {"checks": checks[:2]})
    assert gate.measured(Path("a.mp4"), None, []) == ([], ["画质没过线", "前后稳定没过线"])


# ---- 投出去以后 ----

def won(winner: str, loser: str) -> dict:
    return {"sides": [loser, winner], "winner": winner}


def test_the_ranking_is_checked_against_real_clicks():
    numbers = {side: {"shown": 10_000, "clicks": clicks, "orders": 0} for side, clicks in (("a", 300), ("b", 200), ("c", 260))}
    check = results.reconcile(["a", "b", "c"], [won("a", "b"), won("b", "c"), {"sides": ["a", "c"], "winner": ""}], numbers)
    assert check["hit"] is None and check["best"] == "a" and check["status"] == "overlap"
    assert (check["pairs"], check["agreed"]) == (2, 1)  # 平的那一对不算；b 赢 c 那一对，点击率说反了
    assert check["rates"]["a"]["ctr"] == 0.03 and not check["clear"]
    assert results.reconcile(["b", "a", "c"], [], numbers)["hit"] is None


def test_a_first_place_that_was_not_launched_is_not_replaced():
    numbers = {"b": {"shown": 100_000, "clicks": 3000, "orders": 1}, "c": {"shown": 100_000, "clicks": 1000, "orders": 0}}
    check = results.reconcile(["a", "b", "c"], [won("a", "b")], numbers)
    assert check["ours"] == "a" and check["hit"] is None and not check["clear"] and check["pairs"] == 0
    assert check["status"] == "not_launched" and check["orders"]["hit"] is None
    assert results.track_record([check]) is None
    assert results.reconcile(["a", "b"], [], {"b": numbers["b"]}) is None


@pytest.mark.parametrize("row", [{"shown": 10, "clicks": 11}, {"shown": 10, "clicks": 1, "orders": 2}, {"shown": -1}, {"shown": "很多"}])
def test_numbers_that_cannot_be_are_turned_away(row):
    with pytest.raises(results.InvalidNumbers):
        results.clean_numbers({"a": row})


@pytest.mark.parametrize("clicks", [0, 30])
def test_tied_rates_are_not_wins_even_with_unequal_exposure(clicks):
    rows = {"a": {"shown": 100, "clicks": clicks, "orders": 0}, "b": {"shown": 200, "clicks": clicks * 2, "orders": 0}}
    check = results.reconcile(["a", "b"], [won("a", "b")], rows)
    assert check["best"] is None and check["status"] == "tie" and check["hit"] is None
    assert check["pairs"] == 0 and check["orders"]["status"] == "tie"
    assert results.track_record([check]) is None


def test_click_winner_can_lose_on_orders_and_unknown_orders_are_not_zero():
    rows = {"a": {"shown": 10000, "clicks": 500, "orders": 0}, "b": {"shown": 20000, "clicks": 400, "orders": 150}}
    check = results.reconcile(["a", "b", "c"], [], rows)
    assert check["hit"] and check["orders"]["hit"] is False and check["orders"]["best"] == "b"
    assert check["orders"]["rates"]["b"]["rate"] == 0.0075
    assert check["ranked"] == 3 and check["launched"] == 2
    rows["a"]["orders"] = None
    partial = results.reconcile(["a", "b"], [], rows)["orders"]
    assert partial["status"] == "missing" and partial["hit"] is None and "a" not in partial["rates"]
    assert results.track_record([partial, check["orders"]]) == {"rounds": 1, "hits": 0, "by_luck": 0.5}


@pytest.mark.parametrize("bad", [True, 1.9, "1.9", -1, None, ""])
def test_clicks_must_be_explicit_whole_numbers(bad):
    with pytest.raises(results.InvalidNumbers):
        results.clean_numbers({"a": {"shown": 12, "clicks": bad}})


def test_blank_numbers_mean_it_was_not_launched_and_rounds_add_up():
    assert results.clean_numbers({"a": {"shown": "", "clicks": ""}, "b": {"shown": "100", "clicks": "3", "orders": ""}}) == {"b": {"shown": 100, "clicks": 3, "orders": None}}
    assert results.track_record([]) is None
    assert results.track_record([{"hit": True, "by_luck": 0.5}, {"hit": False, "by_luck": 0.25}]) == {"rounds": 2, "hits": 1, "by_luck": 0.8}


# ---- 接口：从头走到尾 ----

def say(request) -> object:
    """假的 Claude：看它要什么格式就回什么。左右两条里，画面大的那张图赢。"""
    body = json.loads(request.content)
    wanted = body["output_config"]["format"]["schema"]["properties"]
    if "people" in wanted:
        return claude_reply({"product": "保温杯", "people": [PERSON]})
    if "opening" in wanted:
        return claude_reply({
            "opening": "杯子", "hook": "", "hook_frame": 0, "product_frame": 1, "points": [{"point": "不漏", "shown": True, "frame": 1}],
            "person": "", "person_frame": 0, "tone": "干净", "call": "", "call_frame": 0, "broken": False, "broken_what": "", "changed": False, "changed_what": ""})
    if "texts" in wanted:
        return claude_reply({"texts": ["写错了"]})
    left, right = (part["source"]["data"] for part in body["messages"][0]["content"] if part["type"] == "image")
    return claude_reply({"a_hits": [1], "b_hits": [2], "feature": "不漏", "care": 2, "why": "他怕漏，这条演了", "better": "same" if left == right else "A" if left > right else "B"})


@pytest.fixture
def platform(tmp_path: Path):
    app = create_app(settings_for(tmp_path, anthropic_api_key=API_KEY))
    with TestClient(app) as client:
        app.state.intent_client, seen = fake_claude(say)
        app.state.ocr_engine = lambda frame: [box("横放也不漏")]
        yield SimpleNamespace(client=client, state=app.state, seen=seen)


def make_tasks(platform, prompts: list[str]) -> list[str]:
    ids = []
    for number, prompt in enumerate(prompts):
        body = {"model": "fake", "capability": "t2i", "prompt": prompt, "request_id": f"creative-{number}", "seed": str(number)}
        ids.append(platform.client.post("/api/tasks", data=body).json()["task"]["id"])
    wait_until(lambda: all(platform.state.task_store.get(task_id).result_path for task_id in ids))
    return ids


def wait_until(done) -> None:
    deadline = time.time() + WAIT_SECONDS
    while not done():
        assert time.time() < deadline, "等太久了"
        time.sleep(0.05)


def finished(platform, pick_id: str) -> dict:
    found = {}

    def done() -> bool:
        found.update(next(one for one in platform.client.get("/api/creative").json()["picks"] if one["id"] == pick_id))
        return found["status"] != "running"

    wait_until(done)
    return found


def start(platform, ids: list[str], **fields) -> object:
    return platform.client.post("/api/creative", data={"task_ids": ",".join(ids), "product": "保温杯", "people": json.dumps([PERSON]), **fields})


def test_from_ticking_boxes_to_a_ranking_and_back_with_real_clicks(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二，画面上写“横放也不漏”", "杯子三，画面上写“单手就能开”"])
    thought = platform.client.post("/api/creative/people", data={"task_ids": ",".join(ids)}).json()
    assert thought["people"] == [PERSON] and thought["product"] == "保温杯" and thought["most_matches"] == 3

    started = start(platform, ids).json()["pick"]
    assert started["status"] == "running" and started["files"][ids[0]].startswith("/files/")
    record = finished(platform, started["id"])
    order = record["rankings"][0]["order"]
    assert record["status"] == "done" and sorted(order) == sorted(ids[:2])
    assert record["creatives"][ids[2]]["reasons"] == ["「单手就能开」没写对"]  # 淘汰的写明为什么，不上场
    assert record["rankings"][0]["reasons"][order[0]][0] == {"why": "他怕漏，这条演了", "feature": "不漏", "care": "塞包里不漏"}
    assert record["checks"] == [None] and record["calls"] == 6 and record["usd"] > 0  # 看 3 条，照抄一次写错的字，比 1 对问两次
    assert "compared" not in record

    numbers = {order[0]: {"shown": 9000, "clicks": 300, "orders": 5}, order[1]: {"shown": 9000, "clicks": 90, "orders": 1}, "别人的": {"shown": 1}}
    saved = platform.client.post(f"/api/creative/{record['id']}/numbers", data={"group": 0, "numbers": json.dumps(numbers)}).json()["pick"]
    assert saved["checks"][0]["hit"] and saved["checks"][0]["clear"] and "别人的" not in saved["numbers"]["0"]
    history = platform.client.get("/api/creative").json()
    assert history["track_record"] == {"rounds": 1, "hits": 1, "by_luck": 0.5}
    assert history["compared_groups"] == 1 and history["order_track_record"] is None
    assert saved["checks"][0]["orders"]["status"] == "overlap"
    assert platform.client.get(f"/api/creative/{record['id']}/looks/{ids[0]}.jpg").headers["content-type"] == "image/jpeg"


def test_a_person_can_overrule_the_gate_and_nothing_is_looked_at_twice(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二，画面上写“单手就能开”"])
    record = finished(platform, start(platform, ids).json()["pick"]["id"])
    assert record["rankings"][0] == {"order": [ids[0]], "matches": [], "reasons": {ids[0]: []}}
    asked = len(platform.seen)
    again = finished(platform, start(platform, ids, keep=ids[1]).json()["pick"]["id"])
    assert sorted(again["rankings"][0]["order"]) == sorted(ids) and again["creatives"][ids[1]]["reasons"]
    assert len(platform.seen) - asked == 2  # 只比了这一对，两条素材没有重看


def test_each_group_of_people_gets_its_own_ranking(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二"])
    record = finished(platform, start(platform, ids, people=json.dumps([PERSON, {**PERSON, "who": "给爸妈买杯子的人"}])).json()["pick"]["id"])
    assert len(record["rankings"]) == 2 and len(record["checks"]) == 2


def test_a_restart_halfway_is_told_and_can_be_started_again(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二"])
    record = finished(platform, start(platform, ids).json()["pick"]["id"])
    path = platform.state.creative_dir / f"{record['id']}.json"
    path.write_text(json.dumps({**{key: value for key, value in record.items() if key != "checks"}, "status": "running"}), encoding="utf-8")
    after = platform.client.get("/api/creative").json()["picks"][0]
    assert after["status"] == "failed" and "重启" in after["error"]


def slow(answer, seconds: float = 0.3):
    def reply(request):
        time.sleep(seconds)
        return answer(request)
    return reply


def test_clicking_twice_is_still_one_pick_and_one_bill(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二"])
    platform.state.intent_client, seen = fake_claude(slow(say))
    first, second = (start(platform, ids).json()["pick"]["id"] for _ in range(2))
    assert first == second and finished(platform, first)["status"] == "done"
    assert len(seen) == 4  # 看两条，比一对问两次
    assert start(platform, ids).json()["pick"]["id"] != first  # 挑完了再点，是要重新挑
    

def test_one_failure_waits_for_the_rest_and_starting_again_does_not_pay_twice(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二", "杯子三"])
    looked, compared = [], []

    def flaky(request):
        wanted = json.loads(request.content)["output_config"]["format"]["schema"]["properties"]
        kind = looked if "opening" in wanted else compared if "better" in wanted else []
        kind.append(1)
        if (kind is looked and len(looked) == 1) or (kind is compared and len(compared) == 4):
            return claude_reply("坏了")
        time.sleep(0.2 if kind is looked else 0)
        return say(request)

    platform.state.intent_client, _ = fake_claude(flaky)
    stopped = finished(platform, start(platform, ids).json()["pick"]["id"])
    assert stopped["status"] == "failed" and stopped["calls"] == 2 and stopped["usd"] > 0  # 另外两条照样看完、记了账、存下来
    again = finished(platform, start(platform, ids).json()["pick"]["id"])
    assert again["status"] == "failed" and len(looked) == 4  # 只补看出错的那一条。比到第二对又断了
    done = finished(platform, start(platform, ids).json()["pick"]["id"])
    assert done["status"] == "done" and len(looked) == 4 and len(done["rankings"][0]["order"]) == 3
    asks = sum(len(match["asks"]) for match in done["rankings"][0]["matches"])
    assert len(compared) <= asks + 2  # 比完的那一对没有重比；只多问了断在半路的那一对


def test_when_the_model_cannot_answer_the_page_is_told_why(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二"])
    platform.state.intent_client = None
    assert "密钥" in finished(platform, start(platform, ids).json()["pick"]["id"])["error"]
    assert platform.client.post("/api/creative/people", data={"task_ids": ",".join(ids)}).status_code == 502


def test_a_broken_file_is_out_but_does_not_stop_the_others(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二", "杯子三"])
    Path(platform.state.task_store.get(ids[1]).result_path).write_bytes(b"not a picture")
    record = finished(platform, start(platform, ids).json()["pick"]["id"])
    assert record["status"] == "done" and ids[1] not in record["rankings"][0]["order"] and "不是能认的图片" in record["creatives"][ids[1]]["reasons"][0]


def test_bad_requests_are_turned_away_before_anything_is_spent(platform):
    ids = make_tasks(platform, ["杯子一", "杯子二"])
    assert start(platform, ids[:1]).status_code == start(platform, [ids[0], ids[0]]).status_code == 400
    assert start(platform, [f"t{number}" for number in range(11)]).status_code == 400
    assert start(platform, [ids[0], "没有这条"]).status_code == 404
    for wrong in ("不是 JSON", "[1]", "[]", json.dumps([{**PERSON, "cares": []}])):
        assert start(platform, ids, people=wrong).status_code == 400
    assert platform.seen == []
    assert platform.client.post("/api/creative/abc/numbers", data={"numbers": "{}"}).status_code == 404
    record = finished(platform, start(platform, ids).json()["pick"]["id"])
    for bad in ({"group": 5, "numbers": "{}"}, {"group": 0, "numbers": "[]"}, {"group": 0, "numbers": json.dumps({ids[0]: {"shown": 1, "clicks": 2}})}):
        assert platform.client.post(f"/api/creative/{record['id']}/numbers", data=bad).status_code == 400
    assert platform.client.get(f"/api/creative/{record['id']}/looks/别的.jpg").status_code == 404


def test_what_a_person_typed_when_scoring_beats_the_prompt(platform):
    """评测时人填过该有的字，就照人填的查。"""
    ids = make_tasks(platform, ["杯子一，画面上写“单手就能开”", "杯子二"])
    platform.client.post(f"/api/tasks/{ids[0]}/evaluation", data={"expected_text": "横放也不漏"})
    record = finished(platform, start(platform, ids).json()["pick"]["id"])
    assert record["creatives"][ids[0]]["reasons"] == []


def test_the_page_has_the_button_the_card_and_the_script():
    page = (Path(pick.__file__).parent.parent / "web" / "index.html").read_text(encoding="utf-8")
    for piece in ('id="creative-start"', 'id="creative"', 'id="creative-bar"', 'src="creative.js"'):
        assert piece in page
    assert page.index('src="creative.js"') < page.index('src="form.js"')  # form.js 一跑就画任务卡片，卡片上的勾得先有
