"""先定主角有没有用：题怎么取，三遍怎么合成结论，两条路怎么比，公布的数对不对得上原始记录。不联网。"""

from __future__ import annotations

import json
from pathlib import Path

from app.benchmark.store import DOCS
from app.config import PROJECT_ROOT
from app.evaluation.records import read_json
from app.storyboard.planner import LIKE_THE_PORTRAIT, PORTRAIT
from scripts import compare_looks as looks
from scripts.compare_looks import SHOTS, TALL, WAYS, WIDE, left_to_do, load_stories, look_at_four, request_id_of, settle, summarize

ALL_FOUR = range(1, SHOTS + 1)


def said(differs: list[str] = (), seen: bool = True) -> dict:
    """裁判看一遍，对其中一镜说的。"""
    return {"seen": seen, "sees": "", "differs": list(differs), "why": ""}


def drawn(pose: list[bool] = (True, True, True), seconds: float = 10.0) -> dict:
    return {"status": "succeeded", "error": "", "seconds": seconds, "attempts": 1, "looks": [{"missing": "", "pose": done, "place": True, "size": True} for done in pose]}


NOT_DRAWN = {"status": "failed", "error": "没过审核", "seconds": 1.0, "attempts": 1}


def story(key: str, alone: list[list], portrait: list[list], /, **shots) -> dict:
    """alone、portrait 是四镜里每一镜三遍各说哪几样变了，None 是这一镜看不到主角；shots 可以把某条路的四张图换掉。"""
    def rounds(changes: list) -> list[dict]:
        return [{str(number): said(*([change[turn]] if change else [[], False])) for number, change in enumerate(changes, start=1)} for turn in range(3)]

    pictures = {way: shots.get(way, [drawn() for _ in ALL_FOUR]) for way in WAYS}
    return {"id": key, "photo": drawn(seconds=5.0), "same": {"alone": rounds(alone), "portrait": rounds(portrait)}, **pictures}


STEADY, SHIFTED, ONCE = [[], [], []], [["脸"], ["脸", "道具"], []], [["脸"], [], []]


# ---- 题 ----


def test_every_short_drama_of_the_frozen_paper_is_used_and_practice_is_kept_apart():
    paper = json.loads(Path(DOCS.parent / "outline" / "requests_fresh.json").read_text(encoding="utf-8"))
    stories = load_stories()

    assert [one["id"] for one in stories] == [request["id"] for request in paper if request["kind"] == "short_drama"]  # 全拿，不挑
    assert {one["id"]: one["size"] for one in stories if one["size"] != WIDE} == {"f-drama-4": TALL}  # 只有这一句说了竖屏
    assert all(one["outline"] and one["hero"] and one["named"] and one["script"] is None for one in stories)
    practice = load_stories(practice=True)
    assert {one["id"] for one in practice} == set(looks.PRACTICE) and all(len(one["script"]["shots"]) == SHOTS for one in practice)


# ---- 合成结论 ----


def test_a_shot_drifts_only_when_most_looks_name_a_change():
    row = story("a", [STEADY, SHIFTED, ONCE, STEADY], [STEADY] * 4)
    settled = settle(row, "alone", {})

    assert [shot["same"] for shot in settled] == [True, False, True, True]
    assert settled[1]["differs"] == ["脸"]  # 道具只有一遍说变了，不算
    assert settled[2]["differs"] == []


def test_a_picture_that_never_came_counts_as_not_done_and_is_not_blamed_for_drifting():
    row = story("a", [STEADY, SHIFTED, STEADY, STEADY], [STEADY] * 4, alone=[drawn(), NOT_DRAWN, drawn(pose=[True, False, False]), drawn()])
    settled = settle(row, "alone", {})

    assert settled[1] == {"seen": False, "same": False, "differs": [], "pose": False, "place": False, "size": False}
    assert [looks.did_it(shot) for shot in settled] == [True, False, False, True] and looks.drifted(settled) == 0


def test_what_was_seen_up_close_overrules_the_judge():
    row = story("a", [STEADY] * 4, [STEADY] * 4)
    checked = {"a/portrait/2": {"same": False, "differs": ["道具"], "why": "果子一颗变两颗"}, "a/portrait/3": {"pose": False, "why": "没躺平"}}

    settled = settle(row, "portrait", checked)
    assert (settled[1]["same"], settled[1]["differs"], settled[2]["pose"]) == (False, ["道具"], False) and "why" not in settled[1]
    assert all(shot["same"] and shot["pose"] for shot in settle(row, "alone", checked))  # 改判只算在那一条路上


# ---- 两条路怎么比 ----


def test_the_two_ways_are_compared_shot_by_shot_and_story_by_story():
    rows = [
        story("a", [STEADY, SHIFTED, SHIFTED, STEADY], [STEADY, STEADY, STEADY, SHIFTED]),
        story("b", [STEADY, SHIFTED, STEADY, STEADY], [STEADY, STEADY, SHIFTED, STEADY]),
        # 只剩一镜有图，谈不上一不一样：不进故事那一栏，出成的那一镜照样算
        story("c", [STEADY] * 4, [STEADY] * 4, alone=[NOT_DRAWN] * 3 + [drawn()], portrait=[NOT_DRAWN] * 3 + [drawn(pose=[False] * 3)]),
        story("d", [None, STEADY, STEADY, STEADY], [SHIFTED, STEADY, STEADY, STEADY]),  # 第 1 镜只有一边看得到主角，逐镜不比
    ]
    summary = summarize(rows, {})

    assert (summary["stories"], summary["stories_compared"], summary["shots"]) == (4, 3, 16)
    assert (summary["alone"]["seen"], summary["alone"]["same"], summary["portrait"]["same"]) == (12, 9, 10)
    assert summary["same_by_shot"] == {"portrait": ["a/2", "a/3", "b/2"], "alone": ["a/4", "b/3"], "luck": 1.0}
    assert summary["same_by_story"] == {"portrait": ["a"], "alone": ["d"], "luck": 1.0}  # b 两边各走样一镜，算平
    assert summary["did_it_by_shot"]["alone"] == ["c/4"] and summary["portrait"]["did_it"] == 12
    assert summary["alone"]["seconds"] == 10.0  # 没出成的不算进等了几秒


# ---- 断了重跑 ----


def test_a_rerun_asks_only_for_what_is_missing_and_never_pays_twice():
    stories = [{"id": "a"}, {"id": "b"}]
    assert left_to_do(stories, {}) == {"script": 2, "photo": 2, "alone": 8, "portrait": 8, "same": 4, "look": 16}
    done = {**story("a", [STEADY] * 4, [STEADY] * 4), "script": {}}
    assert left_to_do([{"id": "a"}], {"a": done}) == {}
    assert request_id_of("a", "alone", "1") == request_id_of("a", "alone", "1") != request_id_of("a", "alone", "2")


def test_the_judge_is_not_told_which_way_a_picture_came_from(monkeypatch):
    asked = []

    def judge(client, rules, content, schema):
        asked.append(content[1]["text"])
        return {"looks": [{"number": number, "seen": True, "sees": "灰猫"} for number in ALL_FOUR],
                "changes": [{"number": number, "differs": ["脸"] if number == 2 else [], "why": ""} for number in ALL_FOUR]}, {}

    monkeypatch.setattr(looks, "ask_judge", judge)
    monkeypatch.setattr(looks, "four_in_one", lambda folder, shots: {})
    script = {"shots": [{"scene": f"第 {number} 镜的画面"} for number in ALL_FOUR]}
    answer, _ = look_at_four(None, Path(), {"hero": "灰猫"}, script, [])

    assert answer["2"]["differs"] == ["脸"] and answer["1"]["differs"] == []
    assert "灰猫" in asked[0] and "第 4 镜的画面" in asked[0] and "定妆" not in asked[0]


# ---- 公布的数 ----


def test_the_published_numbers_can_be_recomputed_and_match_the_page():
    result, checked = read_json(looks.RESULT_PATH), read_json(looks.CHECKED_PATH)

    assert result["summary"] == summarize(result["rows"], checked) and result["judge_only"] == summarize(result["rows"], {})
    assert [row["id"] for row in result["rows"]] == [one["id"] for one in load_stories()]
    assert all(len(shot.get("looks", [0] * looks.LOOKS)) == looks.LOOKS for row in result["rows"] for way in WAYS for shot in row[way])
    assert result["prompts"] == {"portrait": PORTRAIT, "like_the_portrait": LIKE_THE_PORTRAIT}  # 提示词改了，这份成绩就不算数，要重考
    assert all(key.split("/")[1] in WAYS and entry["why"] for key, entry in checked.items())

    page = (PROJECT_ROOT / "app" / "web" / "storyboard.js").read_text(encoding="utf-8")
    alone, portrait = result["summary"]["alone"], result["summary"]["portrait"]
    assert f"{result['summary']['stories']} 个故事量过：{alone['seen']} 镜里主角对得上的，从 {alone['same']} 镜到 {portrait['same']} 镜" in page
