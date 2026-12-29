"""稿子：交来的写歪了能理好、理不好的说得清；核对不冤枉人；改几处不串行；版本、手改和接口。不联网。"""

from __future__ import annotations

import copy
import json
import threading
from urllib.parse import unquote

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.assistant.paper_routes import router
from app.assistant.papers import (LockedPaper, 
    PaperError, PaperStore, StalePaper, apply_changes, check, clean, facts, to_markdown, to_project_plan, to_text, what_changed,
)
from app.storyboard.planner import image_prompt, video_prompt

ID = "0123456789abcdef0123456789abcdef"
OTHER = "f" * 32


def said(who: str, text: str, manner: str = "") -> dict:
    return {"who": who, "text": text, "manner": manner}


def script(**changes) -> dict:
    return clean("script", {
        "kind": "short_drama", "title": "送错门的蛋糕", "logline": "外卖员替一位奶奶过了生日。", "audience": "下班刷手机的人", "seconds": 20,
        "aspect_ratio": "9:16", "style": "写实暖调",
        "characters": [{"name": "小周", "look": "蓝色外卖工装", "want": "送完最后一单", "voice": "快"}, {"name": "罗奶奶", "look": "枣红毛衣"}],
        "beats": [
            {"seconds": 4, "place": "楼道", "picture": "小周抱着生日蛋糕冲上楼，脚下一绊", "lines": [said("小周", "别别别！", "压着嗓子")], "sound": "脚步声"},
            {"seconds": 8, "place": "门口", "picture": "门开了，罗奶奶愣在门里", "lines": [said("小周", "生日快乐！", "喘着气"), said("罗奶奶", "我没订呀。")]},
            {"seconds": 8, "place": "屋里", "picture": "两个人隔着烛光对坐", "lines": [said("旁白", "那副碗筷，三年没人动过。")]},
        ],
        "must_have": [{"said": "生日蛋糕", "rows": [1]}],
        **changes,
    })


def shot(scene: str, beats: list[int], **cells) -> dict:
    return {"seconds": 5, "size": "中景", "camera": "平视", "scene": scene, "motion": "他慢慢转身", "in_frame": ["小周"], "lines": [], "beats": beats, **cells}


def storyboard(**changes) -> dict:
    return clean("storyboard", {
        "script_id": "script-1", "kind": "short_drama", "title": "送错门的蛋糕", "seconds": 20, "aspect_ratio": "9:16", "style": "写实暖调",
        "characters": [{"name": "小周", "look": "蓝色外卖工装"}, {"name": "罗奶奶", "look": "枣红毛衣"}],
        "shots": [
            shot("昏黄楼道，小周抱着生日蛋糕跨上台阶", [1], size="全景", camera="低机位跟着他上升。", motion="小周快步冲上楼，脚下一绊",
                 lines=[said("小周", "别别别！")], sound="脚步声"),
            shot("门开了一半，罗奶奶站在暖光里", [2], in_frame=["小周", "罗奶奶"], lines=[said("小周", "生日快乐！", "喘着气"), said("罗奶奶", "我没订呀。")]),
            shot("木桌上两副碗筷，一副落了灰", [3], size="特写", in_frame=[], lines=[said("旁白", "那副碗筷，三年没人动过。")]),
            shot("烛光里两个人对坐", [3], in_frame=["小周", "罗奶奶"]),
        ],
        "must_have": [{"said": "生日蛋糕", "rows": [1]}],
        **changes,
    })


# ---- 交来的理成约定的样子 ----

def test_a_clean_paper_stays_the_same_when_cleaned_again():
    for paper_type, content in (("script", script()), ("storyboard", storyboard()), ("note", {"title": "大纲", "text": "一、开头"})):
        assert clean(paper_type, content) == content


def test_missing_cells_are_filled_and_extra_ones_dropped():
    content = clean("script", {"title": "空", "mood": "好", "beats": [{"picture": "下雨", "note": "多的"}]})
    assert content["beats"] == [{"seconds": 0, "place": "", "picture": "下雨", "lines": [], "sound": ""}]
    assert "mood" not in content and content["characters"] == [] and content["kind"] == ""


@pytest.mark.parametrize("written, seconds", [("7秒", 7), ("约 7.5 秒", 7.5), ("1分30秒", 90), ("1:30", 90), ("60s", 60), (7.0, 7), ("1分钟", 60), ("", 0)])
def test_seconds_written_as_words(written, seconds):
    assert clean("script", {"seconds": written, "beats": [{"picture": "下雨"}]})["seconds"] == seconds


@pytest.mark.parametrize("written", ["3-5秒", "很短", -3, True, float("nan"), float("inf"), [7]])
def test_seconds_nobody_can_tell_are_refused(written):
    with pytest.raises(PaperError, match=r"第 2 格的秒数（seconds）要写成一个数字"):
        clean("script", {"beats": [{"seconds": 3}, {"seconds": written}]})


def test_lines_written_as_one_string():
    beat = {"picture": "门开了", "lines": "小周（喘着气）：「生日快乐！」\n罗奶奶: 我没订呀。\n（无台词）"}
    assert clean("script", {"beats": [beat]})["beats"][0]["lines"] == [said("小周", "生日快乐！", "喘着气"), said("罗奶奶", "我没订呀。")]
    assert clean("script", {"beats": [{"picture": "空", "lines": "无"}]})["beats"][0]["lines"] == []
    assert clean("script", {"beats": [{"picture": "空", "lines": said("小周", "嗨")}]})["beats"][0]["lines"] == [said("小周", "嗨")]


@pytest.mark.parametrize("written", [
    {"小周": "蓝色工装", "罗奶奶": "枣红毛衣"},
    {"小周": {"look": "蓝色工装"}, "罗奶奶": {"look": "枣红毛衣"}},
    "小周：蓝色工装\n罗奶奶：枣红毛衣",
    ["小周：蓝色工装", "罗奶奶：枣红毛衣"],
    '[{"name": "小周", "look": "蓝色工装"}, {"name": "罗奶奶", "look": "枣红毛衣"}]',
])
def test_characters_written_other_ways(written):
    people = clean("storyboard", {"characters": written, "shots": [shot("楼道", [1])]})["characters"]
    assert people == [{"name": "小周", "look": "蓝色工装"}, {"name": "罗奶奶", "look": "枣红毛衣"}]


def test_storyboard_cells_written_other_ways():
    content = clean("storyboard", {
        "kind": "短剧", "aspect_ratio": "竖屏 9：16", "must_have": ["蛋糕"],
        "shots": [shot("楼道", "第 2-4 格", size="大特写", in_frame="小周、罗奶奶", sound=["脚步声", "敲门声"]), shot("门口", 3, size="全景推到近景")],
    })
    assert (content["kind"], content["aspect_ratio"], content["must_have"]) == ("short_drama", "9:16", [{"said": "蛋糕", "rows": []}])
    first, second = content["shots"]
    assert (first["beats"], first["size"], first["in_frame"], first["sound"]) == ([2, 3, 4], "特写", ["小周", "罗奶奶"], "脚步声；敲门声")
    assert (second["beats"], second["size"]) == ([3], "全景")


@pytest.mark.parametrize("raw, complaint", [
    ({"beats": []}, "至少要有一格"),
    ({"beats": "开头下雨"}, "写成列表"),
    ({"beats": [{"pic": "下雨"}]}, "第 1 格要写成一个对象"),
    ({"beats": [{"picture": "雨"}] * 81}, "最多 80 格"),
    ({"beats": [{"picture": "雨" * 1201}]}, "有 1201 个字，最多 1200 个"),
    ({"beats": [{"picture": "雨", "lines": [{"speaker": "小周", "line": "嗨"}]}]}, "第 1 项没有 text"),
    ({"beats": [{"picture": "雨"}], "characters": [{"name": "", "look": "高"}]}, "没写名字"),
    ({"beats": [{"picture": "雨"}], "kind": "综艺"}, "只能写 ad_video"),
    ({"beats": [{"picture": "雨"}], "aspect_ratio": "随便"}, "9:16"),
    ({"beats": [{"picture": "雨"}], "must_have": [{"said": "雨", "rows": "开头"}]}, "行号的列表"),
    ("一段话", "要写成一个对象"),
])
def test_what_cannot_be_understood_says_which_cell_and_how_to_write_it(raw, complaint):
    with pytest.raises(PaperError, match=complaint):
        clean("script", raw)


def test_other_limits_and_types():
    with pytest.raises(PaperError, match="最多 60 镜"):
        clean("storyboard", {"shots": [shot("楼道", [1])] * 61})
    with pytest.raises(PaperError, match="远景、全景"):
        clean("storyboard", {"shots": [shot("楼道", [1], size="斜着拍")]})
    with pytest.raises(PaperError, match="script-1"):
        clean("storyboard", {"script_id": "../x", "shots": [shot("楼道", [1])]})
    with pytest.raises(PaperError, match="最多 20000"):
        clean("note", {"text": "字" * 20001})
    with pytest.raises(PaperError, match="正文"):
        clean("note", {"title": "空的"})
    with pytest.raises(PaperError, match="没有「poem」这种稿子"):
        clean("poem", {})


# ---- 核对 ----

def test_good_papers_have_nothing_to_say():
    assert check("script", script()) == []
    assert check("storyboard", storyboard(), script()) == []
    assert check("note", {"title": "", "text": "字"}) == []


def test_facts_count_only_what_is_spoken():
    content = script(beats=[{"seconds": 2.5, "picture": "雨", "lines": [said("小周", "用 CloudFold，真好！"), said("字幕", "全场八折")]}])
    assert facts("script", content) == {"rows": 1, "seconds": 2.5, "spoken": 5}  # 英文一个词当两个字
    assert facts("note", {"title": "", "text": "字"}) == {"rows": 0, "seconds": 0.0, "spoken": 0}


def beats_with(lines: list[dict], seconds: float) -> dict:
    return script(seconds=0, beats=[{"seconds": seconds, "picture": "生日蛋糕", "lines": lines}])


def test_lines_that_do_not_fit_say_how_much_to_cut():
    lines = [said("小周", "一二三四五六七八九"), said("罗奶奶", "一二三四五六七八九")]  # 18 个字 4 秒，换一次人 0.8 秒
    assert check("script", beats_with(lines, 4.3)) == []
    assert check("script", beats_with(lines, 4)) == ["第 1 格台词念不完：18 个字，念完约 4.8 秒，只有 4 秒，删掉约 2 个字，或者加到 5 秒。"]


def test_only_one_long_sentence_is_too_long_not_several_short_ones():
    several = beats_with([said("小周", "今天下雨，我来晚了。蛋糕还好，你先收下。我还有一单，马上走。")], 9)
    assert not [word for word in check("script", several) if "太长" in word]
    single = beats_with([said("小周", "今天" * 13)], 9)
    assert "第 1 格小周这句太长，一口气 26 个字" in " ".join(check("script", single))


def test_total_seconds_off_by_a_tenth_and_at_least_three():
    assert check("script", script(seconds=22)) == []
    assert "各格加起来 20 秒，要的是 30 秒，少了 10 秒。" in check("script", script(seconds=30))


def test_a_slow_opening_only_matters_for_dramas_and_ads():
    beats = [{"seconds": 7, "picture": "生日蛋糕"}]
    assert "开头第 1 格有 7 秒" in check("script", script(seconds=7, beats=beats))[0]
    assert check("script", script(seconds=7, beats=beats, kind="film")) == []


def test_speakers_missing_from_the_characters():
    fine = [said(who, "嗨") for who in ("小周（画外音）", "奶奶", "小周、罗奶奶", "众人", "系统音", "门外的声音", "字幕")]
    assert check("script", beats_with(fine, 5)) == check("script", beats_with([], 5))
    assert "第 1 格说话的「老陈」不在人物表里：加进人物表，或者改成表里的名字。" in check("script", beats_with([said("老陈", "嗨")], 5))
    assert "第 1 格有台词没写是谁说的。" in check("script", beats_with([said("", "嗨")], 5))


def test_named_things_must_be_placed_and_written():
    words = check("script", script(must_have=[
        {"said": "猫", "rows": []}, {"said": "结尾打上“十斤包邮”", "rows": [2]}, {"said": "烟花", "rows": [9]}, {"said": "暴雨里跑回来", "rows": [2]},
    ]))
    assert len(words) == 3  # 换了个说法拍到的看不出来，不冤枉它；放进引号的才逐字对
    assert "「猫」没写放在哪一格" in words[0] and "「十斤包邮」写着放在第 2 格，那里没有这几个字" in words[1] and "一共只有 3 格" in words[2]


def test_empty_cells():
    assert "第 1 格的画面（picture）空着，写上看得见的东西。" in check("script", script(beats=[{"seconds": 3, "place": "楼道"}]))
    words = check("storyboard", storyboard(shots=[shot("", [1], motion="", seconds=0)]))
    assert any("（scene）空着" in word for word in words) and any("（motion）空着" in word for word in words) and "第 1 镜没写几秒。" in words


def test_storyboard_must_follow_the_script():
    shots = storyboard()["shots"]
    shots[1]["lines"][1]["text"] = "我没有订呀。"
    shots[0]["lines"], shots[2]["beats"], shots[3]["beats"] = [], [], [7]
    assert check("storyboard", storyboard(shots=shots), script()) == [
        "剧本第 3 格没有镜头拍，补一镜，或者在拍它的那一镜的 beats 里写上 3。",
        "第 4 镜说拍的是剧本第 7 格，剧本只有 3 格。",
        "剧本第 1 格小周的「别别别！」没有一镜说到，放进拍这一格的那一镜。",
        "剧本第 2 格罗奶奶的「我没订呀。」，第 2 镜写成了「我没有订呀。」，要一字不差。",
    ]


def test_a_line_split_over_two_shots_still_counts():
    shots = storyboard()["shots"]
    shots[2]["lines"], shots[3]["lines"] = [said("旁白", "那副碗筷——")], [said("小周", "嗯。"), said("旁白", "三年没人动过")]
    assert check("storyboard", storyboard(shots=shots), script()) == []


def test_repeated_pictures_same_sizes_strangers_and_odd_lengths():
    scenes = ["雨夜的街口，一个人撑着黑伞", "雨夜的街口，一个人撑着黑伞走", "桌上摆着一碗热面", "窗外的树在风里摇"]
    shots = [shot(scene, [], in_frame=["老陈", "奶奶", "路人甲"] if number == 2 else [], seconds=20 if number == 3 else 5) for number, scene in enumerate(scenes)]
    words = check("storyboard", storyboard(seconds=35, shots=shots, must_have=[]))
    assert len(words) == 5
    assert "第 4 镜 20 秒，多数生视频型号一次出 2 到 15 秒，拆成两镜。" in words
    assert any("第 1 镜和第 2 镜的画面差不多" in word for word in words)
    assert "第 1 到 4 镜连着都是中景，中间换一镜别的远近。" in words
    assert any("第 3 镜画面里的「老陈」不在角色表里" in word for word in words)
    assert any("第 3 镜画面里的「奶奶」不在角色表里" in word for word in words)  # 表里写的是罗奶奶，出图时按名字取不到她的长相


# ---- 只改几处 ----

def test_changes_use_the_row_numbers_from_before():
    content = script(must_have=[{"said": "生日蛋糕", "rows": [1]}, {"said": "碗筷", "rows": [2, 3]}])
    before = copy.deepcopy(content)
    after = apply_changes("script", content, [
        {"op": "insert", "after": 0, "value": {"seconds": "3秒", "picture": "暴雨里电动车打滑"}},
        {"op": "delete", "row": 2},
        {"op": "replace", "row": 3, "value": {"seconds": 6, "lines": "小周：我陪您。"}},
        {"op": "insert", "after": 3, "value": {"picture": "窗外雨停了"}},
        {"op": "set", "value": {"title": "蛋糕"}},
    ])
    assert content == before
    assert [beat["picture"] for beat in after["beats"]] == ["暴雨里电动车打滑", "小周抱着生日蛋糕冲上楼，脚下一绊", "两个人隔着烛光对坐", "窗外雨停了"]
    assert after["title"] == "蛋糕" and after["beats"][2]["place"] == "屋里"
    assert after["beats"][2]["seconds"] == 6 and after["beats"][2]["lines"] == [said("小周", "我陪您。")]
    assert after["must_have"] == [{"said": "生日蛋糕", "rows": [2]}, {"said": "碗筷", "rows": [3]}]


@pytest.mark.parametrize("changes, complaint", [
    ([], "一处改动都没有"),
    ([{"op": "swap"}], "op 只能是"),
    ([{"op": "replace", "row": 4, "value": {"seconds": 3}}], "1 到 3 之间"),
    ([{"op": "insert", "after": 4, "value": {"picture": "雨"}}], "0 到 3 之间"),
    ([{"op": "delete", "row": 2}, {"op": "replace", "row": 2, "value": {"seconds": 3}}], "不能又改又删"),
    ([{"op": "replace", "row": 2, "value": {"seconds": 3}}, {"op": "delete", "row": 2}], "不能又改又删"),
    ([{"op": "delete", "row": 2}, {"op": "delete", "row": 2}], "不能删两次"),
    ([{"op": "replace", "row": 2, "value": {"seconds": 3}}, {"op": "replace", "row": 2, "value": {"seconds": 4}}], "合成一处"),
    ([{"op": "replace", "row": 2, "value": {"second": 3}}], "不认识的 second"),
    ([{"op": "replace", "row": 2, "value": {"seconds": "很短"}}], "第 1 处改动（第 2 格）的秒数"),
    ([{"op": "replace", "row": 2}], "value 要写成一个对象"),
    ([{"op": "set", "value": {"beats": []}}], "不能换掉整个 beats"),
    ([{"op": "delete", "row": row} for row in (1, 2, 3)], "至少要有一格"),
])
def test_changes_that_cannot_be_made(changes, complaint):
    with pytest.raises(PaperError, match=complaint):
        apply_changes("script", script(), changes)


def test_a_note_is_changed_as_a_whole():
    note = {"title": "大纲", "text": "一"}
    assert apply_changes("note", note, [{"op": "set", "value": {"text": "二"}}]) == {"title": "大纲", "text": "二"}
    with pytest.raises(PaperError, match="没有分格"):
        apply_changes("note", note, [{"op": "delete", "row": 1}])


# ---- 转成文字 ----

def test_text_for_the_model_has_one_numbered_line_per_row():
    lines = to_text("script", script()).splitlines()
    assert "2. [8 秒 门口]｜画面：门开了，罗奶奶愣在门里｜台词：小周（喘着气）：「生日快乐！」 罗奶奶：「我没订呀。」" in lines
    line = next(line for line in to_text("storyboard", storyboard()).splitlines() if line.startswith("1. "))
    assert all(part in line for part in ("全景", "剧本第 1 格", "镜头：低机位", "怎么动：小周快步", "台词：小周", "声音：脚步声"))


def test_markdown_tables_survive_bars_and_line_breaks():
    content = script(beats=[{"seconds": 3, "picture": "左边|右边\n再往下"}])
    assert "左边\\|右边<br>再往下" in to_markdown({"type": "script", "content": content})
    assert to_markdown({"type": "note", "content": {"title": "大纲", "text": "一"}}) == "# 大纲\n\n一\n"


def test_what_changed_follows_rows_that_moved():
    before, after = script(), script()
    del after["beats"][1]
    after["beats"].insert(0, {"seconds": 3, "place": "街上", "picture": "暴雨", "lines": [], "sound": ""})
    after["beats"][2]["lines"][0]["text"] = "三年了。"
    after["characters"][0]["look"] = "黄色工装"
    assert what_changed("script", before, before) == ""
    assert what_changed("script", before, after) == (
        "小周的长相：『蓝色外卖工装』改成『黄色工装』；加了第 1 格『[3 秒 街上]｜画面：暴雨』；"
        "第 3 格台词：『旁白：「那副碗筷，三年没人动过。」』改成『旁白：「三年了。」』；删了原来的第 2 格"
    )


def test_what_changed_stays_short_and_shows_the_spot():
    before, after = script(), script()
    before["beats"][0]["picture"], after["beats"][0]["picture"] = "雨" * 300 + "停了", "雨" * 300 + "更大了"
    told = what_changed("script", before, after)
    assert "停了』" in told and "更大了』" in told and len(told) < 80
    rows = [{"seconds": 1, "place": "", "picture": f"第{number}张画", "lines": [], "sound": ""} for number in range(20)]
    longer = [{**row, "seconds": 2} for row in rows]
    told = what_changed("script", script(beats=rows), script(beats=longer))
    assert told.count("秒数") == 12 and told.endswith("；另有 8 处")
    assert what_changed("note", {"title": "", "text": "一\n二\n三"}, {"title": "", "text": "一\n二二\n三"}) == "正文第 2 行：『二』改成『二二』"


def test_plan_for_the_workshop():
    plan = to_project_plan(storyboard())
    first, second = plan["shots"][:2]
    assert plan["subject"] == "小周：蓝色外卖工装\n罗奶奶：枣红毛衣"
    assert (plan["named"], plan["checked"], plan["model"]) == (["生日蛋糕"], False, "创作助手")
    assert first["motion"] == "小周快步冲上楼，脚下一绊。镜头：低机位跟着他上升。"
    assert (first["seconds"], first["speech"], first["named"], second["named"]) == (5.0, "小周：别别别！\n声音：脚步声", ["生日蛋糕"], [])
    broken_look = to_project_plan(storyboard(characters=[{"name": "小周", "look": "蓝色工装\n戴头盔"}]))
    assert broken_look["subject"] == "小周：蓝色工装 戴头盔"
    assert second["speech"] == "小周（喘着气）：生日快乐！\n罗奶奶：我没订呀。"
    no_camera = to_project_plan(storyboard(shots=[shot("楼道", [1], camera="", motion="他转身")]))
    assert no_camera["shots"][0]["motion"] == "他转身"
    assert image_prompt(plan, first).startswith("全景，昏黄楼道") and "小周快步冲上楼，脚下一绊。镜头：低机位跟着他上升" in video_prompt(first)


# ---- 存 ----

@pytest.fixture
def store(tmp_path) -> PaperStore:
    return PaperStore(tmp_path / "papers")


def agree(store: PaperStore, paper_id: str, content: dict) -> dict:
    """用户改过的稿子，助手交改法，用户点了同意。"""
    proposal = store.propose(ID, paper_id, content, note="改", base=store.get(ID, paper_id)["revision"])
    return store.decide(ID, paper_id, proposal["id"], True)


def test_versions_grow_but_one_run_of_hand_edits_is_one_version(store):
    first = store.save(ID, "script", script(), by="agent", note="第一稿")
    assert (first["id"], first["version"], first["title"], first["checks"]) == ("script-1", 1, "送错门的蛋糕", [])
    for title in ("蛋", "蛋糕"):
        edited = store.save(ID, "script", script(title=title), by="user", paper_id="script-1")
    assert (edited["version"], edited["title"]) == (2, "蛋糕")
    assert store.save(ID, "script", script(title="蛋糕"), by="user", paper_id="script-1")["version"] == 2  # 一个字没变，不多记一版
    agree(store, "script-1", script(title="新的"))
    assert store.get(ID, "script-1", 1)["title"] == "送错门的蛋糕"
    back = store.restore(ID, "script-1", 1, "user")
    assert (back["version"], back["title"], back["versions"][-1]["by"], back["versions"][-1]["note"]) == (4, "送错门的蛋糕", "user", "换回第 1 版")


def test_each_kind_is_numbered_on_its_own_and_the_latest_comes_first(store, monkeypatch):
    clock = iter(range(100))
    monkeypatch.setattr("app.assistant.papers.time.time", lambda: next(clock))
    assert store.list(ID) == []
    ids = [store.save(ID, kind, content, by="agent")["id"] for kind, content in
           (("script", script()), ("script", script()), ("note", {"title": "大纲", "text": "一"}))]
    store.save(ID, "script", script(title="改过"), by="agent", paper_id="script-1")
    store.save(OTHER, "note", {"title": "别人的", "text": "一"}, by="agent")
    assert ids == ["script-1", "script-2", "note-1"]
    assert [paper["id"] for paper in store.list(ID)] == ["script-1", "note-1", "script-2"]
    assert "content" not in store.list(ID)[0]
    store.delete_all(ID)
    assert store.list(ID) == [] and len(store.list(OTHER)) == 1


def test_a_storyboard_is_checked_against_the_latest_script(store):
    store.save(ID, "script", script(), by="agent")
    assert store.save(ID, "storyboard", storyboard(), by="agent")["checks"] == []
    longer = [*script()["beats"], {"seconds": 4, "picture": "雨停了"}]
    store.save(ID, "script", script(beats=longer), by="user", paper_id="script-1")
    assert "剧本第 4 格没有镜头拍" in store.get(ID, "storyboard-1")["checks"][0]
    assert store.save(ID, "storyboard", storyboard(script_id="script-9"), by="agent")["checks"] == []  # 那份剧本不在，不对着查


def test_what_does_not_exist_or_is_not_ours(store):
    store.save(ID, "script", script(), by="agent")
    for conversation_id, paper_id, version in ((ID, "script-2", 0), (ID, "script-1", 2), (ID, "script-1", -1), (ID, "../x", 0), ("..", "script-1", 0)):
        with pytest.raises(KeyError):
            store.get(conversation_id, paper_id, version)
    with pytest.raises(PaperError, match="不是这一种稿子"):
        store.save(ID, "note", {"text": "一"}, by="agent", paper_id="script-1")


def test_hand_edits_on_an_old_version_are_not_saved(store):
    store.save(ID, "script", script(), by="agent")
    assert store.save_by_hand(ID, "script-1", script(title="我改的"), base=1)["version"] == 2
    assert store.save_by_hand(ID, "script-1", script(title="接着改"), base=2)["version"] == 2
    agree(store, "script-1", script(title="助手改的"))
    with pytest.raises(StalePaper):
        store.save_by_hand(ID, "script-1", script(title="还照着旧的"), base=2)
    assert store.get(ID, "script-1")["title"] == "助手改的"


def test_what_the_person_edited_is_locked_until_they_agree(store):
    store.save(ID, "script", script(), by="agent")
    assert not store.get(ID, "script-1")["locked"]
    store.save_by_hand(ID, "script-1", script(title="我改的"), base=1)
    for _ in range(2):  # 同意过一次，下一次照样要问
        now = store.get(ID, "script-1")
        with pytest.raises(LockedPaper):
            store.save(ID, "script", script(title="助手乱改"), by="agent", paper_id="script-1")
        proposal = store.propose(ID, "script-1", script(title=now["title"] + "！"), note="加感叹号", base=now["revision"])
        assert proposal["changes"] == [f"片名：『{now['title']}』改成『{now['title']}！』"]
        assert store.proposed(ID, "script-1", proposal["id"])["title"] == now["title"] + "！"
        assert store.get(ID, "script-1")["title"] == now["title"]  # 没点之前，稿子一个字没动
        after = store.decide(ID, "script-1", proposal["id"], True)
        assert after["title"] == now["title"] + "！" and after["locked"]


def test_a_refused_or_outdated_change_never_lands(store):
    store.save(ID, "script", script(title="我写的"), by="user")
    first = store.propose(ID, "script-1", script(title="一"), note="", base=1)
    second = store.propose(ID, "script-1", script(title="二"), note="", base=1)
    with pytest.raises(StalePaper):  # 换了新的改法，旧的那个按钮就不算数
        store.decide(ID, "script-1", first["id"], True)
    assert store.decide(ID, "script-1", second["id"], False)["title"] == "我写的"
    third = store.propose(ID, "script-1", script(title="三"), note="", base=1)
    store.save_by_hand(ID, "script-1", script(title="我又改了"), base=1)
    with pytest.raises(StalePaper):
        store.decide(ID, "script-1", third["id"], True)
    assert store.get(ID, "script-1")["title"] == "我又改了"


def test_papers_saved_at_the_same_time_do_not_overwrite_each_other(store):
    threads = [threading.Thread(target=store.save, args=(ID, "note", {"title": str(number), "text": "一"}), kwargs={"by": "agent"}) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert {paper["title"] for paper in store.list(ID)} == {str(number) for number in range(8)}


# ---- 接口 ----

@pytest.fixture
def client(store) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.papers = store
    store.save(ID, "script", script(title="蛋糕/第一集?"), by="agent")
    return TestClient(app)


ROOT = f"/api/conversations/{ID}/papers"


def test_page_reads_edits_and_restores(client):
    assert [paper["id"] for paper in client.get(ROOT).json()["papers"]] == ["script-1"]
    paper = client.get(f"{ROOT}/script-1").json()["paper"]
    content = {**paper["content"], "title": "我改的"}
    edited = client.put(f"{ROOT}/script-1", data={"content": json.dumps(content), "base": paper["version"]}).json()["paper"]
    assert (edited["version"], edited["versions"][-1]["by"], edited["title"]) == (2, "user", "我改的")
    late = client.put(f"{ROOT}/script-1", data={"content": json.dumps(content), "base": 1})
    assert (late.status_code, late.json()["detail"]) == (409, "这份稿子刚被改过，先看最新的")
    assert client.post(f"{ROOT}/script-1/restore", data={"version": 1}).json()["paper"]["version"] == 3
    assert client.get(f"{ROOT}/script-1", params={"version": 2}).json()["paper"]["title"] == "我改的"


def test_download_is_named_after_the_title(client):
    answer = client.get(f"{ROOT}/script-1/download")
    assert unquote(answer.headers["content-disposition"]) == "attachment; filename*=UTF-8''蛋糕 第一集.md"
    assert answer.text.startswith("# 蛋糕/第一集?") and "text/markdown" in answer.headers["content-type"]


def test_page_mistakes_are_explained(client):
    assert client.get(f"{ROOT}/script-9").status_code == 404
    assert client.get("/api/conversations/nope/papers").status_code == 404
    assert client.post(f"{ROOT}/script-1/restore", data={"version": 9}).status_code == 404
    assert client.put(f"{ROOT}/script-1", data={"content": "{", "base": 1}).status_code == 400
    refused = client.put(f"{ROOT}/script-1", data={"content": '{"beats": []}', "base": 1})
    assert refused.status_code == 400 and "至少要有一格" in refused.json()["detail"]
