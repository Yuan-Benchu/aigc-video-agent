"""批量考「让它自己改到对」的脚本：清单怎么挑，三种看法怎么比，几条路怎么跑，钱怎么拦，成绩怎么算。不联网。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from app import main
from app.agent import routes
from app.agent.second_look import READERS
from app.intent import brains
from app.providers.catalog import ModelListing
from app.tasks.models import Capability, Task, TaskStatus
from app.tasks.store import TaskStore
from scripts import run_repair_batch as batch
from tests.test_intent import API_KEY, claude_reply, fake_claude, settings_for
from tests.test_repair import CLEARER, PROMPT, RIGHT, WORDS, Painter, decide, reader

WRONG_PAGE, RIGHT_PAGE = ["夏日清凉节", "全场五拆"], WORDS
PRACTICED = next(iter(batch.PRACTICE))


def row(name: str, *, at: float = 1.0, model: str = "kolors", looks=WRONG_PAGE, prompt: str = PROMPT, expected=WORDS) -> dict:
    return {"id": name, "task_id": name, "source": "old", "model": model, "prompt": prompt, "expected": expected, "at": at, "looks": [looks] * 3}


# ---- 清单和尺子 ----

def test_only_pictures_that_were_asked_for_the_words_and_got_them_wrong_are_on_the_list():
    rows = batch.screen([
        row("later", at=3.0), row("first", at=2.0), row("other model", model="wan"), row("cat", prompt="一只橘猫"),
        row(PRACTICED, at=0.1),  # 照着它改过提示词的，也不能把后面没见过的挤掉
        row("right after all", at=0.5, looks=RIGHT_PAGE),  # 最早的一张其实写对了：不能让它把后面真写错的挤掉
    ])
    assert {item["id"]: item["why"] for item in rows if item["why"]} == {
        "later": "和前面一张同一句提示词、同一个型号", "cat": "提示词里没要求写这些字", "right after all": "用尺子判，字都写对了",
        PRACTICED: "看着它改过提示词，算练习题",
    }


def test_a_word_counts_when_most_of_the_three_looks_agree():
    assert batch.spelled([RIGHT_PAGE, WRONG_PAGE, RIGHT_PAGE], WORDS) and not batch.spelled([RIGHT_PAGE, WRONG_PAGE, WRONG_PAGE], WORDS)
    # 每一处各自过半就行，不要求同一遍里全对
    assert batch.spelled([["夏日清凉节", "全场五拆"], ["夏日青凉节", "全场五折"], RIGHT_PAGE], WORDS)


def test_a_pair_of_eyes_can_be_wrong_in_two_ways():
    seen = [{"right": True, "one": False, "two": True}, {"right": True, "one": True, "two": True}, {"right": False, "one": False, "two": True}]
    assert batch.score_eyes(seen) == {"pictures": 3, "right": 2, "one": {"wronged": 1, "let_through": 0}, "two": {"wronged": 0, "let_through": 1}}


def test_the_eye_exam_has_its_own_questions_with_answers_marked_beforehand():
    questions = json.loads(batch.QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert len({question["task_id"] for question in questions}) == len(questions) == 24
    assert {question["right"] for question in questions} == {True, False} and all(question["why"] and question["expected"] for question in questions)


# ---- 几条路 ----

@pytest.fixture
def bench(tmp_path, monkeypatch):
    """一台没联网的机器：手上有一张写错字的旧图，几个假型号，成绩单是真的，GPT Image 2 低档写字考过 6 张全对。
    大模型先说换成它，还不对就换个说法。"""
    settings = settings_for(tmp_path, anthropic_api_key=API_KEY)
    old, low = Painter("old"), Painter(batch.RULE_MODEL, 0.04, cost_note="每张 0.04 元")
    monkeypatch.setattr(brains, "ask", brains.ask)  # 脚本会改这两处，考完要还原
    monkeypatch.setattr(brains, "ask_gpt", brains.ask_gpt)
    state = SimpleNamespace(settings=settings, low=low, page=["夏日清凉节"], copies=[WRONG_PAGE], asked=[], told=[])

    def answer(request):
        asked = json.loads(request.content)
        state.asked.append(asked["model"])
        if asked["model"] == batch.JUDGE:
            return claude_reply({"texts": RIGHT_PAGE})
        if asked["model"] in READERS.values():
            return claude_reply({"texts": state.copies.pop(0) if len(state.copies) > 1 else state.copies[0]})
        state.told.append(asked["messages"][0]["content"])
        again = '<attempt number="2"' in state.told[-1]
        return claude_reply(decide("rewrite", CLEARER) if again else decide("switch_model", model=batch.RULE_MODEL))

    monkeypatch.setattr(main, "build_client", lambda *_: fake_claude(answer)[0])
    monkeypatch.setattr(routes, "build_rapidocr_engine", lambda: reader([state.page], []))  # 认字程序总是漏掉第二行
    monkeypatch.setattr(main, "build_model_listings", lambda *_: [ModelListing(old), ModelListing(low), ModelListing(Painter("dear", 0.5))])
    picture = tmp_path / "old.png"
    Image.new("RGB", (96, 96), (90, 140, 200)).save(picture)
    task = Task(
        "wood", "wood", Capability.TEXT_TO_IMAGE, PROMPT, 1, True, {"image_size": "1024x1024"}, None, "old", TaskStatus.SUCCEEDED,
        None, str(picture), None, None, 1, 1.0, 1.0, 1.0,
    )
    store = TaskStore(settings.database_path)
    store.insert(task)
    store.update(task.id, result_path=task.result_path)
    store.close()
    batch.save_batch(settings, {"eyes": {}, "found": [{**row("木牌/old", model="old"), "task_id": task.id, "why": ""}], "runs": {}})
    state.runs = lambda: batch.load_batch(settings)["runs"]["木牌/old"]
    return state


def test_each_way_runs_once_and_a_restart_does_not_pay_again(bench):
    # 第二双眼睛：原图和第一张新图抄出来是错的，第二张抄出来是对的。两种小环各看这么一遍
    bench.copies = [WRONG_PAGE, WRONG_PAGE, RIGHT_PAGE] * 2
    ways = ["rule", "loop", "first"]
    batch.run_all(bench.settings, 9, ways)
    runs = bench.runs()
    assert list(runs) == ways and [request.prompt for request in bench.low.requests] == [PROMPT, PROMPT, CLEARER, PROMPT, CLEARER]
    assert runs["rule"]["calls"] == [] and [step["yuan"] for step in batch.made(runs["rule"])] == [0.04]
    for way, decided_by, calls in (
        ("loop", ["brain", "brain"], [True, False, True, False, True]),  # 看、想、看、想、看
        ("first", ["rule", "brain"], [True, True, False, True]),  # 第一步不想。前一条路刚用这个型号写错过，也不能影响它
    ):
        assert (runs[way]["ending"], [step["by"] for step in batch.made(runs[way])]) == ("passed", decided_by)
        assert [call["model"] in READERS.values() for call in runs[way]["calls"]] == calls
        assert all(call["usage"]["input_tokens"] == 900 for call in runs[way]["calls"])

    asked = len(bench.asked)
    batch.run_all(bench.settings, 9, ways)
    assert len(bench.asked) == asked and len(bench.low.requests) == 5


@pytest.mark.parametrize("page, says", [
    (["夏日清凉节"], {"one": False, "two": True, "picky": True}),  # 漏读一行：冤枉，抄对了就洗清
    (["夏日清凉节", "全场五拆"], {"one": False, "two": True, "picky": False}),  # 读成了别的字
])
def test_the_three_ways_of_looking_share_one_copy(bench, page, says):
    bench.page, bench.copies = page, [RIGHT_PAGE, WRONG_PAGE]
    with batch.platform(bench.settings, ["wood"]) as client:
        seen = batch.three_looks(client, "wood", WORDS)
        assert {eyes: seen[eyes] for eyes in batch.EYES} == says and (seen["heard"], seen["copied"]) == ("、".join(page), RIGHT_PAGE)
        assert bench.asked == [READERS["claude"]]  # 三种看法只抄一遍，比的才是同一份抄写
        assert batch.three_looks(client, "wood", WORDS, seen["copied"]) == seen and len(bench.asked) == 1  # 以前抄过的不再抄


def test_the_loop_can_be_shown_only_some_models(bench, monkeypatch):
    monkeypatch.setattr(routes, "_choices", routes._choices)  # 脚本会把它包一层，考完要还原
    batch.run_all(bench.settings, 9, ["loop"], [batch.RULE_MODEL])
    assert "- dear" not in bench.told[0] and f"- {batch.RULE_MODEL}" in bench.told[0]
    assert bench.runs()["loop"]["show"] == [batch.RULE_MODEL]


def test_it_stops_before_the_budget_can_be_exceeded(bench):
    with pytest.raises(SystemExit, match="停在"):
        batch.run_all(bench.settings, 1.03, ["rule", "loop"])  # 规矩那一张之后剩 0.99 元，小环一次最多可能花 1 元
    assert list(bench.runs()) == ["rule"]


def test_from_the_runs_to_the_published_table(bench, monkeypatch, tmp_path):
    """裁判都说写对了；规矩那张放大看，其实有个字写坏了：以放大看到的为准，对照图上还要多一列放大的字。
    两种小环都是一步就改对的，只有上一版问过大模型。"""
    for name in ("RESULT_PATH", "SHEET_PATH", "CHECKED_PATH"):
        monkeypatch.setattr(batch, name, tmp_path / name)
    monkeypatch.setattr(batch, "build_client", main.build_client)
    bench.copies = [WRONG_PAGE, RIGHT_PAGE] * 2
    batch.run_all(bench.settings, 9, ["rule", "loop", "first"])
    batch.review(bench.settings)
    task_id = bench.runs()["rule"]["steps"][0]["task_id"]
    batch.write_json(batch.CHECKED_PATH, {task_id: {"id": "rule", "right": False, "why": "「折」少一点", "zoom": [0, 0, 40, 40]}})
    data = batch.load_batch(bench.settings)
    batch.save_batch(bench.settings, {**data, "eyes": {name: {"set": name, "right": True, "one": False, "two": True, "picky": True} for name in ("practice", "exam")}})
    batch.publish(bench.settings)

    told = json.loads(batch.RESULT_PATH.read_text(encoding="utf-8"))
    assert {arm: (line["rescued"], line["asked"]) for arm, line in told["summary"].items()} == {"rule": (0, 0), "loop": (1, 1), "first": (1, 0)}
    assert [item["only"] for item in told["versus"]] == [  # 最早那一版没跑，就不比
        {"loop": ["木牌/old"], "rule": []}, {"first": ["木牌/old"], "rule": []}, {"first": [], "loop": []},
    ]
    assert told["eyes"]["exam"]["one"] == {"wronged": 1, "let_through": 0} and told["eyes"]["drawn"]["right"] == 2
    assert told["pictures"][0]["arms"]["rule"]["steps"][0]["checked"] == "「折」少一点"
    assert told["spent"]["drawing_yuan"] == 0.12 and told["spent"]["judge_usd"] > 0
    with Image.open(batch.SHEET_PATH) as sheet:
        assert sheet.size == (6 * 300, 4 * 330) and sheet.getpixel((450, 495)) != (255, 255, 255)  # 第二列第二格：放大的字


# ---- 成绩 ----

def run_of(right: bool, *models: str, ending: str = "passed", action: str = "switch_model") -> dict:
    return {
        "ending": ending, "right": right, "seconds": 20.0, "yuan": 0.04 * len(models), "think_usd": 0.01, "look_usd": 0.0,
        "steps": [{"action": action, "model": model} for model in models],
    }


def test_the_table_counts_rescues_and_all_the_money():
    rows = [
        {"id": "a", "model": "kolors", "arms": {"rule": run_of(False, "low"), "loop": run_of(True, "low", "low")}},
        {"id": "b", "model": "kolors", "arms": {"rule": run_of(True, "low"), "loop": run_of(True, "kolors", action="rewrite", ending="limit")}},
        {"id": "c", "model": "kolors", "arms": {"rule": run_of(True, "low"), "loop": run_of(False)}},
    ]
    loop = batch.summarize(rows)["loop"]
    assert (loop["pictures"], loop["rescued"], loop["images_each"], loop["drawing_yuan_each"]) == (3, 2, 1.0, 0.04)
    assert loop["yuan_each"] == pytest.approx(0.04 + 0.01 * 7.2, abs=1e-3)  # 想的钱也算
    assert loop["rescued_without_switching"] == 1 and loop["gave_up_on_a_right_one"] == 1 and loop["claimed_but_wrong"] == 1 and loop["asked"] == 3
    assert {"round": 2, "action": "switch_model", "model": "low", "count": 1} in loop["moves"]
    versus = batch.versus(rows, "loop", "rule")
    assert (versus["pictures"], versus["only"], versus["luck"]) == (3, {"loop": ["a"], "rule": ["c"]}, 1.0)
    assert versus["each"]["loop"] == {key: loop[key] for key in ("rescued", "images_each", "yuan_each", "seconds_each")}


def test_costs_are_compared_on_the_pictures_both_ways_have_done():
    rows = [
        {"id": "a", "model": "kolors", "arms": {"before": run_of(True, "kolors", "low"), "loop": run_of(True, "low")}},
        {"id": "b", "model": "wan", "arms": {"loop": run_of(True, "wan", "low", "low")}},  # 改之前那一版没跑这张，不能拿它来比花了多少
    ]
    each = batch.versus(rows, "loop", "before")["each"]
    assert (each["loop"]["images_each"], each["before"]["images_each"]) == (1, 2)


def test_looking_closer_overrules_the_judge():
    found = {**row("a"), "why": ""}
    step = {"task_id": "t1", "action": "switch_model", "model": "low", "prompt": PROMPT, "yuan": 0.04, "looks": [WRONG_PAGE] * 3, "eyes": {"one": False, "two": False}}
    data = {"found": [found], "runs": {"a": {"loop": {"ending": "limit", "steps": [{"saw": RIGHT["read"]}, step], "seconds": 9.0, "calls": [], "show": None}}}}
    assert batch.settle(data, {})[0]["arms"]["loop"]["right"] is False
    looked = batch.settle(data, {"t1": {"right": True, "why": "放大看，两处都写对了"}})[0]["arms"]["loop"]
    assert looked["right"] and looked["steps"][0]["checked"] == "放大看，两处都写对了" and "prompt" not in looked["steps"][0]


@pytest.mark.skipif(not batch.RESULT_PATH.is_file(), reason="还没跑过")
def test_the_published_numbers_can_be_worked_out_again_from_the_file():
    told = json.loads(batch.RESULT_PATH.read_text(encoding="utf-8"))
    rows = told["pictures"]
    assert batch.summarize(rows) == told["summary"]
    assert [batch.versus(rows, item["one"], item["other"]) for item in told["versus"]] == told["versus"]
    for name in ("practice", "exam"):
        assert batch.score_eyes(row for row in told["eyes"]["rows"].values() if row["set"] == name) == told["eyes"][name]
    assert batch.score_eyes(batch.drawn_eyes(rows)) == told["eyes"]["drawn"]
    questions = json.loads(batch.QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert {question["id"]: question["right"] for question in questions} == {key: row["right"] for key, row in told["eyes"]["rows"].items() if row["set"] == "exam"}
    assert len(rows) == sum(not item["why"] for item in told["found"])
    for item in rows:  # 先照规矩那条路，第一步做的和只照规矩是同一件事
        ruled, first = item["arms"]["rule"]["steps"][0], item["arms"]["first"]["steps"][0]
        assert first["by"] == "rule" and (first["action"], first["model"]) == (ruled["action"], ruled["model"])
    for item in rows:  # 每张图对没对，也能从抄下来的字重算
        for run in item["arms"].values():
            for step in run["steps"]:
                assert "checked" in step or "looks" not in step or step["right"] == batch.spelled(step["looks"], item["expected"])
    assert Path(batch.SHEET_PATH).stat().st_size <= 900 * 1024
