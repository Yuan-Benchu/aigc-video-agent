"""让它自己改到对：循环的顺序和三道闸，第一步怎么照规矩，两双眼睛怎么一起看，接口的检查，再改一次、后端重启、后台出错时会怎样。

不联网：大模型、生图型号、认字程序都是假的，各按排好的剧本回话。
"""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.agent import routes
from app.agent.repair import Attempt, Choice, check_decision, repair
from app.agent.second_look import READERS
from app.intent import brains
from app.main import create_app
from app.providers.base import ParamField, ProviderError, SubmitOutcome, SubmitUncertainError
from app.providers.catalog import ModelListing
from app.tasks.models import Capability, ErrorKind
from tests.evaluation_helpers import box
from tests.test_intent import API_KEY, claude_reply, fake_claude, settings_for

WORDS = ["夏日清凉节", "全场五折"]
PROMPT = "蓝色海报，写着「夏日清凉节」「全场五折」"
CLEARER = "蓝色海报，正中间两行大字，\n第一行「夏日清凉节」，第二行「全场五折」"
RIGHT = {"read": "夏日清凉节、全场五折"}
WRONG = {"read": "夏日清凉节、全场五拆", "wrong": "「全场五折」写成了「全场五拆」"}
WAIT_SECONDS = 10.0


def decide(action: str, prompt: str = "", model: str = "") -> dict:
    """假的大模型的一次回答。"""
    return {"thought": "字太小，写糊了", "action": action, "prompt": prompt, "model": model}


# ---- 循环本身 ----

# 前三个都不够格照规矩换：考砸了的、错过一张的、没考过的。后两个考过 6 张、张张全对
KOLORS, QWEN, WAN = Choice("kolors", "可图", 0.0, 6, 0), Choice("qwen", "千问", 0.2, 6, 5), Choice("wan", "万相", 0.1)
MEDIUM, LOW = Choice("medium", "中档", 0.38, 6, 6), Choice("low", "低档", 0.04, 6, 6)


def run_loop(decisions: list[dict], results: list[dict] = (), *, first: dict = WRONG, choices=(), budget: float = 1.0) -> SimpleNamespace:
    """跑一遍循环。decisions 是大模型每次的回答，results 是每次出图后看到的结果。history 是每次记下的全过程。"""
    asked, made, history = [], [], []

    async def think(message: str) -> dict:
        asked.append(message)
        return decisions[len(asked) - 1]

    async def act(model: str, prompt: str) -> Attempt:
        made.append((model, prompt))
        return Attempt(f"t{len(made)}", model, prompt, **{"yuan": 0.0, **results[len(made) - 1]})

    ending = asyncio.run(repair(
        Attempt("t0", "kolors", PROMPT, **{"yuan": 0.0, **first}), WORDS, list(choices), budget,
        think=think, act=act, note=lambda steps: history.append(json.loads(json.dumps(steps))),
    ))
    return SimpleNamespace(ending=ending, asked=asked, made=made, history=history, steps=history[-1])


def test_a_picture_that_is_already_right_stops_at_once():
    run = run_loop([], first=RIGHT)
    assert run.ending == "passed" and run.asked == run.made == []
    assert run.steps == [{"saw": "读到「夏日清凉节、全场五折」，对了。", "passed": True}]


def test_a_clearer_wording_fixes_it_and_the_thought_shows_before_the_picture_is_ready():
    run = run_loop([decide("rewrite", CLEARER)], [RIGHT])
    assert run.ending == "passed" and run.made == [("kolors", CLEARER)]
    assert PROMPT in run.asked[0] and "「全场五折」写成了「全场五拆」" in run.asked[0]  # 上一张怎么写的、错在哪，它都看得到
    waiting = run.history[1][-1]
    assert waiting["thought"] == "字太小，写糊了" and waiting["did"] == "换了说法" and "saw" not in waiting
    assert run.steps[-1]["saw"] == "读到「夏日清凉节、全场五折」，对了。" and run.steps[-1]["task_id"] == "t1"


def test_switching_keeps_the_wording_and_never_goes_back_to_a_model_that_failed_on_it():
    run = run_loop([decide("switch_model", model="qwen"), decide("stop")], [WRONG], choices=[KOLORS, QWEN, WAN])
    assert run.made == [("qwen", PROMPT)] and run.steps[1]["did"] == "换成 千问"
    assert "- qwen（千问）：每张 0.20 元。写字考过 6 张，5 张全对。" in run.asked[0] and "- kolors" not in run.asked[0]
    assert "这个型号：写字考过 6 张，0 张全对。" in run.asked[0]  # 出错的型号考得怎样也要给它看：它才分得清是写不了，还是这次没写好
    assert "- wan" in run.asked[1] and "- kolors" not in run.asked[1] and "- qwen" not in run.asked[1]
    assert run.ending == "stopped" and run.steps[-1]["did"] == "停下来，交给人。"


def test_a_rewrite_that_changes_the_words_is_not_carried_out():
    run = run_loop([decide("rewrite", "蓝色海报，写着「夏日清凉节」「全场半价」")])
    assert run.ending == "stopped" and run.made == []
    assert run.steps[-1]["did"] == "没照做：改写后的提示词里，「全场五折」没有原样放进引号。"


@pytest.mark.parametrize("quoted", [
    "「夏日清凉节」「全场五折起」",  # 多写一个字，原来的字还在里面
    "「夏日清凉节，全场五折」",  # 两处并成一处，会排成一行，还多个逗号
    "「夏日清凉节」，现在全场五折",  # 没放进引号，型号会当成在讲画面
])
def test_the_words_must_stand_alone_in_quotes(quoted):
    run = run_loop([decide("rewrite", f"蓝色海报，写着{quoted}")], [RIGHT])
    assert run.ending == "stopped" and run.made == []


def test_spaces_quote_style_and_full_width_marks_are_not_a_change_of_words():
    for prompt in ("写着「夏日 清凉节」「全场\n五折」", '写着"夏日清凉节"和"全场五折"', "写着“夏日清凉节”和『全场五折』"):
        assert run_loop([decide("rewrite", prompt)], [RIGHT]).ending == "passed"
    assert check_decision(decide("rewrite", '写着"买一送一！"'), ["「买一送一!」"], []) == ""


def test_a_model_that_is_not_on_the_list_is_not_used():
    run = run_loop([decide("switch_model", model="midjourney")], choices=[QWEN])
    assert run.ending == "stopped" and run.made == []
    assert run.steps[-1]["did"] == "没照做：没有「midjourney」这个型号可换。"


def test_it_may_spend_all_of_the_limit_but_never_more():
    dear = Choice("pro", "千问 pro", 0.5)
    exact = run_loop([decide("switch_model", model="wan"), decide("switch_model", model="qwen")],
                     [{**WRONG, "yuan": 0.1}, {**WRONG, "yuan": 0.2}], choices=[QWEN, WAN, dear], budget=0.3)
    assert [model for model, _ in exact.made] == ["wan", "qwen"]  # 0.1 加 0.2 正好 0.3，不算超
    assert "- pro" not in exact.asked[0]  # 出一张就超的，不拿给它选

    over = run_loop([decide("rewrite", CLEARER)], first={**WRONG, "yuan": 0.5}, budget=0.3)  # 原来的型号一张 0.5 元
    assert over.ending == "limit" and over.made == [] and "超过上限" in over.steps[-1]["did"]

    second = run_loop([decide("switch_model", model="qwen"), decide("rewrite", CLEARER)], [{**WRONG, "yuan": 0.2}], choices=[QWEN, WAN], budget=0.25)
    assert len(second.made) == 1 and "- wan" not in second.asked[1]  # 前一张花掉的要算进去：剩 0.05 元，0.1 的也出不起了
    assert second.ending == "limit" and "超过上限" in second.steps[-1]["did"]


def test_two_more_pictures_and_then_it_stops():
    run = run_loop([decide("rewrite", CLEARER)] * 3, [WRONG, WRONG, RIGHT])
    assert run.ending == "limit" and len(run.made) == len(run.asked) == 2


def test_a_picture_that_never_came_out_is_not_reported_as_wrong_words():
    run = run_loop([decide("rewrite", CLEARER), decide("stop")], [{"error": "提示词没过内容审核"}])
    assert run.steps[1]["saw"] == "没出成：提示词没过内容审核" and run.steps[1]["passed"] is False
    assert "没出成：提示词没过内容审核" in run.asked[1]


# ---- 第一步照规矩 ----

def test_the_first_step_follows_the_rule_and_nobody_is_asked():
    run = run_loop([], [RIGHT], choices=[KOLORS, QWEN, WAN, MEDIUM, LOW])
    assert run.ending == "passed" and run.asked == [] and run.made == [("low", PROMPT)]
    waiting = run.history[1][-1]  # 图还没出来，先看得到凭什么换、换成谁
    assert waiting["by"] == "rule" and waiting["did"] == "换成 低档" and "saw" not in waiting
    assert waiting["thought"] == "还能换的型号里，写字考过、张张全对的，最便宜的是 低档：考过 6 张，每张 0.04 元。"
    assert run.steps[-1]["passed"] and run.steps[-1]["task_id"] == "t1"


@pytest.mark.parametrize("checked, passed, by", [(5, 5, "rule"), (4, 4, "brain"), (6, 5, "brain"), (0, 0, "brain")])
def test_only_a_model_that_was_right_every_time_and_often_enough_is_used_without_asking(checked, passed, by):
    """写字只对一半的型号，碰巧连对 4 张的机会还有 1/16，不算；连对 5 张只有 1/32。"""
    run = run_loop([decide("switch_model", model="new")], [RIGHT], choices=[Choice("new", "新的", 0.1, checked, passed)])
    assert run.made == [("new", PROMPT)] and run.steps[1]["by"] == by and len(run.asked) == (by == "brain")


def test_the_rule_never_picks_the_model_that_failed_or_one_it_cannot_afford():
    itself = Choice("kolors", "可图", 0.0, 6, 6)  # 写错这张的就是它：考得再好、再便宜，也不换成它自己
    assert run_loop([], [RIGHT], choices=[itself, MEDIUM, LOW]).made == [("low", PROMPT)]
    poor = run_loop([decide("rewrite", CLEARER)], [RIGHT], choices=[itself, MEDIUM, LOW], budget=0.03)  # 一张都出不起，才去问
    assert poor.made == [("kolors", CLEARER)] and poor.steps[1]["by"] == "brain"


def test_when_the_rule_did_not_fix_it_the_model_sees_what_was_tried_and_decides():
    run = run_loop([decide("rewrite", CLEARER)], [{**WRONG, "read": "夏日清凉节、全场五斤"}, RIGHT], choices=[KOLORS, LOW, MEDIUM])
    assert run.made == [("low", PROMPT), ("low", CLEARER)] and run.ending == "passed" and len(run.asked) == 1
    assert [step.get("by") for step in run.steps] == [None, "rule", "brain"]  # 考过全对的还有一个，可第二步不再照规矩，由大模型挑
    told = run.asked[0]
    assert f'<attempt number="2" model="low">\n这个型号：写字考过 6 张，6 张全对。\n提示词：{PROMPT}\n结果：读到「夏日清凉节、全场五斤」，还不对' in told
    assert "- low" not in told and "- medium" in told  # 刚写错过这句话的，不再拿给它选


def test_the_rule_step_uses_up_a_round_and_money_like_any_other():
    both = run_loop([decide("rewrite", CLEARER)] * 2, [{**WRONG, "yuan": 0.04}] * 3, choices=[LOW])
    assert both.ending == "limit" and [model for model, _ in both.made] == ["low", "low"] and len(both.asked) == 1
    broke = run_loop([decide("rewrite", CLEARER)], [{**WRONG, "yuan": 0.04}], choices=[LOW], budget=0.05)
    assert broke.ending == "limit" and len(broke.made) == 1 and "超过上限" in broke.steps[-1]["did"]


def test_when_the_picture_the_rule_asked_for_never_came_out_the_model_decides():
    run = run_loop([decide("switch_model", model="medium")], [{"error": "没等到回音"}, RIGHT], choices=[LOW, MEDIUM])
    assert run.made == [("low", PROMPT), ("medium", PROMPT)] and "结果：没出成：没等到回音" in run.asked[0]


# ---- 接口 ----

class Painter:
    """假的生图型号：照要的尺寸画一张小图，记下收到的请求。error 有值时就按它出错。"""

    yuan_per_second: dict[str, float] = {}

    def __init__(self, name: str, yuan: float = 0.0, sizes=("1024x1024", "768x1024"), *, cost_note: str = "免费", error=None, yuan_per_input_image=0.0) -> None:
        self.name, self.label, self.cost_note, self.error = name, f"{name}（测试用）", cost_note, error
        self.yuan_per_image, self.yuan_per_input_image, self.sizes = yuan, yuan_per_input_image, sizes
        self.capabilities = frozenset({Capability.TEXT_TO_IMAGE, Capability.IMAGE_TO_IMAGE})
        self.requests = []

    def supports_seed(self, capability):
        return True

    def param_fields(self, capability):
        return (ParamField("image_size", "图片尺寸", self.sizes, self.sizes[0]),)

    async def submit(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        width, height = (int(side) // 8 for side in request.params["image_size"].split("x"))
        picture = io.BytesIO()
        Image.new("RGB", (width, height), (90, 140, 200)).save(picture, "PNG")
        return SubmitOutcome({}, {}, result_bytes=picture.getvalue(), result_extension="png")


def reader(pages: list[list[str]], heard: list[list[str]]):
    """假的认字程序：第几次读图，就说读到了第几页的字，读完了一直说最后一页。读到过的记在 heard 里。"""
    left = list(pages)

    def read(frame):
        heard.append(left.pop(0) if len(left) > 1 else left[0])
        return [box(text) for text in heard[-1]]

    return read


@pytest.fixture
def studio(tmp_path):
    """开一个平台：两个假型号（old 免费，new 每张 0.20 元），回一个按剧本布置大模型和两双眼睛的函数。"""
    old, new = Painter("old"), Painter("new", 0.2, ("1024x1024", "1280x720", "720x1280"), cost_note="每张 0.20 元")
    listings = [ModelListing(old), ModelListing(new)]
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY), listings)) as client:
        looks = []  # 第二双眼睛收到的话

        def script(decisions=(), pages=(["夏日清凉节", "全场五拆"],), copies=None) -> list:
            """pages 是认字程序每次读到的，copies 是第二双眼睛每次抄到的（不写就和认字程序读到的一样）。回大模型每次「想」收到的话。"""
            left, copied, heard, thoughts = iter(decisions), iter(copies or ()), [], []
            looks.clear()

            def answer(request):
                asked = json.loads(request.content)
                if asked["model"] in READERS.values():
                    looks.append(asked)
                    texts = heard[-1] if copies is None else next(copied)
                    return claude_reply(texts if isinstance(texts, str) else {"texts": texts})
                thoughts.append(asked)
                return claude_reply(next(left))

            client.app.state.ocr_engine = reader(pages, heard)
            client.app.state.intent_client, _ = fake_claude(answer)
            return thoughts

        script()
        yield SimpleNamespace(client=client, state=client.app.state, old=old, new=new, listings=listings, script=script, looks=looks)


def finished_picture(client: TestClient, **fields) -> str:
    """出一张图，等它出好。"""
    form = {"model": "old", "capability": "t2i", "prompt": PROMPT, "request_id": f"origin-{time.time()}", **fields}
    cup = io.BytesIO()
    Image.new("RGB", (96, 96), (200, 90, 90)).save(cup, "PNG")
    files = {"image": ("cup.png", cup.getvalue(), "image/png")} if form["capability"] == "i2i" else None
    task = client.post("/api/tasks", data=form, files=files).json()["task"]
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        if client.get(f"/api/tasks/{task['id']}").json()["task"]["status"] == "succeeded":
            return task["id"]
        time.sleep(0.02)
    raise AssertionError("假型号没有按时出图")


def start(client: TestClient, task_id: str, **fields):
    return client.post(f"/api/tasks/{task_id}/repair", data={"expected_text": "\n".join(WORDS), "budget": "1", **fields})


def ended(client: TestClient, task_id: str) -> dict:
    """等后台改完，回全过程。"""
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        record = client.get("/api/repairs").json()["repairs"][task_id]
        if record["status"] != "running":
            return record
        time.sleep(0.02)
    raise AssertionError("没有按时改完")


def test_from_the_button_to_a_fixed_picture_of_the_same_shape(studio):
    task_id = finished_picture(studio.client, params='{"image_size": "768x1024"}', scene="promo_poster")
    seen = studio.script([decide("switch_model", model="new")], [["夏日清凉节", "全场五拆"], ["夏日清凉节", "全场五折"]])
    started = start(studio.client, task_id)
    record = ended(studio.client, task_id)
    fixed = next(task for task in studio.client.get("/api/tasks").json()["tasks"] if task["id"] == record["steps"][1]["task_id"])
    report = studio.client.get(f"/api/tasks/{fixed['id']}/evaluation").json()["evaluation"]

    assert started.status_code == 200 and started.json()["repair"]["expected"] == WORDS
    assert record["status"] == "passed" and studio.client.get("/api/repairs").json()["rounds"] == 2
    assert record["steps"][0]["saw"] == "读到「夏日清凉节、全场五拆」，还不对：没写对「全场五折」。"
    assert (record["steps"][1]["did"], record["steps"][1]["yuan"]) == ("换成 new", 0.2)
    assert (fixed["provider"], fixed["prompt"], fixed["scene"]) == ("new", PROMPT, "promo_poster")
    assert fixed["params"] == {"image_size": "720x1280"}  # 这个型号没有 768x1024，挑最接近的竖版，不能变成方的
    assert all(check["passed"] for check in report["checks"] if check["dimension"] == "text")  # 新图的评测顺便存好了
    asked = seen[0]["messages"][0]["content"]
    assert "- new（new）：每张 0.20 元。" in asked and "- old" not in asked


@pytest.fixture
def sure(monkeypatch):
    """new 写字考过 6 张、张张全对，是两个场景加起来的，单看哪个都不够数。没考写字的场景、出视频的成绩，都不该算进来。"""
    rows = [
        {"capability": capability, "model": "new", "dimensions": {dimension: {"checked": 3, "passed": passed}}}
        for capability, dimension, passed in (("t2i", "text", 3), ("t2i", "text", 3), ("t2i", "adherence", 0), ("i2v", "text", 0))
    ]
    monkeypatch.setattr(routes, "page_scoreboard", lambda: {"rows": rows})


def test_a_model_with_a_perfect_record_goes_first_and_the_big_model_is_not_asked(studio, sure):
    task_id = finished_picture(studio.client)
    thoughts = studio.script(pages=[["夏日清凉节", "全场五拆"], WORDS])
    start(studio.client, task_id)
    record = ended(studio.client, task_id)
    step = record["steps"][1]
    assert record["status"] == "passed" and not thoughts and [request.prompt for request in studio.new.requests] == [PROMPT]
    assert (step["by"], step["did"], step["yuan"]) == ("rule", "换成 new", 0.2) and "考过 6 张，每张 0.20 元" in step["thought"]


def test_without_a_key_it_still_follows_the_rule_and_then_says_what_is_missing(studio, sure, monkeypatch, caplog):
    task_id = finished_picture(studio.client)

    def without_a_key(*pages: list[str]) -> dict:
        thoughts = studio.script(pages=pages)
        studio.state.intent_client = None
        assert start(studio.client, task_id).status_code == 200
        record = ended(studio.client, task_id)
        assert not thoughts and studio.looks == []  # 两双眼睛里只剩认字程序，照样看得了
        return record

    assert without_a_key(["夏日清凉节", "全场五拆"], WORDS)["status"] == "passed" and len(studio.new.requests) == 1
    stuck = without_a_key(["夏日清凉节", "全场五拆"])  # 换了还不对：要大模型想的时候才说缺什么
    assert [step.get("by") for step in stuck["steps"]] == [None, "rule"] and stuck["status"] == "failed" and ".env" in stuck["error"]
    monkeypatch.setattr(routes, "page_scoreboard", lambda: {"rows": []})  # 一个考过的型号都没有：一张也不出
    nobody = without_a_key(["夏日清凉节", "全场五拆"])
    assert len(nobody["steps"]) == 1 and nobody["status"] == "failed" and ".env" in nobody["error"] and len(studio.new.requests) == 2
    assert not [line for line in caplog.records if line.exc_info]  # 没填密钥不是程序出错，日志里不该有整段报错


def test_clicking_again_does_not_go_back_to_the_model_that_got_this_sentence_wrong(studio, sure):
    task_id = finished_picture(studio.client)

    def click(**fields) -> tuple[str, str]:
        """点一次，大模型只会说「停下」。回第一步是谁定的，和它看到的能换的型号。"""
        thoughts = studio.script([decide("stop")] * 2)
        start(studio.client, task_id, **fields)
        by = ended(studio.client, task_id)["steps"][1]["by"]
        return by, thoughts[0]["messages"][0]["content"].split("<models>")[1]

    studio.new.error = ProviderError(ErrorKind.NETWORK, "图没拿到", retryable=False)
    assert click()[0] == "rule"
    studio.new.error = None
    assert click()[0] == "rule"  # 上次是没出成，不是写错：还是先换它
    for _ in range(2):  # 这回真写错了。以后每次点都记得，不只记上一次
        by, models = click()
        assert by == "brain" and "- new" not in models
    assert len(studio.new.requests) == 2
    assert click(expected_text="全场五折")[0] == "rule"  # 该有的字改过了，以前的对错不算数


def test_the_price_of_the_model_that_failed_is_still_known_the_next_time(studio):
    """大模型一个字没改、让原来的型号照旧重出，也算它写错过这句话。下次点的时候不能换成它，可它的价钱还得照算。"""
    task_id = finished_picture(studio.client, model="new")
    studio.script([decide("rewrite", PROMPT), decide("stop")])
    start(studio.client, task_id)
    assert ended(studio.client, task_id)["wrote_wrong"] == ["new"]
    studio.script([decide("rewrite", CLEARER)])
    start(studio.client, task_id, budget="0.1")
    assert "超过上限" in ended(studio.client, task_id)["steps"][1]["did"] and len(studio.new.requests) == 2


def test_the_same_picture_can_be_repaired_again(studio):
    task_id = finished_picture(studio.client, params='{"image_size": "768x1024"}')
    for wording in (CLEARER, CLEARER + "，字再大一点"):
        studio.script([decide("rewrite", wording), decide("stop")])
        assert start(studio.client, task_id).status_code == 200
        record = ended(studio.client, task_id)
        assert record["status"] == "stopped" and record["error"] == "" and record["steps"][1]["did"] == "换了说法"
        assert record["wrote_wrong"] == []  # 换了说法才写错的，不算照原来那句写错
    assert [request.params["image_size"] for request in studio.old.requests] == ["768x1024"] * 3  # 型号没换，尺寸照旧


def test_what_is_wrong_is_said_in_words_and_one_wrong_letter_in_ten_still_counts(studio):
    task_id = finished_picture(studio.client)

    def first_look(expected: str, page: list[str]) -> str:
        studio.script([decide("stop")], [page], [[text for text in page if text != "AI生成"]])
        start(studio.client, task_id, expected_text=expected)
        return ended(studio.client, task_id)["steps"][0]["saw"]

    page = ["全场五折", "SUMMER SALE", "AI生成"]  # 最后一处是平台盖的水印，不算图上的字
    assert first_look("全场五折", page) == "读到「全场五折、SUMMER SALE」，还不对：多出了别的字。"
    assert first_look("全场五折", []) == "一个字都没读到，还不对：没写对「全场五折」。"
    long_line = "满三百减五十仅限今天"
    assert first_look(long_line, ["满三百减五十仅限令天"]) == f"读到「满三百减五十仅限令天」，还不对：没写对「{long_line}」。"
    text = [check for check in studio.client.get(f"/api/tasks/{task_id}/evaluation").json()["evaluation"]["checks"] if check["dimension"] == "text"]
    assert text and all(check["passed"] for check in text)  # 评测的线是九成，这一张算过；自己改的时候不能算


@pytest.mark.parametrize("wanted, page, wrong", [
    ("7.9元", ["79元"], True), ("立减5%", ["立减5"], True), ("满100减50", ["满100减500"], True), ("10:00开始", ["1000开始"], True),
    ("7.9元", ["7", ".9元"], False), ("满100减50", ["满 100 减 50"], False), ("1299元", ["￥1,299元"], False),
    ("10:00开始", ["10：00 开始"], False), ("全场五折！", ["全场 五折"], False), ("夏日·清凉节", ["夏日清凉节"], False),
])
def test_a_lost_point_in_a_price_is_wrong_but_a_lost_space_or_exclamation_mark_is_not(studio, wanted, page, wrong):
    task_id = finished_picture(studio.client)
    studio.script([decide("stop")], [page])
    start(studio.client, task_id, expected_text=wanted)
    first = ended(studio.client, task_id)["steps"][0]
    assert first["passed"] is not wrong and (f"没写对「{wanted}」" in first["saw"]) is wrong, first
    # 评测那边也要判不过，不然「让它自己改到对」的按钮出不来
    checks = studio.client.get(f"/api/tasks/{task_id}/evaluation").json()["evaluation"]["checks"]
    assert any(check["metric"] == "text.target.number_rate" and not check["passed"] for check in checks) is wrong


def test_a_good_picture_that_the_reading_program_misread_is_not_drawn_again(studio):
    """真出过的两种冤枉：标题中间夹着小字被念断了；大标题只读到零碎几个字，碎片还被当成多出来的字。
    还有一种：标题漏读了两个字，下面一行串进来补在它的位置上，看着像读成了别的字。"""
    task_id = finished_picture(studio.client)
    for wanted, page, copy in (
        ("秋日大闸蟹\n低至6折", ["秋", "低至6折", "日", "大闸蟹"], ["秋", "低至6折", "日", "大闸蟹"]),
        ("双12囤货节", ["2", "节"], ["双12囤货节"]),
        ("冬天的第一碗面", ["冬天的", "第", "阿禾海鲜面"], ["冬天的第一碗面"]),
    ):
        thoughts = studio.script(pages=[page], copies=[copy])
        start(studio.client, task_id, expected_text=wanted)
        record = ended(studio.client, task_id)
        assert record["status"] == "passed" and len(record["steps"]) == 1 and not thoughts
        assert record["steps"][0]["saw"] == f"读到「{'、'.join(copy)}」，对了。"
        report = studio.client.get(f"/api/tasks/{task_id}/evaluation").json()["evaluation"]  # 卡片上「文字」也要跟着变成过，还写明是谁说的
        assert all(check["passed"] for check in report["checks"] if check["dimension"] == "text") and not any("「" in problem for problem in report["problems"])
        assert any("看图模型抄下来是对的" in check["label"] for check in report["checks"])
    asked = json.dumps(studio.looks[0], ensure_ascii=False)
    assert len(studio.looks) == 1 and studio.looks[0]["messages"][0]["content"][0]["type"] == "image"
    assert "囤货" not in asked  # 只叫它抄，不告诉它该写什么：一说，它就会顺着说对


def test_a_word_the_two_eyes_read_differently_is_pointed_out_but_not_drawn_again(studio):
    """「囤」写坏了，认字程序读成「国」，看图模型顺着意思抄成对的：多半是认字程序看错，不重出，请人放大看一眼。"""
    task_id = finished_picture(studio.client)
    thoughts = studio.script(pages=[["双12国货节"]], copies=[["双12囤货节"]])
    start(studio.client, task_id, expected_text="双12囤货节")
    record = ended(studio.client, task_id)
    assert record["steps"] == [{"saw": "读到「双12囤货节」，对了。「囤」两遍读得不一样，放大看一眼。", "passed": True}] and not thoughts


def test_what_the_two_pairs_of_eyes_say_is_put_together(studio):
    task_id = finished_picture(studio.client)

    def first_look(page: list[str], copy: list[str] | str) -> dict:
        thoughts = studio.script([decide("stop")], [page], [copy])
        start(studio.client, task_id)
        step = ended(studio.client, task_id)["steps"][0]
        assert len(thoughts) == (not step["passed"])
        return step

    # 各漏一处，合起来两处都有人读对
    assert first_look(["夏日清凉节"], ["夏日青凉节", "全场五折"])["passed"]
    assert first_look(["夏日清凉节", "全场五拆"], ["夏日清凉节", "全场五析"])["saw"] == "读到「夏日清凉节、全场五析」，还不对：没写对「全场五折」。"
    # 真多出来的字，两边都看得到，照样算不对
    crowded = ["夏日清凉节", "全场五折", "SUMMER SALE"]
    assert first_look(crowded, crowded)["saw"].endswith("还不对：多出了别的字。")
    # 第二双眼睛没看成：照认字程序说的办，不停下
    assert first_look(["夏日清凉节", "全场五拆"], "这不是约定的格式")["saw"] == "读到「夏日清凉节、全场五拆」，还不对：「全场五折」写成了「全场五拆」。"
    # 认字程序说对了，就不用再请人看
    assert first_look(["夏日清凉节", "全场五折"], [])["passed"] and studio.looks == []


def test_the_second_pair_of_eyes_works_with_a_gpt_key_too(studio, monkeypatch):
    task_id = finished_picture(studio.client)
    studio.script(pages=[["夏日清凉节"]])
    studio.state.intent_client, studio.state.gpt_client = None, object()
    asked = []

    def ask_gpt(client, model, instructions, message, name, schema):
        asked.append((model, message[0]["type"], message[0]["image_url"][:23]))
        return {"output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps({"texts": WORDS})}]}]}, 0.1

    monkeypatch.setattr(brains, "ask_gpt", ask_gpt)
    start(studio.client, task_id)
    assert ended(studio.client, task_id)["status"] == "passed" and asked == [(READERS["gpt"], "input_image", "data:image/jpeg;base64,")]


def test_answers_already_paid_for_survive_another_look(studio):
    task_id = finished_picture(studio.client)
    studio.client.post(f"/api/tasks/{task_id}/evaluation", data={"expected_text": "全场五折", "checklist": "背景是不是蓝色"})
    path = studio.state.evaluations_dir / f"{task_id}.json"
    judged = json.loads(path.read_text(encoding="utf-8"))
    judged["metrics"]["adherence"] = {"score": 0.5, "calls": 3}  # 看图模型判的，花过钱
    path.write_text(json.dumps(judged, ensure_ascii=False), encoding="utf-8")

    studio.script([decide("stop")])
    start(studio.client, task_id)
    ended(studio.client, task_id)
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after["metrics"]["adherence"] == {"score": 0.5, "calls": 3} and after["inputs"]["checklist"] == ["背景是不是蓝色"]
    assert after["inputs"]["expected_texts"] == WORDS


def test_a_lost_reply_counts_as_paid_and_a_plain_failure_does_not(studio):
    task_id = finished_picture(studio.client)
    studio.new.error = SubmitUncertainError("没等到回音")
    studio.script([decide("switch_model", model="new"), decide("rewrite", CLEARER)])
    start(studio.client, task_id, budget="0.3")
    record = ended(studio.client, task_id)
    assert record["status"] == "limit" and record["steps"][1]["yuan"] == 0.2  # 对方可能已经收了钱，再出一张就可能超
    assert len(studio.new.requests) == 1 and "超过上限" in record["steps"][2]["did"]

    studio.new.error = ProviderError(ErrorKind.PROMPT, "提示词没过内容审核", retryable=False)
    studio.script([decide("switch_model", model="new"), decide("stop")])
    start(studio.client, task_id, budget="0.3")
    failed = ended(studio.client, task_id)["steps"][1]
    assert failed["yuan"] == 0 and failed["saw"] == "没出成：提示词没过内容审核"


def test_a_picture_that_was_made_but_never_arrived_counts_as_paid(studio):
    """对方画好了、收了钱，图却没拿到（下载断了、返回里没有图），任务也记成失败。这种要算进上限。"""
    task_id = finished_picture(studio.client)
    for kind in (ErrorKind.PROVIDER, ErrorKind.NETWORK):
        studio.new.error, studio.new.requests = ProviderError(kind, "图没拿到", retryable=False), []
        studio.script([decide("switch_model", model="new"), decide("rewrite", CLEARER)])
        start(studio.client, task_id, budget="0.3")
        record = ended(studio.client, task_id)
        assert record["steps"][1]["yuan"] == 0.2 and record["status"] == "limit" and len(studio.new.requests) == 1


def test_a_new_picture_is_on_record_even_if_reading_it_breaks(studio):
    task_id = finished_picture(studio.client)
    studio.script([decide("switch_model", model="new")])
    read, pages = studio.state.ocr_engine, []

    def breaks_on_the_second(frame):
        pages.append(frame)
        if len(pages) > 1:
            raise RuntimeError("认字程序坏了")
        return read(frame)

    studio.state.ocr_engine = breaks_on_the_second
    start(studio.client, task_id)
    record = ended(studio.client, task_id)
    assert record["status"] == "failed" and record["error"] == "认字程序坏了"
    assert record["steps"][1]["yuan"] == 0.2 and studio.client.get(f"/api/tasks/{record['steps'][1]['task_id']}").status_code == 200


def test_the_price_of_an_edit_includes_the_picture_sent_along_and_no_price_is_not_free(studio):
    studio.listings += [
        ModelListing(Painter("edit", 0.04, cost_note="每张 0.04 元", yuan_per_input_image=0.09)),
        ModelListing(Painter("unpriced", 0.0, cost_note="价格见官网", yuan_per_input_image=0.09)),
        ModelListing(Painter("none", None, cost_note="价格见官网", yuan_per_input_image=None)),
    ]
    choices = {
        capability: {choice.id: choice.yuan for choice in routes._choices(studio.state, SimpleNamespace(capability=capability, input_image_path=path))}
        for capability, path in ((Capability.TEXT_TO_IMAGE, None), (Capability.IMAGE_TO_IMAGE, "cup.png"))
    }
    assert choices[Capability.TEXT_TO_IMAGE]["edit"] == 0.04 and choices[Capability.IMAGE_TO_IMAGE]["edit"] == pytest.approx(0.13)
    for prices in choices.values():
        assert prices["unpriced"] == prices["none"] == float("inf")  # 不知道多少钱的，花多少上限都轮不到它


@pytest.mark.parametrize("fields, reason", [
    ({"expected_text": " ， "}, "该有哪些字"), ({"expected_text": ""}, "该有哪些字"),
    ({"budget": "-1"}, "最多花多少钱"), ({"budget": "nan"}, "最多花多少钱"), ({"budget": "inf"}, "最多花多少钱"),
])
def test_a_request_that_makes_no_sense_is_refused_with_a_reason(studio, fields, reason):
    refused = start(studio.client, finished_picture(studio.client), **fields)
    assert refused.status_code == 400 and reason in refused.json()["detail"]
    assert studio.client.get("/api/repairs").json()["repairs"] == {}


def test_only_finished_pictures_can_be_repaired(studio, tmp_path):
    assert start(studio.client, "nope").status_code == 404
    studio.old.error = ProviderError(ErrorKind.PROMPT, "没过审核", retryable=False)
    broken = studio.client.post("/api/tasks", data={"model": "old", "capability": "t2i", "prompt": "猫", "request_id": "broken"}).json()["task"]
    assert start(studio.client, broken["id"]).status_code == 404  # 没出成的，没有图可改

    with TestClient(create_app(settings_for(tmp_path / "plain", anthropic_api_key=API_KEY))) as client:
        video = client.post("/api/tasks", data={"model": "fake", "capability": "t2v", "prompt": "猫", "request_id": "v"}).json()["task"]
        path = client.app.state.files_dir / "v.gif"
        client.app.state.task_store.update(video["id"], result_path=str(path))
        assert "图片" in start(client, video["id"]).json()["detail"]


def test_an_edit_sends_the_same_source_picture_and_says_so_when_it_is_gone(studio):
    task_id = finished_picture(studio.client, capability="i2i")
    studio.script([decide("rewrite", CLEARER), decide("stop")])
    start(studio.client, task_id)
    ended(studio.client, task_id)
    first, second = (Path(request.input_image_path) for request in studio.old.requests)
    assert first != second and first.read_bytes() == second.read_bytes()

    seen = studio.script([decide("rewrite", CLEARER)])
    for lost in (first, Path(studio.state.task_store.get(task_id).result_path)):
        content = lost.read_bytes()
        lost.unlink()
        refused = start(studio.client, task_id)
        assert refused.status_code == 404 and "找不到" in refused.json()["detail"] and not seen  # 没有白问一次大模型
        lost.write_bytes(content)


def test_a_second_click_while_it_is_working_is_409(studio):
    task_id = finished_picture(studio.client)
    go_on = threading.Event()

    def think_for_a_while(request):
        go_on.wait(WAIT_SECONDS)
        return claude_reply({**decide("stop"), "texts": ["全场五拆"]})  # 想和抄都这么回

    studio.state.intent_client, _ = fake_claude(think_for_a_while)
    assert start(studio.client, task_id).status_code == 200
    again = start(studio.client, task_id)
    working = studio.client.get("/api/repairs").json()["repairs"][task_id]
    go_on.set()

    assert again.status_code == 409 and again.json()["detail"] == "这一张正在改" and working["status"] == "running"
    assert ended(studio.client, task_id)["status"] == "stopped"


def test_when_the_model_fails_the_page_can_see_why(studio):
    task_id = finished_picture(studio.client)
    studio.script(["这不是约定的格式"])
    start(studio.client, task_id)
    record = ended(studio.client, task_id)
    assert record["status"] == "failed" and record["error"] == "Claude 回的不是约定的格式。"
    assert record["steps"][0]["saw"].startswith("读到「夏日清凉节、全场五拆」")  # 出错之前看到的还在


def test_when_the_first_model_fails_the_next_one_is_asked(studio, monkeypatch):
    task_id = finished_picture(studio.client)
    studio.script(["这不是约定的格式"])
    studio.state.gpt_client = object()
    real = routes.ask_json
    monkeypatch.setattr(routes, "ask_json", lambda brain, *rest: decide("stop") if brain.id == "gpt" else real(brain, *rest))
    start(studio.client, task_id)
    assert ended(studio.client, task_id)["status"] == "stopped"


def test_a_restart_halfway_does_not_lock_the_picture_forever(studio):
    task_id = finished_picture(studio.client)
    studio.script([decide("stop"), decide("stop")])
    start(studio.client, task_id)
    record = ended(studio.client, task_id)
    path = studio.state.repairs_dir / f"{task_id}.json"
    path.write_text(json.dumps({**record, "status": "running"}, ensure_ascii=False), encoding="utf-8")  # 后端在这时候重启过

    left = studio.client.get("/api/repairs").json()["repairs"][task_id]
    assert left["status"] == "failed" and "重启" in left["error"]
    assert start(studio.client, task_id).status_code == 200 and ended(studio.client, task_id)["status"] == "stopped"


def test_one_half_written_record_does_not_hide_the_others(studio):
    task_id = finished_picture(studio.client)
    studio.script([decide("stop")])
    start(studio.client, task_id)
    ended(studio.client, task_id)
    (studio.state.repairs_dir / "broken.json").write_text('{"task_id": "bro', encoding="utf-8")  # 写到一半断电
    assert list(studio.client.get("/api/repairs").json()["repairs"]) == [task_id]


# ---- 页面 ----

WEB = Path(__file__).resolve().parent.parent / "app" / "web"
PAGE = """
const vm = require("vm"), fs = require("fs");
const waits = [], page = { console, latestTasks: [], loadEvaluations() {}, refreshSummary() {}, refreshTasks() {}, redrawTasks() {},
  el: (tag, attributes, ...children) => ({ tag, ...attributes, children }),
  clearTimeout() {}, setTimeout: (_, wait) => waits.push(wait), fetch: async () => { if (!page.reply) throw new Error("连不上"); return { json: async () => page.reply }; } };
vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), page);
"""
POLLING = """
(async () => {
  const ask = async (reply) => { page.reply = reply; waits.length = 0; await vm.runInContext("refreshRepairs()", page); return [...waits]; };
  const seen = {};
  await ask({ repairs: {}, rounds: 2 });
  vm.runInContext('repairs.set("a", { status: "running", steps: [] })', page);
  seen.offline = await ask(null);
  seen.running = await ask({ repairs: { a: { status: "running", steps: [] } }, rounds: 2 });
  seen.ended = await ask({ repairs: { a: { status: "passed", steps: [] } }, rounds: 2 });
  vm.runInContext('repairs.set("b", { status: "running", steps: [] })', page);
  seen.gone = await ask({ repairs: { a: { status: "passed", steps: [] } }, rounds: 2 });
  vm.runInContext('repairs.set("a", { status: "running", steps: [] })', page);
  seen.behind = await ask({ repairs: { a: { status: "passed", steps: [] } }, rounds: 2 });
  console.log(JSON.stringify(seen));
})();
"""
STEPS = """
page.steps = [{ saw: "看到" }, { by: "rule", thought: "照规矩", did: "换", saw: "看到" }, { by: "brain", thought: "想到", did: "改" }, { thought: "老记录", did: "改" }];
console.log(JSON.stringify(vm.runInContext('steps.map((step) => renderRepairStep(step).children.filter((child) => child.tag === "dt").map((child) => child.text))', page)));
"""


def in_the_page(script: str):
    """在假的页面里装上 repair.js，跑一段脚本，回它打印的东西。"""
    if not shutil.which("node"):
        pytest.skip("这台电脑没装 node")
    run = subprocess.run(["node", "-e", PAGE + script, str(WEB / "repair.js")], capture_output=True, text=True, encoding="utf-8", timeout=30)
    return json.loads(run.stdout)


def test_the_page_says_whether_a_step_came_from_the_rule_or_from_the_model():
    assert in_the_page(STEPS) == [["看"], ["规矩", "做", "看"], ["想", "做"], ["想", "做"]]  # 以前存的过程没记是谁定的，都是大模型想的


def test_the_page_stops_asking_when_nothing_is_running():
    waits = in_the_page(POLLING)
    assert waits["ended"] == [] and len(waits["running"]) == 1
    assert waits["gone"] == waits["behind"] == []  # 后端没有这条记录了，或者早就改完了：不能一直问下去
    assert waits["offline"][0] > waits["running"][0]  # 连不上时问得慢一点


def test_what_the_model_says_is_never_put_on_the_page_as_html():
    for name in ("repair.js", "tasks.js", "ui.js"):
        source = (WEB / name).read_text(encoding="utf-8")
        assert not any(danger in source for danger in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"))
