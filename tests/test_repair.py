"""让它自己改到对：循环的顺序和三道闸，接口的检查，再改一次、后端重启、后台出错时会怎样。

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

KOLORS, QWEN, WAN = (
    Choice("kolors", "可图", 0.0, "写字考过 6 张，0 张全对。"), Choice("qwen", "千问", 0.2, "写字考过 6 张，6 张全对。"),
    Choice("wan", "万相", 0.1, "写字没考过。"),
)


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
    assert "- qwen（千问）：每张 0.20 元。写字考过 6 张，6 张全对。" in run.asked[0] and "- kolors" not in run.asked[0]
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
    dear = Choice("pro", "千问 pro", 0.5, "")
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


def reader(*pages: list[str]):
    """假的认字程序：第几次读图，就说读到了第几页的字。读完了一直说最后一页。"""
    left = list(pages)
    return lambda frame: [box(text) for text in (left.pop(0) if len(left) > 1 else left[0])]


@pytest.fixture
def studio(tmp_path):
    """开一个平台：两个假型号（old 免费，new 每张 0.20 元），回一个按剧本布置大模型和认字程序的函数。"""
    old, new = Painter("old"), Painter("new", 0.2, ("1024x1024", "1280x720", "720x1280"), cost_note="每张 0.20 元")
    listings = [ModelListing(old), ModelListing(new)]
    with TestClient(create_app(settings_for(tmp_path, anthropic_api_key=API_KEY), listings)) as client:
        def script(decisions=(), pages=(["夏日清凉节", "全场五拆"],)) -> list:
            left = iter(decisions)
            client.app.state.ocr_engine = reader(*pages)
            client.app.state.intent_client, seen = fake_claude(lambda request: claude_reply(next(left)))
            return seen

        script()
        yield SimpleNamespace(client=client, state=client.app.state, old=old, new=new, listings=listings, script=script)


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
    assert record["steps"][0]["saw"] == "读到「夏日清凉节、全场五拆」，还不对：「全场五折」写成了「全场五拆」。"
    assert (record["steps"][1]["did"], record["steps"][1]["yuan"]) == ("换成 new", 0.2)
    assert (fixed["provider"], fixed["prompt"], fixed["scene"]) == ("new", PROMPT, "promo_poster")
    assert fixed["params"] == {"image_size": "720x1280"}  # 这个型号没有 768x1024，挑最接近的竖版，不能变成方的
    assert all(check["passed"] for check in report["checks"] if check["dimension"] == "text")  # 新图的评测顺便存好了
    asked = json.loads(seen[0].content)
    assert "- new（new）：每张 0.20 元。" in asked["messages"][0]["content"] and "- old" not in asked["messages"][0]["content"]


def test_the_same_picture_can_be_repaired_again(studio):
    task_id = finished_picture(studio.client, params='{"image_size": "768x1024"}')
    for wording in (CLEARER, CLEARER + "，字再大一点"):
        studio.script([decide("rewrite", wording), decide("stop")])
        assert start(studio.client, task_id).status_code == 200
        record = ended(studio.client, task_id)
        assert record["status"] == "stopped" and record["error"] == "" and record["steps"][1]["did"] == "换了说法"
    assert [request.params["image_size"] for request in studio.old.requests] == ["768x1024"] * 3  # 型号没换，尺寸照旧


def test_what_is_wrong_is_said_in_words_and_one_wrong_letter_in_ten_still_counts(studio):
    task_id = finished_picture(studio.client)

    def first_look(expected: str, page: list[str]) -> str:
        studio.script([decide("stop")], [page])
        start(studio.client, task_id, expected_text=expected)
        return ended(studio.client, task_id)["steps"][0]["saw"]

    page = ["全场五折", "SUMMER SALE", "AI生成"]  # 最后一处是平台盖的水印，不算图上的字
    assert first_look("全场五折", page) == "读到「全场五折、SUMMER SALE」，还不对：多出了别的字。"
    assert first_look("全场五折", []) == "一个字都没读到，还不对：没找到「全场五折」。"
    long_line = "满三百减五十仅限今天"
    assert "写成了「满三百减五十仅限令天」" in first_look(long_line, ["满三百减五十仅限令天"])
    text = [check for check in studio.client.get(f"/api/tasks/{task_id}/evaluation").json()["evaluation"]["checks"] if check["dimension"] == "text"]
    assert text and all(check["passed"] for check in text)  # 评测的线是九成，这一张算过；自己改的时候不能算


@pytest.mark.parametrize("wanted, page, problem", [
    ("7.9元", ["79元"], "「7.9元」里的「7.9」没写对"), ("立减5%", ["立减5"], "「立减5%」里的「5%」没写对"),
    ("满100减50", ["满100减500"], "「满100减50」里的「50」没写对"), ("10:00开始", ["1000开始"], "「10:00开始」里的「10:00」没写对"),
    ("7.9元", ["7", ".9元"], ""), ("满100减50", ["满 100 减 50"], ""), ("1299元", ["￥1,299元"], ""),
    ("10:00开始", ["10：00 开始"], ""), ("全场五折！", ["全场 五折"], ""), ("夏日·清凉节", ["夏日清凉节"], ""),
])
def test_a_lost_point_in_a_price_is_wrong_but_a_lost_space_or_exclamation_mark_is_not(studio, wanted, page, problem):
    task_id = finished_picture(studio.client)
    studio.script([decide("stop")], [page])
    start(studio.client, task_id, expected_text=wanted)
    first = ended(studio.client, task_id)["steps"][0]
    assert first["passed"] is not bool(problem) and problem in first["saw"], first
    # 评测那边也要判不过，不然「让它自己改到对」的按钮出不来
    checks = studio.client.get(f"/api/tasks/{task_id}/evaluation").json()["evaluation"]["checks"]
    assert any(check["metric"] == "text.target.number_rate" and not check["passed"] for check in checks) is bool(problem)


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


def test_only_finished_pictures_and_only_with_a_key(studio, tmp_path):
    assert start(studio.client, "nope").status_code == 404
    studio.old.error = ProviderError(ErrorKind.PROMPT, "没过审核", retryable=False)
    broken = studio.client.post("/api/tasks", data={"model": "old", "capability": "t2i", "prompt": "猫", "request_id": "broken"}).json()["task"]
    assert start(studio.client, broken["id"]).status_code == 404  # 没出成的，没有图可改
    studio.old.error = None

    task_id = finished_picture(studio.client)
    studio.state.intent_client = None
    refused = start(studio.client, task_id)
    assert refused.status_code == 400 and ".env" in refused.json()["detail"]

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
        return claude_reply(decide("stop"))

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
  clearTimeout() {}, setTimeout: (_, wait) => waits.push(wait), fetch: async () => { if (!page.reply) throw new Error("连不上"); return { json: async () => page.reply }; } };
vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), page);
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


@pytest.mark.skipif(not shutil.which("node"), reason="这台电脑没装 node")
def test_the_page_stops_asking_when_nothing_is_running():
    run = subprocess.run(["node", "-e", PAGE, str(WEB / "repair.js")], capture_output=True, text=True, encoding="utf-8", timeout=30)
    waits = json.loads(run.stdout)
    assert waits["ended"] == [] and len(waits["running"]) == 1
    assert waits["gone"] == waits["behind"] == []  # 后端没有这条记录了，或者早就改完了：不能一直问下去
    assert waits["offline"][0] > waits["running"][0]  # 连不上时问得慢一点


def test_what_the_model_says_is_never_put_on_the_page_as_html():
    for name in ("repair.js", "tasks.js", "ui.js"):
        source = (WEB / name).read_text(encoding="utf-8")
        assert not any(danger in source for danger in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"))
