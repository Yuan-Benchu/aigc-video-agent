"""一次出完：几秒几字、哪个型号接得了、长提示词怎么写怎么查、片子切在哪，和页面走的那几个接口。不联网：大模型和生视频的型号都是假的。"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from itertools import count, cycle, islice
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.intent.claude import IntentError
from app.intent.gpt import GPTClient
from app.main import create_app
from app.providers.base import ParamField, SubmitOutcome
from app.providers.catalog import ModelListing, build_model_listings
from app.providers.fake import FakeProvider
from app.storyboard import onetake_routes
from app.storyboard.onetake import (
    characters, check_prompt, compare_cuts, find_cut_times, misfit, needed_characters, texts_on_screen, usual_seconds,
)
from app.storyboard.onetake_writer import Writer, claude_writer, gpt_writer, write_prompt
from app.tasks.models import Capability
from app.tasks.routes import model_to_json
from tests.evaluation_helpers import pushed_in, textured_frame

WAIT_SECONDS = 15.0
ROOF = 22_000
PROJECT = {
    "brief": "片名：够毛线球\n主角：橘猫", "subject": "橘色的小猫", "style": "写实摄影，暖光", "named": ["毛线球"],
    "shots": [
        {"shot_size": size, "scene": f"橘猫在第{number}处，旁边有毛线球", "motion": "橘猫伸出右爪", "named": ["毛线球"]}
        for number, size in enumerate(("全景", "中景", "近景", "特写"), start=1)
    ],
}
SECONDS = [3, 3, 3, 3]


# ---- 假的大模型 ----

SENTENCE = "橘猫的右爪从胸前抬起往画面右边探出去，肉垫先挨着木地板，毛线球滚了小半圈，尾巴尖跟着翘起来，窗光从左后方扫过背上的短毛，影子往右前方拉长一截"
numbers = count()


def words(length: int) -> str:
    """一段这么长的话。每次从不同的地方开头，免得每一格都一样。"""
    start = next(numbers) * 7 % len(SENTENCE)
    return "".join(islice(cycle(SENTENCE), start, start + length))


class Model:
    """假装成大模型：照回话格式把格子填满，记下每一次问了什么。spoil 能把第一遍的某一格换成别的话。"""

    def __init__(self, name: str = "stub-writer", length: int = 60, spoil: dict | None = None, fixes: bool = True, broken: bool = False, sheet: dict | None = None):
        self.name, self.length, self.spoil, self.fixes, self.broken, self.changes = name, length, spoil or {}, fixes, broken, sheet or {}
        self.asked: list[SimpleNamespace] = []
        self.gate = threading.Event()
        self.gate.set()

    @property
    def writer(self) -> Writer:
        return Writer(self.name, self.ask)

    def ask(self, rules, turns, picture, schema):
        self.gate.wait(WAIT_SECONDS)
        self.asked.append(SimpleNamespace(rules=rules, turns=turns, picture=picture, fields=schema["properties"]))
        if self.broken:
            raise IntentError("没连上。")
        if "shots" in schema["properties"]:
            answer = self._sheet(turns[0], len(schema["properties"]["shots"]["properties"]))
        elif "slots" in schema["properties"]:
            answer = self._again(turns, schema)
        else:
            answer = self._shot(turns[0], schema)
        return answer, {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    def _sheet(self, material: str, shots: int) -> dict:
        spans = [(int(start), int(end)) for start, end in re.findall(r"（(\d+)–(\d+) 秒）", material)]
        return {
            "picture": "橘猫在正中，窗在左后方", "story": "橘猫想够毛线球", "look": "毛一根根看得清",
            "subjects": [{"name": "橘猫", "features": ["橘色短毛", "圆眼睛", "短尾巴"], "details": words(140), "feelings": words(50)}],
            "props": [{"name": "毛线球", "look": words(50), "behaves": words(40)}], "place": words(150), "light": words(100), "axis": words(80),
            "shots": {
                f"shot{number + 1}": {
                    "size": ("全景", "中景", "近景", "特写")[number % 4], "angle": f"第{number + 1}面平视", "trick": f"第{number + 1}种走法", "first": f"开头{number + 1}",
                    "beats": [{"at": float(at), "what": f"橘猫走到第{at}步", "stays": "毛线球停在脚边" if at == 1 else ""} for at in range(*spans[number])],
                    "last": f"结尾{number + 1}",
                } for number in range(shots)
            },
            "pitfalls": ["尾巴只有一条"], "lines": [], **self.changes,
        }

    def _shot(self, task: str, schema: dict) -> dict:
        parts = list(schema["$defs"]["slot"]["properties"])
        shot = int("一二三四五六".index(re.search(r"<you>\n镜头(.)", task)[1])) + 1
        slots = {name: {part: words(self.length) for part in parts} for name in schema["properties"] if name.startswith("slot")}
        for (number, name), text in self.spoil.items():
            if number == shot:
                slots[name] = {part: text if part == parts[0] else "" for part in parts}
        return {"first": words(130), "trick": words(110), **slots, "last": words(120), "sounds": [{"at": 0.5 + 3 * (shot - 1), "what": "爪子落地"}]}

    def _again(self, turns: list[str], schema: dict) -> dict:
        parts = [name for name in schema["properties"]["slots"]["items"]["properties"] if name != "number"]
        wanted = [int(number) for number in re.findall(r"^slot(\d+)：", turns[-1], re.MULTILINE)]
        text = (lambda: words(120)) if self.fixes else (lambda: "画面切到窗外，配乐响起")
        return {"slots": [{"number": number, **{part: text() for part in parts}} for number in wanted], "first": "", "trick": "", "last": ""}


def written(*models: Model, seconds: list[int] = SECONDS, project: dict = PROJECT, roof: int = ROOF, frame=None) -> str:
    return asyncio.run(write_prompt(project, seconds, frame, [model.writer for model in models], roof=roof))["prompt"]


# ---- 几秒几镜，哪个型号接得了 ----


@pytest.mark.parametrize("film_params, expected", [
    ({}, [3, 3, 3, 3]),  # 没说多长，每镜 3 秒
    ({"duration_seconds": 15}, [4, 4, 4, 3]),  # 说了就平摊，加起来正好是他要的
    ({"duration_seconds": 60}, [12, 11, 11, 11]),  # 型号一次最多 45 秒
])
def test_seconds_come_from_what_the_user_asked_for(film_params, expected):
    assert usual_seconds({**PROJECT, "film_params": film_params}, longest=45) == expected


def test_fifteen_seconds_still_counts_as_short():
    assert (needed_characters(15), needed_characters(16)) == (10_000, 20_000)


@pytest.mark.parametrize("total, length, able", [
    (12, 11_700, {"libtv-kling-4-5", "libtv-wan-3", "libtv-happywan"}),
    (30, 21_500, {"libtv-kling-4-5", "libtv-happywan"}),  # 万相出得了 30 秒，可是只收两万字
    (30, 23_000, {"libtv-happywan"}),
    (46, 21_500, set()),
])
def test_only_models_that_take_the_whole_prompt_and_the_whole_length_fit(tmp_path, total, length, able):
    listed = [model_to_json(listing) for listing in build_model_listings(Settings(tmp_path, 1, 60))]
    videos = [model for model in listed if any(item["value"] == "i2v" for item in model["capabilities"]) and model["id"] != "fake"]

    assert {model["id"] for model in videos if not misfit(model, total, length)} == able
    why = {model["id"]: misfit(model, total, length) for model in videos}
    assert "最多收 2,000 字" in why["libtv-minimax-h3"] and "没写明收多少字" not in why.get("bailian-wan3-video", "")


# ---- 写 ----


def test_the_prompt_passes_its_own_check_and_keeps_the_agreed_order():
    model = Model()
    prompt = written(model)

    found = check_prompt(prompt, SECONDS, ["毛线球"])
    assert found["passed"], found["faults"]
    assert found["characters"] >= 10_000 and len(prompt) <= ROOF
    assert prompt.startswith("全片 12 秒，共 4 镜，镜头之间硬切。切镜只有 3 次，在第 3.0 秒、第 6.0 秒、第 9.0 秒")
    marks = ["【主角】", "【道具】", "【4 镜时间表】", "镜头一（0–3 秒）全景", "镜头四（9–12 秒）特写", "【声音】", "【一直要守的】", "【不许出现】"]
    assert [prompt.index(mark) for mark in marks] == sorted(prompt.index(mark) for mark in marks)
    assert prompt.count(" 秒，橘猫走到第") == 12 and "从第 1.0 秒起，毛线球停在脚边。" in prompt  # 第几秒发生什么，照定稿单写进时间表
    assert prompt.count("还是同一个橘猫：橘色短毛；圆眼睛；短尾巴。") == 3  # 换了角度，大特征再说一遍
    assert len(model.asked) == 1 + 4  # 都合格，就不补要


def test_every_shot_is_written_knowing_the_whole_plan_and_both_neighbours(tmp_path):
    frame = tmp_path / "frame.png"
    model = Model()
    written(model, frame=frame)

    sheet, *shots = model.asked
    assert sheet.picture == frame and "写实摄影" in sheet.turns[0] and "用户点名要看到的：毛线球" in sheet.turns[0]
    second = next(asked for asked in shots if "<you>\n镜头二" in asked.turns[0])
    task = second.turns[0]
    assert all(f"第{number}种走法" in task for number in range(1, 5))  # 整张定稿单都在
    assert "前一镜停在：结尾1" in task and "后一镜开头：开头3" in task
    assert "slot3（第 4.0 到 4.5 秒）：橘猫走到第4步。" in task and "slot4（第 4.5 到 5.0 秒）：上一件事接着往下做，别停。" in task
    assert [asked.picture for asked in shots if "<you>\n镜头一" in asked.turns[0]] == [frame] and second.picture is None  # 只有第一镜照着图写


@pytest.mark.parametrize("seconds, step", [([4, 4, 4, 4], "0.25 到 0.5 秒"), ([8, 8, 7, 7], "0.5 到 1.0 秒"), ([12, 11, 11, 11], "44.5 到 45.0 秒")])
def test_longer_than_fifteen_seconds_means_twenty_thousand_and_still_fits_kling(seconds, step):
    prompt = written(Model(length=75), seconds=seconds)

    assert check_prompt(prompt, seconds)["passed"]
    assert characters(prompt) >= 20_000 and len(prompt) <= ROOF  # 多出来的按整句拿掉，不会剩半句
    assert f"\n{step}，" in prompt
    slots = re.findall(r"^\d+(?:\.\d+)? 到 \d+(?:\.\d+)? 秒，(.*)$", prompt, re.MULTILINE)
    assert all(slot.endswith("。") for slot in slots)


def test_bad_cells_are_asked_for_once_more_and_only_those():
    model = Model(spoil={(2, "slot2"): "画面切到窗外", (3, "slot1"): "轻快的配乐响起来"})
    prompt = written(model)

    again = [asked for asked in model.asked if len(asked.turns) > 1]
    assert len(again) == 2 and "切到窗外" not in prompt and "配乐响起来" not in prompt
    assert [re.findall(r"^(\w+)：", asked.turns[-1], re.MULTILINE) for asked in again if "切到窗外" in asked.turns[-1]] == [["slot2"]]
    assert check_prompt(prompt, SECONDS)["passed"]


def test_still_bad_after_the_second_try_is_left_for_people_to_fix():
    model = Model(spoil={(2, "slot2"): "画面切到窗外，橘猫" + SENTENCE * 3}, fixes=False)
    prompt = written(model)

    assert sum(len(asked.turns) > 1 for asked in model.asked) == 1  # 只补要一次
    faults = check_prompt(prompt, SECONDS)["faults"]
    assert [fault["stops"] for fault in faults] == [False] and "画面切到窗外" in faults[0]["words"]


def test_a_sheet_that_reuses_an_angle_or_runs_past_its_shot_is_asked_again():
    model = Model()
    bad = model._sheet("（0–3 秒）（3–6 秒）（6–9 秒）（9–12 秒）", 4)
    bad["shots"]["shot2"] |= {"angle": "第1面平视", "beats": [{"at": 7.0, "what": "橘猫跑了", "stays": ""}]}
    good, answers = model.ask, [bad]
    model.ask = lambda *question: (answers.pop(), {}) if answers else good(*question)

    written(model)
    complaint = model.asked[0].turns[-1]
    assert "shot1 和 shot2 的机位都是" in complaint and "shot2 的 beats 要从第 3 秒写起" in complaint


def test_words_spoken_in_the_film_are_written_once_and_get_enough_time():
    line = {"shot": 1, "who": "奶奶", "words": "猫又钻到沙发底下去了"}
    beats = [{"at": at, "what": what, "stays": ""} for at, what in ((0.0, "橘猫趴下"), (1.0, "奶奶说：“猫又钻到沙发底下去了”"), (2.0, "橘猫回头"))]
    model = Model(sheet={"lines": [line]})
    make = model._sheet
    model._sheet = lambda *given: (answer := make(*given)) | {"shots": answer["shots"] | {"shot1": answer["shots"]["shot1"] | {"beats": beats}}}
    model.spoil = {(1, "slot3"): "奶奶张嘴说“猫又钻到沙发底下去了”" + SENTENCE * 3, (1, "slot4"): "奶奶还在说“猫又钻到沙发底下去了”" + SENTENCE * 3}
    prompt = written(model)

    assert prompt.count("奶奶张嘴说") == 1 and "奶奶还在说" not in prompt  # 抄几遍，它就让人说几遍
    assert "有人说话的" in model.asked[-1].rules and "只有人说的话和看得见的动作" in prompt
    late = [{**beat, "at": 2.5} if beat["at"] == 1.0 else beat for beat in beats[:2]]
    model.asked.clear()
    beats[:] = late
    written(model)
    assert "说得完" in model.asked[1].turns[-1]  # 2.5 秒才开口，3 秒就切了，说不完


def test_a_dead_model_hands_over_and_is_not_waited_for_again():
    dead, alive = Model("dead", broken=True), Model("alive")
    prompt = written(dead, alive)

    assert check_prompt(prompt, SECONDS)["passed"]
    assert (len(dead.asked), len(alive.asked)) == (1, 5)  # 定稿单那一步它就断了，后面四镜不再等它
    with pytest.raises(IntentError, match="没连上"):
        written(Model(broken=True))


def test_words_meant_for_the_screen_are_kept_out_and_listed():
    project = {**PROJECT, "shots": [{**PROJECT["shots"][0], "scene": "手机屏幕上显示“别回头”，画面出现字幕「点击购买」"}, *PROJECT["shots"][1:]]}
    model = Model()
    prompt = written(model, project=project)

    assert texts_on_screen(project) == ["别回头", "点击购买"]
    assert "不画的字：别回头、点击购买" in model.asked[0].turns[0] and "别回头" not in prompt


def test_both_vendors_get_the_picture_and_the_same_format(tmp_path):
    picture = tmp_path / "frame.png"
    cv2.imencode(".png", textured_frame(1))[1].tofile(str(picture))
    seen = []

    def openai(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": '{"story": "好"}'}]}], "usage": {}})

    schema = {"type": "object", "properties": {"story": {"type": "string"}}, "required": ["story"], "additionalProperties": False}
    gpt = gpt_writer(GPTClient("k", transport=httpx.MockTransport(openai)), "gpt-x")
    assert gpt.ask("规矩", ["材料", "上一版", "改这里"], picture, schema)[0] == {"story": "好"}
    assert seen[0]["input"][0]["content"][0]["image_url"].startswith("data:image/jpeg;base64,")
    assert [turn["role"] for turn in seen[0]["input"]] == ["user", "assistant", "user"] and seen[0]["text"]["format"]["schema"] == schema

    def create(**request):
        seen.append(request)
        reply = SimpleNamespace(content=[SimpleNamespace(type="text", text='{"story": "好"}')], stop_reason=stop, usage=SimpleNamespace(input_tokens=1, output_tokens=2))
        return reply

    claude = claude_writer(SimpleNamespace(messages=SimpleNamespace(create=create)), "claude-haiku-5-5")
    stop = "end_turn"
    assert claude.ask("规矩", ["材料"], picture, schema)[0] == {"story": "好"}
    assert seen[1]["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg" and seen[1]["output_config"]["format"]["schema"] == schema
    stop = "max_tokens"
    with pytest.raises(IntentError, match="截断"):
        claude.ask("规矩", ["材料"], None, schema)


# ---- 查 ----


@pytest.fixture(scope="module")
def good() -> str:
    return written(Model())


@pytest.mark.parametrize("old, new, complaint", [
    ("全片 12 秒", "全片 13 秒", "开头写的是全片 13 秒"),
    ("镜头二（3–6 秒）", "镜头二（3–7 秒）", "每一镜的标题对不上"),
    ("在第 3.0 秒、第 6.0 秒", "在第 3.0 秒、第 6.5 秒", "切镜的时刻对不上"),
    ("除了第 3.0、6.0", "除了第 3.0、5.0", "切镜的时刻对不上"),
    ("6.0–9.0 秒，", "6.0–8.0 秒，", "时间表对不上"),
    ("\n4.0 到 4.5 秒，", "\n4.0 到 4.4 秒，", "写到第 4.4 秒断了"),
    ("全片 12 秒，共 4 镜", "整条十二秒四个镜头", "没写明全片几秒"),
])
def test_one_wrong_moment_anywhere_stops_it(good, old, new, complaint):
    assert old in good
    faults = check_prompt(good.replace(old, new, 1), SECONDS)["faults"]
    assert any(fault["stops"] and complaint in fault["words"] for fault in faults), faults


def test_too_short_stops_it_but_doubtful_wording_only_warns(good):
    short = check_prompt(good[:3000], SECONDS)
    assert short["faults"][0]["stops"] and "至少要写 10,000 字" in short["faults"][0]["words"]

    extra = "\n4.0 到 4.5 秒，画面切到窗外，轻快的配乐响起，墙上写着“欢迎”，"
    warned = check_prompt(good.replace("\n4.0 到 4.5 秒，", extra, 1), SECONDS, ["毛线球", "蓝色热气球"])
    assert not warned["passed"] and not any(fault["stops"] for fault in warned["faults"])
    said = "".join(fault["words"] for fault in warned["faults"])
    assert all(piece in said for piece in ("画面切到窗外", "轻快的配乐响起", "墙上写着“欢迎”", "你点名的「蓝色热气球」没写到"))


# ---- 对切点 ----


def test_cuts_are_compared_one_by_one():
    assert compare_cuts([3, 6, 9], [3.0, 6.1, 9.0])["words"] == \
        "计划切 3 刀：3.0、6.0、9.0 秒；实际切了 3 刀：3.0、6.1、9.0 秒。每一刀都在计划的地方，最多差 0.1 秒。"
    off = compare_cuts([3, 6, 9], [3.0, 4.2, 9.4])
    assert (off["passed"], off["missed"], off["extra"]) == (False, [6], [4.2])
    assert "6.0 秒那一刀没看到。多切了 1 刀，在 4.2 秒。" in off["words"]
    assert compare_cuts([3], [])["words"] == "计划切 1 刀：3.0 秒；实际没看到切。3.0 秒那一刀没看到。"
    assert compare_cuts([], [])["passed"] and compare_cuts([], [])["words"] == "计划不切；实际没看到切。"


def clip_bytes(path, starts=(0, 3, 6, 9), total=12, fps=8) -> bytes:
    """一段真的 mp4：每到 starts 里的一秒就换一张完全不同的画面。"""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (240, 240))
    pictures = [textured_frame(seed) // np.array([1 + seed % 2, 1 + seed % 3, 1], dtype=np.uint8) for seed in range(1, len(starts) + 1)]
    for index in range(total * fps):
        writer.write(pictures[sum(index >= start * fps for start in starts) - 1])
    writer.release()
    return path.read_bytes()


def test_cuts_are_counted_in_a_real_file(tmp_path):
    clip_bytes(tmp_path / "clip.mp4")
    assert find_cut_times(tmp_path / "clip.mp4") == [3.0, 6.0, 9.0]


def test_a_whip_pan_a_white_flash_and_a_sudden_push_in_are_not_cuts(tmp_path):
    """镜头飞快地扫过去，中间每一帧都和上一帧大不一样；闪一下白又回到原来的画面；推近的时候跳了一格。都不是切，最后真切的那一刀才是。"""
    wall = np.hstack([textured_frame(seed) for seed in range(16)])
    eased = [step * step * (3 - 2 * step) for step in np.linspace(0, 1, 40)]  # 慢慢起、慢慢停，中间一帧扫过大半个画面
    pan = [wall[:, round(3600 * way):][:, :240] for way in eased]
    white = np.full_like(pan[0], 255)
    frames = [pan[0]] * 10 + pan + [pan[-1]] * 10 + [white] * 2 + [pan[-1]] * 10 + [pushed_in(pan[-1], 1.3)] * 10 + [textured_frame(99)] * 10
    writer = cv2.VideoWriter(str(tmp_path / "pan.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (240, 240))
    for frame in frames:
        writer.write(frame)
    writer.release()
    assert find_cut_times(tmp_path / "pan.mp4") == [8.2]


# ---- 页面走的那几个接口 ----


class Kling:
    """假的生视频型号：收得下长提示词，交上去就回一段切了三刀的片子。"""

    name, label, cost_note = "stub-kling", "假可灵（480p 每秒 12 积分）", "按积分收"
    capabilities = frozenset({Capability.IMAGE_TO_VIDEO})
    yuan_per_second: dict[str, float] = {}
    yuan_per_image = 0.0
    credits_per_second = {"480p": 12, "1080p": 40}
    prompt_limit = 22_000

    def __init__(self, clip: bytes) -> None:
        self.clip, self.taken = clip, []

    def supports_seed(self, capability) -> bool:
        return False

    def param_fields(self, capability):
        return ParamField("resolution", "清晰度", ("480p", "1080p"), "480p"), ParamField("duration", "时长（秒）", tuple(range(3, 46)), 5)

    async def submit(self, request) -> SubmitOutcome:
        self.taken.append(request)
        return SubmitOutcome(raw_request={}, raw_response={}, result_bytes=self.clip, result_extension="mp4")


class Short(Kling):
    """只收两千字的那种。"""

    name, label, prompt_limit = "stub-short", "假短稿（768P 每秒 14 积分）", 2_000


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """开着的平台、假可灵、假大模型，和一个挑好了首帧的 4 镜项目。"""
    kling, model = Kling(clip_bytes(tmp_path / "made.mp4")), Model()
    monkeypatch.setattr(onetake_routes, "_writers", lambda state: [model.writer])
    settings = Settings(data_dir=tmp_path / "data", poll_interval_seconds=0.05, task_deadline_seconds=60.0)
    with TestClient(create_app(settings, [ModelListing(FakeProvider()), ModelListing(kling), ModelListing(Short(b""))])) as client:
        lines = "\n".join(f"橘猫在第{number}处，旁边有毛线球 | 橘猫伸出右爪" for number in range(1, 5))
        project = client.post("/api/storyboards", data={"brief": "橘猫够毛线球", "mode": "manual", "shots_text": lines}).json()["storyboard"]
        root = f"/api/storyboards/{project['id']}"
        client.post(f"{root}/shots/1/candidates", data={"model": "fake", "count": 1, "request_id": "image"})
        yield SimpleNamespace(client=client, root=root, id=project["id"], kling=kling, model=model, settings=settings)


def pick_first_frame(studio) -> str:
    task_id = until(lambda: next((task["id"] for task in shot_one(studio)["candidates"] if task["status"] == "succeeded"), None))
    studio.client.post(f"{studio.root}/shots/1/select", data={"task_id": task_id})
    return task_id


def shot_one(studio) -> dict:
    return studio.client.get(studio.root).json()["storyboard"]["shots"][0]


def until(ready):
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        if found := ready():
            return found
        time.sleep(0.03)
    raise AssertionError("没在期限内等到")


def look(studio) -> dict:
    return studio.client.get(f"{studio.root}/onetake").json()["onetake"]


def write_it(studio, request_id: str = "write-1") -> dict:
    started = studio.client.post(f"{studio.root}/onetake/prompt", data={"request_id": request_id})
    assert started.status_code == 200, started.text
    return until(lambda: (view := look(studio))["writing"]["status"] != "running" and view)


def make_it(studio, request_id: str = "video-1", model: str = "stub-kling", seen: dict | None = None):
    """seen 是点头的那一页上画着的样子，不给就是最新的。"""
    fields = {"model": model, "request_id": request_id, "params": '{"resolution": "480p"}', "order_mark": (seen or look(studio))["order_mark"]}
    return studio.client.post(f"{studio.root}/onetake/video", data=fields)


def save_it(studio, prompt: str, seen: dict):
    """在画着 seen 的那一页上，把提示词改成 prompt 存回去。"""
    return studio.client.put(f"{studio.root}/onetake", data={"prompt": prompt, "replaces": seen["prompt_mark"]})


def test_from_one_picture_to_a_film_whose_cuts_are_checked(studio):
    before = look(studio)
    assert (before["seconds"], before["cuts"], before["needed"], before["first_frame"]) == ([3, 3, 3, 3], [3, 6, 9], 10_000, None)
    assert studio.client.post(f"{studio.root}/onetake/prompt", data={"request_id": "early"}).json()["detail"].startswith("先给镜头 1 挑一张图")

    frame = pick_first_frame(studio)
    view = write_it(studio)
    assert view["check"]["passed"] and view["writing"]["models"] == ["stub-writer"] and view["first_frame"]["id"] == frame
    assert {item["id"]: bool(item["why_not"]) for item in view["models"]} == {"fake": False, "stub-kling": False, "stub-short": True}

    made = make_it(studio)
    assert made.status_code == 200 and made.json()["created"] is True, made.text
    studio.client.put(f"{studio.root}/onetake", data={"seconds": "[2, 4, 4, 2]"})  # 交了以后又改秒数，核对还照交的时候的
    video = until(lambda: next((video for video in look(studio)["videos"] if "cut_check" in video), None))
    assert video["cut_check"]["passed"] and video["cut_check"]["actual"] == video["cut_check"]["planned"] == [3, 6, 9]
    sent = studio.kling.taken[0]
    assert (sent.prompt, sent.params) == (view["prompt"], {"resolution": "480p", "duration": 12})  # 全文照交，几秒由每一镜加起来
    assert sent.input_image_path and video["task"]["capability"] == "i2v"


def test_a_clip_that_cannot_be_counted_says_so_once(studio, monkeypatch):
    """数不成就写出来，不停在「正在数」，也不每看一眼页面就重数一遍。"""
    tried = []

    def broken(path):
        tried.append(path)
        raise ValueError("画面读不出来")

    monkeypatch.setattr(onetake_routes, "find_cut_times", broken)
    pick_first_frame(studio)
    write_it(studio)
    make_it(studio)
    video = until(lambda: next((video for video in look(studio)["videos"] if "cut_check" in video), None))
    assert video["cut_check"] == {"words": "切镜头没数成：画面读不出来", "passed": None}
    look(studio)
    assert len(tried) == 1


def test_the_same_click_never_asks_or_pays_twice(studio):
    pick_first_frame(studio)
    write_it(studio)
    asked = len(studio.model.asked)
    assert write_it(studio)["check"]["passed"] and len(studio.model.asked) == asked  # 断网又发了一遍

    first, second = make_it(studio), make_it(studio)
    assert (first.json()["created"], second.json()["created"]) == (True, False)
    until(lambda: studio.kling.taken)
    assert len(studio.kling.taken) == 1 and len(look(studio)["videos"]) == 1


def test_writing_goes_on_without_the_page_and_never_overwrites_other_edits(studio):
    pick_first_frame(studio)
    studio.model.gate.clear()
    client, root = studio.client, studio.root
    started = client.post(f"{root}/onetake/prompt", data={"request_id": "a"}).json()["onetake"]
    assert started["writing"]["status"] == "running"
    again = client.post(f"{root}/onetake/prompt", data={"request_id": "b"}).json()["onetake"]  # 刷新页面又点了一下：接着等同一次
    assert again["writing"]["request_id"] == "a"
    assert client.put(f"{root}/onetake", data={"prompt": "x"}).status_code == 409
    client.put(f"{root}/shots/3", data={"scene": "橘猫翻身，旁边有毛线球", "motion": "打滚"})  # 等的时候改了别的镜头
    studio.model.gate.set()

    view = until(lambda: (seen := look(studio))["writing"]["status"] == "done" and seen)
    assert len(studio.model.asked) == 5 and view["check"]["passed"]
    assert client.get(root).json()["storyboard"]["shots"][2]["motion"] == "打滚"
    client.put(f"{root}/shots/2", data={"scene": "橘猫换了地方", "motion": "跳"})
    assert "还是照改之前的写的" in look(studio)["out_of_date"]


def test_nothing_is_sent_until_the_prompt_and_the_model_both_fit(studio):
    pick_first_frame(studio)
    assert "还没有提示词" in make_it(studio).json()["detail"]
    prompt = write_it(studio)["prompt"]
    client, root = studio.client, studio.root

    refused = make_it(studio, "short", "stub-short")
    assert refused.status_code == 400 and "最多收 2,000 字" in refused.json()["detail"] and "接得了的有：假可灵" in refused.json()["detail"]

    changed = client.put(f"{root}/onetake", data={"seconds": "[3, 3, 3, 5]"}).json()["onetake"]
    assert (changed["total"], changed["cuts"]) == (14, [3, 6, 9]) and changed["check"]["faults"][0]["stops"]
    assert "提示词还不能交" in make_it(studio, "late").json()["detail"]
    for seconds in ("[3, 3, 3]", "[3, 3, 3, 0]", "[15, 15, 15, 15]", "三秒"):
        assert client.put(f"{root}/onetake", data={"seconds": seconds}).status_code == 400

    client.put(f"{root}/onetake", data={"seconds": "[3, 3, 3, 3]"})
    edited = save_it(studio, prompt.replace("橘猫", "小橘", 1).replace("\n", "\r\n"), look(studio)).json()["onetake"]
    assert edited["changed"] and edited["check"]["passed"] and "\r" not in edited["prompt"]  # 网页的表单会把换行变成两个字符
    assert studio.kling.taken == []


def test_what_goes_out_is_what_the_page_showed(studio):
    """两个标签页：这一页的确认框写着 12 秒，那一页改成了 20 秒。照这一页点头的交，就会多扣，所以不交。"""
    first = pick_first_frame(studio)
    shown = write_it(studio)
    client, root = studio.client, studio.root

    client.put(f"{root}/onetake", data={"seconds": "[5, 5, 5, 5]"})
    longer = write_it(studio, "write-2")
    assert (shown["total"], longer["total"]) == (12, 20) and longer["check"]["passed"]
    refused = make_it(studio, seen=shown)
    assert refused.status_code == 409 and "没有扣" in refused.json()["detail"]
    assert client.post(f"{root}/onetake/video", data={"model": "stub-kling", "request_id": "bare"}).status_code == 422  # 不说看到的是哪一份，也不交

    save_it(studio, longer["prompt"].replace("橘猫", "小橘", 1), longer)
    assert make_it(studio, seen=longer).status_code == 409  # 提示词换过
    latest = look(studio)
    client.post(f"{root}/shots/1/candidates", data={"model": "fake", "count": 1, "request_id": "another"})
    other = until(lambda: next((task["id"] for task in shot_one(studio)["candidates"] if task["status"] == "succeeded" and task["id"] != first), None))
    client.post(f"{root}/shots/1/select", data={"task_id": other})
    assert make_it(studio, seen=latest).status_code == 409 and studio.kling.taken == []  # 首帧换过

    assert make_it(studio).json()["created"]
    assert until(lambda: studio.kling.taken)[0].params["duration"] == 20


def test_an_old_copy_never_replaces_a_newer_one(studio):
    """两个标签页改同一份提示词：后存的那一页要是照旧的改的，先不存，由人来定留哪份。"""
    pick_first_frame(studio)
    old = write_it(studio)
    new = write_it(studio, "write-2")["prompt"] + "新"
    assert save_it(studio, new, look(studio)).status_code == 200

    late = save_it(studio, old["prompt"] + "补", old)
    assert late.status_code == 409 and look(studio)["prompt"] == new
    assert save_it(studio, new, old).status_code == 200  # 存成了、回音丢了，照原样再点一次
    assert save_it(studio, old["prompt"] + "补", look(studio)).json()["onetake"]["prompt"] == old["prompt"] + "补"  # 人选了用这一份


def test_your_own_words_count_as_changed_and_can_be_cleared(studio, good):
    pick_first_frame(studio)
    studio.model.broken = True
    write_it(studio)  # 大模型没写成
    pasted = save_it(studio, good, look(studio)).json()["onetake"]
    assert pasted["changed"]  # 所以再点「再写一遍」会先问一声
    studio.model.broken = False
    assert not write_it(studio, "write-2")["changed"]

    cleared = save_it(studio, "", look(studio)).json()["onetake"]
    assert (cleared["prompt"], cleared["check"], cleared["changed"]) == ("", None, False)
    assert studio.client.put(f"{studio.root}/onetake", data={"seconds": "[3, 3, 3, 3]"}).json()["onetake"]["prompt"] == ""


def test_a_restart_in_the_middle_of_writing_says_so(studio):
    pick_first_frame(studio)
    path = studio.settings.storyboards_dir / f"{studio.id}.json"
    project = json.loads(path.read_text(encoding="utf-8"))
    project["onetake"] = {"writing": {"request_id": "old", "status": "running", "at": 0, "words": "写到一半"}}
    path.write_text(json.dumps(project), encoding="utf-8")

    assert look(studio)["writing"]["status"] == "failed" and "重启" in look(studio)["writing"]["error"]
    assert write_it(studio, "new")["check"]["passed"]


def test_a_failed_write_is_told_and_can_be_tried_again(studio):
    pick_first_frame(studio)
    studio.model.broken = True
    assert write_it(studio)["writing"] | {"at": 0} == {"request_id": "write-1", "status": "failed", "at": 0, "words": "正在开始…", "error": "没连上。"}
    studio.model.broken = False
    assert write_it(studio, "write-2")["check"]["passed"]


def test_without_a_key_people_can_still_paste_their_own(studio, monkeypatch, good):
    monkeypatch.setattr(onetake_routes, "_writers", lambda state: [])
    pick_first_frame(studio)
    refused = studio.client.post(f"{studio.root}/onetake/prompt", data={"request_id": "a"})
    assert refused.status_code == 400 and "OPENAI_API_KEY" in refused.json()["detail"]
    pasted = studio.client.put(f"{studio.root}/onetake", data={"prompt": good}).json()["onetake"]
    assert pasted["check"]["passed"] and not pasted["can_write"] and make_it(studio).json()["created"]
    assert studio.client.get("/api/storyboards/nope/onetake").status_code == 404


def test_seconds_written_in_the_storyboard_are_used_first():
    from app.storyboard.onetake import usual_seconds

    shots = [{"seconds": 5.0}, {"seconds": 2.0}, {"seconds": 3.0}]
    assert usual_seconds({"shots": shots, "film_params": {"duration_seconds": 30}}, longest=15) == [5, 2, 3]
    assert sum(usual_seconds({"shots": shots}, longest=6)) <= 6  # 一次出不了这么长，照旧平摊
    assert usual_seconds({"shots": [{}, {}]}, longest=15) == [3, 3]  # 老项目没写秒数
