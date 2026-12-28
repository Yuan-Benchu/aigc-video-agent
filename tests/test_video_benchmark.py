"""视频的场景评测：先算要多少钱、重跑不重复收、长提示词交给谁、失败怎么算、字要每一帧都对、发布只动视频的那几行。不联网。

平台是真的，跑在测试进程里；出图出视频的型号、认字程序、看图模型都是假的。
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.benchmark.store import BenchmarkStore
from app.evaluation.media import read_image
from app.evaluation.thresholds import load_rules
from app.main import create_app
from app.providers.base import ProviderError, QueryOutcome, RemoteState, SubmitOutcome, SubmitUncertainError
from app.providers.catalog import ModelListing
from app.providers.bailian import HappyWanVideoProvider, Wan3VideoProvider
from app.providers.openai_images import GPT_IMAGE_2_LOW, OpenAIImageProvider
from app.providers.siliconflow import MiniMaxH3VideoProvider
from app.tasks.models import ErrorKind
from scripts import report_benchmark as report
from scripts import run_video_benchmark as run
from tests.evaluation_helpers import box, textured_frame
from tests.test_intent import settings_for

WORDS = "全场五折"
WAN, HAPPY, H3 = run.MODELS
PROVIDERS = (Wan3VideoProvider("k", "w"), HappyWanVideoProvider("k", "w"), MiniMaxH3VideoProvider("k"))
LONG_PROMPTS = run.LONG_PROMPTS  # 真的那六份。下面的用例会把脚本里的这个位置换成临时的
CHECKLIST = ["罐子转了吗？", "水珠往下滑了吗？", "镜头推近了吗？", "背景一直是蓝色吗？"]
QUESTION = {"level": "简单", "topic": "饮料", "expected_texts": [WORDS], "checklist": CHECKLIST, "aspect": "9:16"}
BANK = {"version": "v1", "capability": "i2v", "seconds": 5, "scenes": {"ecommerce_ad": [
    {"id": "ad-1", "first_frame": f"竖版，一罐汽水，上面写「{WORDS}」", "motion": "罐子慢慢转半圈，水珠往下滑", **QUESTION},
    {"id": "ad-2", "first_frame": f"竖版，一双球鞋，上面写「{WORDS}」", "motion": "鞋子落到台面上，鞋带晃一下", **QUESTION},
]}}
TALL = cv2.resize(textured_frame(), (1024, 1536))  # GPT Image 2 最窄只出 2:3


class FakeModel:
    """顶着真型号的名字、参数和价钱，在本机马上出结果。asked 记下真的交上来的每一次，errors 里排着的失败先用掉。"""

    def __init__(self, real, result: bytes, extension: str) -> None:
        self.name, self.label, self.cost_note, self.capabilities = real.name, real.label, real.cost_note, real.capabilities
        self.yuan_per_second, self.yuan_per_image = real.yuan_per_second, real.yuan_per_image
        self.supports_seed, self.param_fields = real.supports_seed, real.param_fields
        self.credits_per_second, self.prompt_limit = getattr(real, "credits_per_second", {}), getattr(real, "prompt_limit", 0)
        self.not_ready = ""
        self.asked, self.errors = [], []
        self._outcome = SubmitOutcome({}, {}, result_bytes=result, result_extension=extension)

    async def submit(self, request) -> SubmitOutcome:
        self.asked.append(request)
        if self.errors:
            raise self.errors.pop(0)
        return self._outcome


def clip_bytes(path) -> bytes:
    """一秒钟的短片，画面和首帧一样，一直不动：稳不稳、和首帧像不像都能过。"""
    frame = cv2.resize(run.cut_to(TALL, "9:16"), (270, 480))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (270, 480))
    for _ in range(24):
        writer.write(frame)
    writer.release()
    return path.read_bytes()


@pytest.fixture
def bench(tmp_path, monkeypatch):
    clip = clip_bytes(tmp_path / "clip.mp4")
    painter = FakeModel(OpenAIImageProvider(GPT_IMAGE_2_LOW, "k"), cv2.imencode(".png", TALL)[1].tobytes(), "png")
    wan, happy, h3 = (FakeModel(provider, clip, "mp4") for provider in PROVIDERS)
    settings, judged = settings_for(tmp_path / "data"), []

    def judge(client, instructions, content, schema):
        judged.append(content)
        usage = {"input_tokens": 3000, "output_tokens": 200}
        if "better" in schema["properties"]:
            return {"why": "", "better": "A"}, usage  # 只认排在前面的那一段
        return {"answers": [True] * 4, "broken": False, "broken_what": "", "texts": {key: [WORDS] for key in run.FRAME_KEYS}}, usage

    (tmp_path / "video_prompts.json").write_text(json.dumps(BANK, ensure_ascii=False), encoding="utf-8")
    with TestClient(create_app(settings, [ModelListing(model) for model in (painter, wan, happy, h3)])) as client:
        client.app.state.ocr_engine = lambda frame: [box(WORDS)]
        for name, fake in {
            "httpx": SimpleNamespace(Client=lambda **_: nullcontext(client)), "POLL_SECONDS": 0.01, "ask_judge": judge, "build_client": lambda key: None,
            "build_rapidocr_engine": lambda: client.app.state.ocr_engine, "load_checked": dict,
            "PROMPTS_PATH": tmp_path / "video_prompts.json", "LONG_PROMPTS": tmp_path / "video_prompts", "DOCS": tmp_path, "SCOREBOARD_PATH": tmp_path / "scoreboard.json",
        }.items():
            monkeypatch.setattr(run, name, fake)
        yield SimpleNamespace(
            settings=settings, docs=tmp_path, painter=painter, wan=wan, happy=happy, h3=h3, judged=judged, client=client,
            store=BenchmarkStore(settings.data_dir / "benchmark"),
        )


# ---- 花钱 ----

def test_the_bill_comes_first_and_a_small_budget_stops_everything(bench, capsys):
    with pytest.raises(SystemExit, match="先跑 frames：ad-1、ad-2"):
        run.generate(bench.settings, 0, 9999)
    run.draw_frames(bench.settings, 0)
    assert "要出 2 张首帧，按价目表约 0.08 元" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="超过了 10.9 元的上限，没有开始"):
        run.generate(bench.settings, 0, 10.9)
    told = capsys.readouterr().out
    assert "要出 6 段，按价目表一共约 11.00 元" in told  # 2 道题 × 5 秒 ×（0.3 ＋ 0.3 ＋ 0.5）
    assert all(f"{model}：2 段，{yuan} 元" in told for model, yuan in ((WAN, "3.00"), (HAPPY, "3.00"), (H3, "5.00")))
    assert bench.wan.asked == bench.happy.asked == bench.h3.asked == []

    run.generate(bench.settings, 0, 11)
    for model, resolution in ((bench.wan, "480P"), (bench.happy, "480P"), (bench.h3, "480p")):  # 清晰度每次都写明：万相不写就是 1080P，贵三倍
        assert all((request.params["resolution"], request.params["duration"]) == (resolution, 5) for request in model.asked) and len(model.asked) == 2
    first, *others = (read_image(model.asked[0].input_image_path) for model in (bench.wan, bench.happy, bench.h3))
    assert first.shape == (1536, 864, 3) and all(np.array_equal(first, other) for other in others)  # 裁成 9:16，三家拿到的是同一张


def test_nothing_starts_until_every_model_can_be_used(bench):
    run.draw_frames(bench.settings, 0)
    bench.happy.not_ready = "还差一步"
    with pytest.raises(SystemExit, match="现在用不了.*HappyWan"):
        run.generate(bench.settings, 0, 11)
    assert bench.client.get("/api/tasks").json()["tasks"][0]["capability"] == "t2i"  # 只有首帧，没留下失败的视频任务


def test_the_long_prompt_goes_to_whoever_can_take_it(bench, capsys):
    """收不下全文的交完整的第一部分，连它也收不下的交短的那句，都不从中间截断；裁判对着看的一直是短的那句。"""
    bench.happy.prompt_limit = 2_000  # 现在考的三家都收得下第一部分，这里装作有一家收不下
    first_part = "罐子慢慢转半圈。" * 600
    whole = f"{first_part}\n\n{run.DETAILS_FROM}\n" + "罐身上的水珠一颗一颗往下滑。" * 500
    bench.docs.joinpath("video_prompts").mkdir()
    written_out = bench.docs / "video_prompts" / "ad-1.txt"
    written_out.write_text(whole + "\n", encoding="utf-8")
    motions = [item["motion"] for item in BANK["scenes"]["ecommerce_ad"]]
    run.draw_frames(bench.settings, 0)
    run.generate(bench.settings, 0, 300)

    sent = {model: [request.prompt for request in model.asked] for model in (bench.wan, bench.h3, bench.happy)}
    assert sent == {bench.wan: [whole, motions[1]], bench.h3: [first_part, motions[1]], bench.happy: motions}  # 第二道题没写长的
    told = capsys.readouterr().out
    assert "它最多收 7,000 字，全文交不了，这几道交完整的第一部分：ad-1\n" in told
    assert "它最多收 2,000 字，全文交不了，这几道交题库里短的那句：ad-1\n" in told and told.count("交不了") == 2
    run.review(bench.settings, 0)
    assert {content[1]["text"].split("\n")[0] for content in bench.judged} == {f"要求：{motion}" for motion in motions}

    written_out.write_text(whole.replace("水珠", "水滴"), encoding="utf-8")  # 只改了后面的细则：照旧全文出的作废，只收第一部分、短句的两家不受影响
    with pytest.raises(SystemExit, match="没有开始"):
        run.generate(bench.settings, 0, 1.4)
    run.generate(bench.settings, 0, 1.5)
    assert (len(bench.wan.asked), len(bench.h3.asked), len(bench.happy.asked)) == (3, 2, 2)


def test_every_model_in_the_exam_takes_at_least_the_whole_first_part_at_the_same_size():
    """六道题的长提示词，万相、HappyWan 收得下全文，H3 收得下完整的第一部分；清晰度都是 480P 那一档。"""
    long_ones = [path.read_text(encoding="utf-8").strip() for path in sorted(LONG_PROMPTS.glob("*.txt"))]
    first_parts = [text.split(run.DETAILS_FROM)[0].strip() for text in long_ones]
    wan, happy, h3 = (provider.prompt_limit for provider in PROVIDERS)
    assert len(long_ones) == 6 and all(len(part) < len(text) <= min(wan, happy) for part, text in zip(first_parts, long_ones))
    assert all(5_000 <= len(part) <= h3 for part in first_parts)
    assert {resolution.upper() for resolution in run.MODELS.values()} == {"480P"}


def test_running_it_again_never_pays_twice(bench):
    def asked() -> tuple:
        return tuple(len(model.asked) for model in (bench.painter, bench.wan, bench.happy, bench.h3))

    run.draw_frames(bench.settings, 0)
    run.generate(bench.settings, 0, 300)
    before = bench.store.samples()
    (bench.settings.data_dir / "benchmark" / "samples.json").unlink()  # 出到一半断了，还没来得及记下来
    run.generate(bench.settings, 0, 300)
    assert asked() == (2, 2, 2, 2) and bench.store.samples().keys() == before.keys()
    run.draw_frames(bench.settings, 0)
    run.generate(bench.settings, 0, 0)  # 都有了：一分钱不用，也什么都不交
    assert asked() == (2, 2, 2, 2)

    run.draw_frames(bench.settings, 0, "ad-1")  # 首帧重出，只有这道题的视频跟着重出
    with pytest.raises(SystemExit, match="没有开始"):
        run.generate(bench.settings, 0, 5.4)
    run.generate(bench.settings, 0, 5.5)
    after = bench.store.samples()
    assert asked() == (3, 3, 3, 3)
    assert {key for key in after if after[key]["file"] != before[key]["file"]} == {key for key in after if key.startswith("ad-1/")}


def test_a_failed_clip_counts_but_an_empty_account_gets_another_try(bench, capsys):
    run.draw_frames(bench.settings, 0)
    bench.wan.errors = [ProviderError(ErrorKind.MODEL_LIMIT, "模型生成失败", retryable=False)]
    bench.happy.errors = [ProviderError(ErrorKind.PROVIDER, "账户余额不足", retryable=False)]
    run.generate(bench.settings, 0, 300)
    failed = {sample["model"]: sample for sample in bench.store.samples().values() if sample["status"] == "failed"}
    assert set(failed) == {WAN, HAPPY} and all(not sample["usable"] and sample["yuan"] == 0 for sample in failed.values())
    assert f"再重跑 generate：{failed[HAPPY]['id']}\n" in capsys.readouterr().out  # 只点余额不够的那一段

    run.generate(bench.settings, 0, 1.5)  # 充了钱再跑：只补这一段。万相自己没生成出来的，不给第二次机会
    assert len(bench.wan.asked) == 2 and len(bench.happy.asked) == 3
    run.review(bench.settings, 0)
    run.compare(bench.settings)
    run.publish(bench.settings)
    rows = {row["model"]: row for row in json.loads((bench.docs / "scoreboard.json").read_text(encoding="utf-8"))["rows"]}
    assert (rows[WAN]["samples"], rows[WAN]["failed"], rows[WAN]["usable"], rows[WAN]["yuan_per_usable"]) == (2, 1, 1, 1.5)
    assert (rows[HAPPY]["samples"], rows[HAPPY]["failed"], rows[HAPPY]["usable"], rows[HAPPY]["yuan_each"]) == (2, 0, 2, 1.5)


@pytest.mark.parametrize("status, kind, attempt", [
    ("succeeded", None, 0), ("failed", "model_limit", 0), ("failed", "prompt", 0), ("failed", "provider", 4), ("failed", "network", 4),
    ("timeout", "provider", 3),  # 还用原来的编号：平台只再问一次对方，不重新生成
    ("submit_unknown", "network", 3),  # 也是原来的编号：平台去对方那边找一遍，不重新交
])
def test_who_gets_another_try(status, kind, attempt):
    assert run.next_attempt({"status": status, "error_kind": kind, "attempt": 3}) == attempt
    assert run.next_attempt(None) == 1


def test_a_first_frame_that_never_answered_is_not_paid_for_again_unless_asked(bench, capsys):
    bench.painter.errors = [SubmitUncertainError("没有回音")]
    run.draw_frames(bench.settings, 0)
    run.draw_frames(bench.settings, 0)
    assert len(bench.painter.asked) == 2 and "加 --redo ad-" in capsys.readouterr().out  # 两道题各交过一次
    lost = next(name for name, frame in run.read_json(run.frames_path(bench.settings)).items() if frame["status"] == "submit_unknown")
    run.draw_frames(bench.settings, 0, lost)
    assert len(bench.painter.asked) == 3 and len(run.ready_frames(bench.settings, run.load_bank())) == 2


def test_a_clip_lost_on_the_way_is_found_by_running_again_not_paid_for_again(bench):
    run.draw_frames(bench.settings, 0)
    bench.wan.errors = [SubmitUncertainError("没有回音")]
    there = []  # 对方那边有没有这一条

    async def look_again(task_id: str) -> str:
        if not there:
            raise ProviderError(ErrorKind.NETWORK, "没有这一条", retryable=False)
        return there[0]

    async def query(provider_task_id: str) -> QueryOutcome:
        return QueryOutcome(RemoteState.SUCCEEDED, result_bytes=bench.wan._outcome.result_bytes, result_extension="mp4")

    bench.wan.look_again, bench.wan.query = look_again, query
    for found, status in ((None, "submit_unknown"), (None, "submit_unknown"), ("remote-1", "succeeded")):
        there += [found] if found else []
        run.generate(bench.settings, 0, 300)
        assert bench.store.samples()[run.sample_id("ad-1", WAN)]["status"] == status
    assert len(bench.wan.asked) == 2  # 两道题各交过一次


# ---- 打分 ----

def look(answers: int = 4, broken: bool = False, **wrong: str) -> dict:
    """看图模型看一遍。answers 是检查单对上几条，wrong 是哪一帧抄成了别的字。"""
    return {"answers": [number < answers for number in range(4)], "broken": broken, "texts": [[wrong.get(key, WORDS)] for key in run.FRAME_KEYS]}


OWN = ("quality.sharpness_min", "temporal.warp_error_mean", "temporal.brightness_jump_max", "consistency.first_frame_ssim", "text.target.char_accuracy")


def dimensions(*rounds: dict, item: dict = QUESTION, failed: str = "") -> dict:
    """failed 是本机没过的那条线。"""
    return run.dimensions_of(item, {"rounds": list(rounds), "checks": [{"metric": metric, "passed": metric != failed} for metric in OWN]})


def test_missing_local_evidence_cannot_pass_as_checked():
    checks = [{"metric": metric, "passed": True} for metric in OWN if not metric.startswith(("quality.", "text."))]
    evidence = run.dimensions_of(QUESTION, {"checks": checks, "rounds": [look()] * 3})
    assert "text" not in evidence and "quality" not in evidence
    assert not run.usable("ecommerce_ad", evidence)
    unchecked = run.dimensions_of(QUESTION, {"checks": checks + [{"metric": "text.target.char_accuracy", "passed": True}], "rounds": []})
    assert unchecked == {"input": True, "stability": True}
    assert not run.usable("ecommerce_ad", unchecked)


def test_the_words_must_be_right_in_every_frame():
    assert dimensions(look(), look(), look())["text"]
    assert not dimensions(look(frame4="全场五拆"), look(frame4="全场五拆"), look())["text"]  # 六帧里坏了一帧，三遍里两遍都这么说
    assert dimensions(look(frame4="全场五拆"), look(frame2="全场"), look())["text"]  # 每一帧都只有一遍抄错，是它看走眼
    assert not dimensions(look(), look(), look(), failed="text.target.char_accuracy")["text"]  # 本机认字没过，看图模型说对也不算


def test_the_rest_follows_the_same_rules_as_pictures():
    assert dimensions(look(3), look(3), look(3)) == {"quality": True, "stability": True, "input": True, "text": True, "adherence": True, "defects": True}
    assert not dimensions(look(2), look(2), look(4))["adherence"]  # 四条里至少三条
    assert not dimensions(look(broken=True), look(broken=True), look())["defects"]
    assert not dimensions(look(), look(), look(), failed="temporal.brightness_jump_max")["stability"]
    lamp = {**QUESTION, "expected_changes": ["temporal.brightness_jump_max"]}  # 题目就是要灯亮起来
    assert dimensions(look(), look(), look(), item=lamp, failed="temporal.brightness_jump_max")["stability"]
    assert not dimensions(look(), look(), look(), item=lamp, failed="temporal.warp_error_mean")["stability"]  # 别的线照查
    assert not dimensions(look(), look(), look(), item={**QUESTION, "expected_texts": []})["adherence"]  # 要求没有字，却冒出字来


def test_the_judge_sees_six_frames_in_one_picture(bench):
    run.draw_frames(bench.settings, 0)
    run.generate(bench.settings, 0, 300)
    run.review(bench.settings, 0)
    assert len(bench.judged) == 6 * run.LOOKS and "4. 背景一直是蓝色吗？" in bench.judged[0][1]["text"]
    sheet = read_image(run.film_strip(bench.settings, next(iter(bench.store.samples().values()))))
    height, width = sheet.shape[:2]
    assert (width / 3) / (height / 2) == pytest.approx(9 / 16, abs=0.01) and max(height, width) <= run.VIEW_SIZE  # 三帧一排，两排

    # 重跑：看图模型不再问，本机那几项重量一遍。这里换一把会读错的尺子，成绩就跟着变
    bench.client.app.state.ocr_engine = lambda frame: [box("全场五拆")]
    run.review(bench.settings, 0)
    assert len(bench.judged) == 6 * run.LOOKS
    scored = run.judged(run.current_samples(bench.settings, bench.store, run.load_bank()), run.load_bank())
    assert not any(sample["dimensions"]["text"] or sample["usable"] for sample in scored.values())

    # 换了检查单，视频不用重出，但要重新问
    changed = json.loads(json.dumps(BANK))
    changed["scenes"]["ecommerce_ad"][0]["checklist"][0] = "罐子转了半圈吗？"
    run.PROMPTS_PATH.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    run.review(bench.settings, 0)
    assert len(bench.judged) == 9 * run.LOOKS and len(bench.wan.asked) == 2


def test_the_real_questions_can_be_judged():
    """题库写歪了，要花了出视频的钱才看得出来，所以先在这里查。"""
    bank = run.load_bank()
    rules = {rule.metric for rule in load_rules()}
    assert len({item["id"] for _, item in run.questions(bank)}) == len(run.questions(bank)) > 0
    for scene, item in run.questions(bank):
        assert scene in run.BASELINES and len(item["checklist"]) == 4 and item["motion"].strip() == item["motion"], item["id"]
        assert all(text in item["first_frame"] for text in item["expected_texts"]), item["id"]  # 首帧上没有的字，视频里也不会有
        assert set(item.get("expected_changes", [])) <= rules, item["id"]  # 名字写错的话，那条线照样会查
        assert run.LONG_ENOUGH <= len(run.long_prompt(item)) <= PROVIDERS[0].prompt_limit, item["id"]  # 太长的话会被退回来


# ---- 发布 ----

def test_publishing_only_touches_the_video_rows(bench):
    pictures = {
        "version": "v1", "updated": "2026-12-23", "seed": 1, "judge_model": "裁判", "models": ["kolors"], "checked": 8, "yuan": 11.04, "judge_usd": 2.52,
        "baselines": {"promo_poster": "kolors"},
        "rows": [{"scene": "promo_poster", "capability": "t2i", "model": "kolors", "samples": 6}, {"scene": "short_drama", "capability": "t2i", "model": "kolors", "samples": 6}],
        "judge": [{"scene": "promo_poster", "model": "kolors", "baseline": "qwen", "good": 0, "same": 0, "bad": 6}],  # 生图的没写 capability
        "details": [{"scene": "promo_poster", "prompt_id": "poster-1", "model": "kolors"}],
    }
    old = {"scene": "ecommerce_ad", "capability": "i2v", "model": "上一轮的"}
    board = {**pictures, **{name: [*pictures[name], old] for name in ("rows", "judge", "details")}, "video": {"yuan": 999}}
    path = bench.docs / "scoreboard.json"
    path.write_text(json.dumps(board, ensure_ascii=False), encoding="utf-8")

    run.draw_frames(bench.settings, 0)
    run.generate(bench.settings, 0, 300)
    with pytest.raises(SystemExit, match="0 段没出，6 段没评，4 对没比"):  # 没评完就发出去，平台会照着残缺的成绩选型号
        run.publish(bench.settings)
    assert json.loads(path.read_text(encoding="utf-8")) == board
    run.review(bench.settings, 0)
    run.compare(bench.settings)
    run.publish(bench.settings)

    now = json.loads(path.read_text(encoding="utf-8"))
    for name in ("rows", "judge", "details"):
        kept = [row for row in now[name] if row.get("capability") != "i2v"]
        assert kept == pictures[name] and old not in now[name]
    assert {key: now[key] for key in pictures if key not in ("rows", "judge", "details", "baselines")} == {
        key: pictures[key] for key in pictures if key not in ("rows", "judge", "details", "baselines")
    }
    assert now["baselines"] == {"promo_poster": "kolors", **run.BASELINES}
    ads = [row for row in now["rows"] if row["scene"] == "ecommerce_ad"]
    assert [(row["model"], row["samples"], row["usable"]) for row in ads] == [(HAPPY, 2, 2), (WAN, 2, 2), (H3, 2, 2)]  # 一样好的，便宜的排前面；价钱也一样，就按名字排
    duels = {duel["model"]: duel for duel in now["judge"] if duel["baseline"] == WAN}
    assert set(duels) == {H3, HAPPY}  # 裁判每次都选排在前面的：换了左右就选了另一段，两对都算平
    assert all((duel["good"], duel["same"], duel["bad"]) == (0, 2, 0) for duel in duels.values())
    assert (now["video"]["yuan"], now["video"]["frames_yuan"]) == (11.0, 0.08)
    assert now["video"]["characters"][H3] == max(len(item["motion"]) for item in BANK["scenes"]["ecommerce_ad"])
    assert read_image(bench.docs / "ecommerce_ad.jpg").shape == (2 * 300, 3 * 6 * 169, 3)  # 两道题两行，三个型号三列，每格六帧

    run.publish(bench.settings)  # 再发一次，结果一样
    assert json.loads(path.read_text(encoding="utf-8")) == now

    bank = {"scenes": {"ecommerce_ad": [{**item, "source_url": "https://example.org"} for item in BANK["scenes"]["ecommerce_ad"]]}}
    told = report.scene_section(now, bank, "ecommerce_ad", now["video"]["models"], video=True)
    assert "每段（元）" in told and "积分" not in told
    assert "| 万相 3.0 | **2 / 2** |" in told and "| 1.50 | 1.50 |" in told and told.count("| 基准 |") == 1
