"""写法考：只换提示词，别的都一样；预算不够不开始；重跑不重复收；打分和盲比各归各组。不联网。"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from app.intent.claude import IntentError
from app.providers.base import ProviderError
from app.tasks.models import ErrorKind
from scripts import compare_video_prompts as writing, run_video_benchmark as exam
from tests.test_video_benchmark import BANK, H3, bench  # noqa: F401  和考型号用同一套假平台、假裁判

FIRST_PART = "罐子慢慢转半圈。" * 600
MOTIONS = [item["motion"] for item in BANK["scenes"]["ecommerce_ad"]]


@pytest.fixture
def desk(bench, monkeypatch):  # noqa: F811
    """两道题都写好了长提示词，写细了的那一组已经在考型号时出过、评过。"""
    folder = bench.docs / "video_prompts"
    folder.mkdir()
    for item in BANK["scenes"]["ecommerce_ad"]:
        (folder / f"{item['id']}.txt").write_text(f"{FIRST_PART}\n\n{exam.DETAILS_FROM}\n" + "水珠往下滑。" * 900, encoding="utf-8")
    exam.draw_frames(bench.settings, 0)
    exam.generate(bench.settings, 0, 11)
    exam.review(bench.settings, 0)
    for name, value in {"httpx": exam.httpx, "ask_judge": exam.ask_judge, "build_client": exam.build_client, "load_checked": dict,
                        "RESULT_PATH": bench.docs / "video_writing.json", "SHEET_PATH": bench.docs / "video_writing.jpg"}.items():
        monkeypatch.setattr(writing, name, value)
    bench.h3.asked.clear()
    return bench


def test_only_the_prompt_is_different(desk):
    detailed = {key: value for key, value in exam.BenchmarkStore(desk.settings.data_dir / "benchmark").samples().items() if value["model"] == H3}
    writing.generate(desk.settings, 0, 5)
    lines = writing.store_of(desk.settings).samples()

    assert [request.prompt for request in sorted(desk.h3.asked, key=lambda request: request.prompt)] == sorted(MOTIONS)
    for key, line in lines.items():
        same = ("prompt_id", "model", "seed", "frame", "resolution", "duration")
        assert {name: line[name] for name in same} == {name: detailed[key][name] for name in same}
        assert detailed[key]["characters"] == len(FIRST_PART) and line["characters"] < 100


def test_a_small_budget_stops_it_and_a_second_run_pays_nothing(desk):
    with pytest.raises(SystemExit, match="没有开始"):
        writing.generate(desk.settings, 0, 4.9)
    assert desk.h3.asked == []
    writing.generate(desk.settings, 0, 5)
    writing.generate(desk.settings, 0, 0)  # 都有了：一分钱不用
    assert len(desk.h3.asked) == 2


def test_an_empty_account_gets_another_try_without_paying_for_the_rest(desk):
    desk.h3.errors = [ProviderError(ErrorKind.PROVIDER, "账户余额不足", retryable=False)]
    writing.generate(desk.settings, 0, 5)
    assert sorted(sample["status"] for sample in writing.store_of(desk.settings).samples().values()) == ["failed", "succeeded"]
    writing.generate(desk.settings, 0, 2.5)
    assert {sample["status"] for sample in writing.store_of(desk.settings).samples().values()} == {"succeeded"}


def test_one_broken_comparison_does_not_throw_away_the_paid_ones(desk, monkeypatch):
    writing.generate(desk.settings, 0, 5)
    judge, asked = writing.ask_judge, []

    def flaky(client, instructions, content, schema):
        asked.append(1)
        if len(asked) == 1:
            raise IntentError("请求太快了")
        return judge(client, instructions, content, schema)

    monkeypatch.setattr(writing, "ask_judge", flaky)
    writing.compare(desk.settings)
    assert len(writing.read_json(writing.duels_path(desk.settings))) == 1 and len(asked) == 3
    writing.compare(desk.settings)
    assert len(writing.read_json(writing.duels_path(desk.settings))) == 2 and len(asked) == 5  # 只补没比成的那一对


def test_clips_from_two_different_first_frames_are_never_compared(desk):
    writing.generate(desk.settings, 0, 5)
    exam.draw_frames(desk.settings, 0, "ad-1")
    assert writing.clips(desk.settings)["ad-1"] == {} and len(writing.clips(desk.settings)["ad-2"]) == 2


def test_the_whole_way_and_a_corrected_verdict_only_moves_its_own_arm(desk, monkeypatch):
    before = json.dumps(exam.BenchmarkStore(desk.settings.data_dir / "benchmark").samples(), sort_keys=True)
    writing.generate(desk.settings, 0, 5)
    writing.review(desk.settings, 0)
    writing.compare(desk.settings)
    asked = len(desk.judged)
    writing.compare(desk.settings)
    assert len(desk.judged) == asked  # 比过的不再问
    assert json.dumps(exam.BenchmarkStore(desk.settings.data_dir / "benchmark").samples(), sort_keys=True) == before  # 考型号的成绩没被动过
    assert exam.current_samples.__name__ == "current_samples" and exam.BenchmarkStore is writing.BenchmarkStore  # 借用的尺子还回去了

    writing.publish(desk.settings)
    result = json.loads(writing.RESULT_PATH.read_text(encoding="utf-8"))
    assert {arm: row["usable"] for arm, row in result["summary"].items()} == {"line": 2, "detail": 2}
    assert result["blind"] == {"line": 0, "detail": 0, "same": 2, "luck": None}  # 假裁判只认排在前面的，换了左右就算平
    assert cv2.imdecode(np.fromfile(writing.SHEET_PATH, np.uint8), 1).shape == (2 * 300, 2 * 6 * 169, 3)

    key = f"{exam.sample_id('ad-1', H3)}#line"
    monkeypatch.setattr(writing, "load_checked", lambda: {key: {"dimensions": {"text": False}, "why": "放大看，「五」少一横"}})
    writing.publish(desk.settings)
    result = json.loads(writing.RESULT_PATH.read_text(encoding="utf-8"))
    assert {arm: row["usable"] for arm, row in result["summary"].items()} == {"line": 1, "detail": 2} and result["only"]["detail"] == ["ad-1"]
    assert result["rows"][0]["arms"]["line"]["judged"] is True and result["rows"][0]["arms"]["line"]["checked"]  # 裁判原来怎么说、为什么改，都留着
