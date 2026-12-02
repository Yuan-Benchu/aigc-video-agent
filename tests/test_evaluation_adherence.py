"""指令遵循度：发给看图模型的请求对不对，各种回答和出错怎么处理。不联网，用假服务器。"""

from __future__ import annotations

import json

import httpx
import pytest

from app.evaluation.adherence import AdherenceError, measure_adherence
from tests.evaluation_helpers import clip_of, textured_frame

API_KEY = "test-key-not-real"


def judge_server(answers: list[str], seen: list[dict] | None = None, status: int = 200) -> httpx.MockTransport:
    remaining = list(answers)

    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append({"auth": request.headers["Authorization"], "body": json.loads(request.content)})
        if status != 200:
            return httpx.Response(status, json={"message": "Invalid token"})
        return httpx.Response(200, json={"choices": [{"message": {"content": remaining.pop(0)}}]})

    return httpx.MockTransport(handle)


def test_score_is_share_of_yes_answers_over_frames_and_questions():
    clip = clip_of([textured_frame(seed) for seed in range(6)])  # 会抽 3 帧
    answers = ["是", "是", "否"] + ["否", "否", "否"]  # 总问题 3 帧、清单问题 3 帧

    result = measure_adherence(
        clip, "一只橘猫", api_key=API_KEY, checklist=["猫是不是橘色的"], transport=judge_server(answers)
    )

    assert result["frames_judged"] == 3
    assert [item["yes_rate"] for item in result["questions"]] == [0.667, 0.0]
    assert result["score"] == pytest.approx(0.333, abs=0.001)


def test_request_carries_key_image_and_a_yes_no_question():
    seen: list[dict] = []
    measure_adherence(clip_of([textured_frame()]), "一只橘猫", api_key=API_KEY, transport=judge_server(["是"], seen))

    content = seen[0]["body"]["messages"][0]["content"]
    assert seen[0]["auth"] == f"Bearer {API_KEY}"
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "一只橘猫" in content[1]["text"] and "是" in content[1]["text"]
    assert seen[0]["body"]["temperature"] == 0


@pytest.mark.parametrize("answer, expected", [("是的", 1.0), ("Yes.", 1.0), ("否", 0.0), ("不是", 0.0), ("No", 0.0)])
def test_answers_are_read_loosely(answer, expected):
    result = measure_adherence(clip_of([textured_frame()]), "x", api_key=API_KEY, transport=judge_server([answer]))

    assert result["score"] == expected


def test_answer_that_is_neither_yes_nor_no_is_an_error():
    with pytest.raises(AdherenceError):
        measure_adherence(clip_of([textured_frame()]), "x", api_key=API_KEY, transport=judge_server(["看不清楚"]))


def test_rejected_key_is_an_error_not_a_zero_score():
    with pytest.raises(AdherenceError) as caught:
        measure_adherence(clip_of([textured_frame()]), "x", api_key=API_KEY, transport=judge_server([], status=401))

    assert "401" in str(caught.value)
    assert API_KEY not in str(caught.value)
