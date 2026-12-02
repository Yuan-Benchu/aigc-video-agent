"""指令遵循度：生成的东西是不是照提示词做的。

这件事靠像素算不出来，得有个「看得懂图」的模型。这里调硅基流动上的看图大模型（VLM）当裁判：
把画面和问题一起发过去，让它只回答「是」或「否」。

- 总问题：这张图是不是在展示提示词说的内容（VQAScore 的问法）。
- 清单问题：你自己把提示词拆成几条能回答是/否的小问题（比如「人物是不是穿白袍」），
  一条条问。拆开问能看出是哪一条没做到。

分数 = 回答「是」的次数 ÷ 一共问的次数。
和论文里的 VQAScore 有一处不同：论文取的是模型回答 Yes 的概率（一个 0 到 1 的小数），
这里只拿到「是/否」两个字，所以用多帧多问的比例来近似，颗粒度粗一些。
这一项要调接口、会花一点钱，所以默认不跑，要明确指定才跑。
"""

from __future__ import annotations

import base64

import cv2
import httpx
import numpy as np

from app.evaluation.media import Clip, pick_evenly, resize_to_side

CHAT_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
FRAMES_TO_JUDGE = 3
JUDGE_IMAGE_SIDE = 768
TIMEOUT_SECONDS = 60
YES_WORDS = ("是", "yes")
NO_WORDS = ("否", "不", "no")


class AdherenceError(Exception):
    """裁判模型没给出能用的回答。"""


def overall_question(prompt: str) -> str:
    return f"这张图是否展示了：“{prompt}”？只回答“是”或“否”，不要解释。"


def measure_adherence(
    clip: Clip,
    prompt: str,
    *,
    api_key: str,
    checklist: list[str] | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    questions = [overall_question(prompt)] + [
        f"{question.rstrip('？?')}？只回答“是”或“否”，不要解释。" for question in checklist or []
    ]
    images = [_to_data_uri(clip.frames[position]) for position in pick_evenly(len(clip.frames), FRAMES_TO_JUDGE)]
    per_question, yes_rates = [], []
    with httpx.Client(transport=transport, timeout=TIMEOUT_SECONDS) as client:
        for question in questions:
            answers = [_ask(client, api_key, model, image, question) for image in images]
            yes_rates.append(float(np.mean(answers)))
            per_question.append({"question": question, "yes_rate": round(yes_rates[-1], 3)})
    return {
        "judge_model": model,
        "frames_judged": len(images),
        "score": round(float(np.mean(yes_rates)), 3),
        "questions": per_question,
    }


def _ask(client: httpx.Client, api_key: str, model: str, image_uri: str, question: str) -> bool:
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 8,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_uri}},
                    {"type": "text", "text": question},
                ],
            }
        ],
    }
    try:
        response = client.post(CHAT_URL, headers={"Authorization": f"Bearer {api_key}"}, json=body)
    except httpx.TransportError as error:
        raise AdherenceError(f"连不上裁判模型：{type(error).__name__}") from error
    if response.status_code != 200:
        raise AdherenceError(f"裁判模型返回 {response.status_code}：{response.text[:200]}")
    try:
        answer = response.json()["choices"][0]["message"]["content"].strip().lower()
    except (ValueError, KeyError, IndexError, AttributeError) as error:
        raise AdherenceError("裁判模型的返回格式不对") from error
    if answer.startswith(YES_WORDS):
        return True
    if answer.startswith(NO_WORDS):
        return False
    raise AdherenceError(f"裁判模型没有回答是或否，它说的是：{answer[:50]}")


def _to_data_uri(frame: np.ndarray) -> str:
    encoded, buffer = cv2.imencode(".jpg", resize_to_side(frame, JUDGE_IMAGE_SIDE), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not encoded:
        raise AdherenceError("画面转成 JPEG 失败")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")
