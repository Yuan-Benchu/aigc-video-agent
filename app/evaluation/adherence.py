"""要「看得懂图」才能判的事：是不是照提示词做的，画面有没有画坏的地方，画面里写的是什么字。

这几件事靠像素算不出来，得有个「看得懂图」的模型。这里调硅基流动上的看图大模型（VLM）当裁判：
把画面和问题一起发过去。视频抽 4 帧，按时间先后放进同一个请求，告诉它这是同一段视频，
这样「镜头推近」「人转头」这类要前后对比才看得出的要求它才判得了（一帧一帧分开问判不了）。

- 总问题：这张图（这段视频）是不是符合提示词，只回答是/否（VQAScore 的问法）。
- 清单问题：你自己把提示词拆成几条能回答是/否的小问题（比如「人物是不是穿白袍」），一条条问。
- 画坏没有：有没有多出来的手指、扭曲的脸、融在一起的东西，只回答是/否。
  公开的做法里，VIEScore 就是让看图模型分开打两个分：语义对不对（SC）和画面质量（PQ）。
- 读字：让它自己把画面里的字读出来。不问「是不是写着某某」，因为实测它会顺着说「是」。

照提示词做的分数 = 回答「是」的问题数 ÷ 一共问的问题数。
和论文里的 VQAScore 有一处不同：论文取的是模型回答 Yes 的概率（一个 0 到 1 的小数）。
这家接口不给概率（实测带 logprobs 参数会被拒绝），只拿得到「是/否」两个字，所以颗粒度粗。

裁判型号是试出来的（2026-12-03，真接口）：8B 的小型号看不出故意扭坏、叠出重影的图，
32B 的两张都看出来了，6 张正常图上一次都没乱报。所以默认用 32B。
这一项要调接口、会花一点钱（一次约 600 个 token，几厘钱），所以默认不跑，要明确指定才跑。
"""

from __future__ import annotations

import base64

import cv2
import httpx
import numpy as np

from app.evaluation.media import Clip, pick_evenly, resize_to_side

CHAT_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
FRAMES_TO_JUDGE = 4  # 视频抽几帧，一起发
JUDGE_IMAGE_SIDE = 768
TIMEOUT_SECONDS = 120
YES_WORDS = ("是", "yes")
NO_WORDS = ("否", "不", "no")
UNREADABLE = "读不出"
ONLY_YES_OR_NO = "只回答“是”或“否”，不要解释。"
VIDEO_HEAD = "这几张图是同一段视频按时间先后抽出来的画面。"


class AdherenceError(Exception):
    """裁判模型没给出能用的回答。"""


DEFECT_QUESTION = (
    "画面里是否有明显画坏的地方？比如多出来或缺少的手指、扭曲变形的脸、不合常理的肢体、"
    "几样东西融在一起、物体断开或重影。" + ONLY_YES_OR_NO
)
READ_TEXT_QUESTION = f"画面里写了哪些字？只回答你读到的字，读不出来就回答“{UNREADABLE}”。"


def overall_question(prompt: str) -> str:
    return f"画面是否符合这段描述或要求：“{prompt}”？{ONLY_YES_OR_NO}"


class _Judge:
    """一次评测里的所有提问共用同一组画面，顺手把用掉的 token 记下来（算钱用）。"""

    def __init__(
        self, frames: list[np.ndarray], head: str, api_key: str, model: str, transport: httpx.BaseTransport | None
    ) -> None:
        self.images = [_to_data_uri(frame) for frame in frames]
        self.head = head
        self.api_key, self.model, self.transport = api_key, model, transport
        self.tokens_in = self.tokens_out = self.calls = 0

    @classmethod
    def of_clip(cls, clip: Clip, api_key: str, model: str, transport: httpx.BaseTransport | None) -> _Judge:
        frames = [clip.frames[position] for position in pick_evenly(len(clip.frames), FRAMES_TO_JUDGE)]
        return cls(frames, VIDEO_HEAD if len(frames) > 1 else "", api_key, model, transport)

    def say(self, question: str, max_tokens: int) -> str:
        content = [{"type": "image_url", "image_url": {"url": image}} for image in self.images]
        content.append({"type": "text", "text": self.head + question})
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        try:
            with httpx.Client(transport=self.transport, timeout=TIMEOUT_SECONDS) as client:
                response = client.post(CHAT_URL, headers={"Authorization": f"Bearer {self.api_key}"}, json=body)
        except httpx.TransportError as error:
            raise AdherenceError(f"连不上裁判模型：{type(error).__name__}") from error
        if response.status_code != 200:
            raise AdherenceError(f"裁判模型返回 {response.status_code}：{response.text[:200]}")
        try:
            payload = response.json()
            answer = payload["choices"][0]["message"]["content"].strip()
        except (ValueError, KeyError, IndexError, AttributeError) as error:
            raise AdherenceError("裁判模型的返回格式不对") from error
        usage = payload.get("usage") or {}
        self.tokens_in += usage.get("prompt_tokens", 0)
        self.tokens_out += usage.get("completion_tokens", 0)
        self.calls += 1
        return answer

    def yes(self, question: str) -> bool:
        answer = self.say(question, max_tokens=8).lower()
        if answer.startswith(YES_WORDS):
            return True
        if answer.startswith(NO_WORDS):
            return False
        raise AdherenceError(f"裁判模型没有回答是或否，它说的是：{answer[:50]}")

    def used(self) -> dict:
        return {
            "judge_model": self.model,
            "frames_judged": len(self.images),
            "calls": self.calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
        }


def measure_adherence(
    clip: Clip,
    prompt: str,
    *,
    api_key: str,
    checklist: list[str] | None = None,
    read_text: bool = False,
    model: str = DEFAULT_JUDGE_MODEL,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    judge = _Judge.of_clip(clip, api_key, model, transport)
    questions = [overall_question(prompt)] + [
        f"{question.rstrip('？?')}？{ONLY_YES_OR_NO}" for question in checklist or []
    ]
    answers = [judge.yes(question) for question in questions]
    result = {
        "score": round(float(np.mean(answers)), 3),
        "questions": [
            {"question": question, "yes_rate": float(answer)} for question, answer in zip(questions, answers)
        ],
    }
    if read_text:
        # 只给人对照用，不参与过不过：过不过看认字那一栏（OCR 逐帧读的）
        seen = judge.say(READ_TEXT_QUESTION, max_tokens=60)
        result["text_read"] = "" if UNREADABLE in seen else " ".join(seen.split())
    return {**judge.used(), **result}


def measure_defects(
    clip: Clip,
    *,
    api_key: str,
    model: str = DEFAULT_JUDGE_MODEL,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    judge = _Judge.of_clip(clip, api_key, model, transport)
    has_defect = judge.yes(DEFECT_QUESTION)
    # 1 是看图模型说有画坏的地方，0 是说没有
    return {**judge.used(), "defect_rate": float(has_defect)}


def look_with_model(
    clip: Clip,
    prompt: str,
    *,
    api_key: str,
    checklist: list[str] | None = None,
    read_text: bool = False,
    model: str = DEFAULT_JUDGE_MODEL,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, dict]:
    """几件事一起问。返回的两块分别放进评测结果的 adherence 和 defects。"""
    return {
        "adherence": measure_adherence(
            clip, prompt, api_key=api_key, checklist=checklist, read_text=read_text, model=model, transport=transport
        ),
        "defects": measure_defects(clip, api_key=api_key, model=model, transport=transport),
    }


SAME_SUBJECT_QUESTION = (
    "第一张是参考图，第二张是新生成的图。第二张里的主体和第一张里的是不是同一个（长相、发型、服装、颜色都对得上）？"
    + ONLY_YES_OR_NO
)


def advise_on_candidate(
    candidate: np.ndarray,
    scene: str,
    *,
    api_key: str,
    material: np.ndarray | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """分镜工作流挑图时的参考意见：这张候选图合不合这一镜的画面；有素材图的话，主体和素材图像不像。

    只给意见，不替人挑。公开的做法里 ViMax 是让多模态模型直接选一张最好的；
    这里拆成两道是非题、把答案摆出来，人看得到它为什么这么说。
    """
    fits = _Judge([candidate], "", api_key, model, transport)
    advice = {"fits_scene": fits.yes(overall_question(scene)), "same_subject": None}
    used = fits.used()
    if material is not None:
        same = _Judge([material, candidate], "", api_key, model, transport)
        advice["same_subject"] = same.yes(SAME_SUBJECT_QUESTION)
        for key in ("calls", "tokens_in", "tokens_out"):
            used[key] += same.used()[key]
    return {**advice, "judge_model": model, "calls": used["calls"], "tokens": used["tokens_in"] + used["tokens_out"]}


def calls_needed(checklist_length: int, read_text: bool = False) -> int:
    """问一次要调几回看图模型，页面上先告诉人。图和视频一样：视频是几帧放进同一个请求。"""
    return 2 + checklist_length + (1 if read_text else 0)


def _to_data_uri(frame: np.ndarray) -> str:
    encoded, buffer = cv2.imencode(".jpg", resize_to_side(frame, JUDGE_IMAGE_SIDE), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not encoded:
        raise AdherenceError("画面转成 JPEG 失败")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")
