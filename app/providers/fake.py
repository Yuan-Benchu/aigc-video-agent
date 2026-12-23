"""假接口：在本机画图，不调任何收费接口，用来调试整条流程。

它故意模仿真接口的两种调用方式：
- 生图是同步的，一次请求直接回结果；
- 生视频是异步的，提交后只回一个任务号，要过几秒再查才有结果。

假接口不存任何状态：任务号里带着提交时间，查的时候按「过了几秒」算出状态。
所以后端重启以后，照样能凭任务号接着查，和真接口一样。

提示词里写特殊记号可以触发出错，方便演示 bad case：
  #审核  → 提交时被内容审核拦截
  #崩    → 视频生成到一半失败
"""

from __future__ import annotations

import base64
import io
import json
import random
import time

from PIL import Image, ImageDraw, ImageFont

from app.providers.base import (
    GenerationRequest,
    ParamField,
    ProviderError,
    QueryOutcome,
    RemoteState,
    SubmitOutcome,
)
from app.tasks.models import Capability, ErrorKind

IMAGE_SIZE = (512, 512)
VIDEO_FRAME_COUNT = 12
VIDEO_FRAME_MILLISECONDS = 120
QUEUED_SECONDS = 2.0
RUNNING_SECONDS = 4.0
MODERATION_MARK = "#审核"
BROKEN_MARK = "#崩"
CJK_FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(CJK_FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _draw_frame(prompt: str, seed: int, label: str, frame_index: int = 0) -> Image.Image:
    """同一个 seed 画出来的图一模一样：颜色和色块位置都只由 seed 决定。"""
    rng = random.Random(seed)
    background = tuple(rng.randrange(40, 200) for _ in range(3))
    image = Image.new("RGB", IMAGE_SIZE, background)
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        left, top = rng.randrange(0, 400), rng.randrange(0, 400)
        color = tuple(rng.randrange(0, 255) for _ in range(3))
        shift = frame_index * 6
        draw.rectangle([left + shift, top, left + shift + 90, top + 90], fill=color)
    draw.rectangle([0, 400, IMAGE_SIZE[0], IMAGE_SIZE[1]], fill=(0, 0, 0))
    draw.text((12, 408), f"[本机演示] {label}  seed={seed}", fill="white", font=_load_font(18))
    draw.text((12, 440), prompt[:24], fill="white", font=_load_font(22))
    return image


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _gif_bytes(frames: list[Image.Image]) -> bytes:
    buffer = io.BytesIO()
    frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=VIDEO_FRAME_MILLISECONDS,
        loop=0,
    )
    return buffer.getvalue()


class FakeProvider:
    name = "fake"
    label = "本机演示（模拟生成）"  # 页面上看到的名字
    capabilities = frozenset(Capability)
    cost_note = "免费，不联网"
    yuan_per_second: dict[str, float] = {}
    yuan_per_image = 0.0

    def supports_seed(self, capability: Capability) -> bool:
        return True

    def param_fields(self, capability: Capability) -> tuple[ParamField, ...]:
        return ()

    async def submit(self, request: GenerationRequest) -> SubmitOutcome:
        raw_request = {
            "capability": request.capability.value,
            "prompt": request.prompt,
            "seed": request.seed,
            **request.params,
        }
        if MODERATION_MARK in request.prompt:
            raise ProviderError(
                ErrorKind.PROMPT, "提示词没有通过内容审核（本机演示模拟的）", retryable=False
            )

        if request.capability in (Capability.TEXT_TO_IMAGE, Capability.IMAGE_TO_IMAGE):
            image = _draw_frame(request.prompt, request.seed, request.capability.value)
            if request.input_image_path:
                reference = Image.open(request.input_image_path).convert("RGB")
                reference.thumbnail((160, 160))
                image.paste(reference, (340, 12))
            return SubmitOutcome(
                raw_request=raw_request,
                raw_response={"status": "succeeded"},
                result_bytes=_png_bytes(image),
                result_extension="png",
            )

        ticket = {
            "prompt": request.prompt,
            "seed": request.seed,
            "capability": request.capability.value,
            "submitted_at": time.time(),
        }
        provider_task_id = base64.urlsafe_b64encode(json.dumps(ticket).encode()).decode()
        return SubmitOutcome(
            raw_request=raw_request,
            raw_response={"task_id": provider_task_id, "status": "queued"},
            provider_task_id=provider_task_id,
        )

    async def query(self, provider_task_id: str) -> QueryOutcome:
        ticket = json.loads(base64.urlsafe_b64decode(provider_task_id.encode()))
        waited = time.time() - ticket["submitted_at"]
        if waited < QUEUED_SECONDS:
            return QueryOutcome(RemoteState.QUEUED, {"status": "queued"})
        if waited < QUEUED_SECONDS + RUNNING_SECONDS:
            return QueryOutcome(RemoteState.RUNNING, {"status": "running"})
        if BROKEN_MARK in ticket["prompt"]:
            return QueryOutcome(
                RemoteState.FAILED,
                {"status": "failed"},
                error_kind=ErrorKind.MODEL_LIMIT,
                error_message="模型生成失败（本机演示模拟的）",
            )
        frames = [
            _draw_frame(ticket["prompt"], ticket["seed"], ticket["capability"], index)
            for index in range(VIDEO_FRAME_COUNT)
        ]
        return QueryOutcome(
            RemoteState.SUCCEEDED,
            {"status": "succeeded"},
            result_bytes=_gif_bytes(frames),
            result_extension="gif",
        )
