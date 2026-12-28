"""把图和字一起交给大模型，要一个固定格式的回话，顺手记下花了多少。

用的还是判断意图的那几家（intent/brains.py），密钥不用另填。Gemini 那条路只接了文字，看不了图，不在这里用。
便宜的先看，拿不准再请贵的，和平台判断意图、改错字是同一个路子。
"""

from __future__ import annotations

import base64
import threading
from dataclasses import dataclass, field, replace

from app.intent.brains import Brain, ask_json_usage, reasons_of
from app.intent.claude import IntentError
from app.intent.scoring import cost_usd

QUICK = {"deepseek": "deepseek-flash", "claude": "claude-haiku-5-5", "gpt": "gpt-6-luna"}  # 每一家看得了图的型号里最便宜的
SENIOR = {"deepseek": "deepseek-flash", "claude": "claude-sonnet-5-5", "gpt": "gpt-6.1-terra"}  # 便宜的拿不准时请它，DeepSeek 看得了图的只有这一个。Claude 这个就是场景评测的裁判


@dataclass
class Meter:
    """一次挑片一共问了几次、花了多少。几条素材同时在问，所以要加锁。"""

    models: dict[str, dict] = field(default_factory=dict)  # 每个型号问了几次、花了多少
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, model: str, usage: dict) -> None:
        with self._lock:
            row = self.models.setdefault(model, {"calls": 0, "usd": 0.0})
            row["calls"] += 1
            row["usd"] += cost_usd(model, usage) or 0.0

    @property
    def calls(self) -> int:
        return sum(row["calls"] for row in self.models.values())

    @property
    def usd(self) -> float:
        return sum(row["usd"] for row in self.models.values())


def _content(brain_id: str, parts: list[str | bytes]) -> list[dict]:
    """parts 里字符串是文字，bytes 是一张 JPEG。Claude 和另外两家要的写法不一样。"""
    if brain_id == "claude":
        return [
            {"type": "text", "text": part} if isinstance(part, str) else
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(part).decode("ascii")}}
            for part in parts
        ]
    return [
        {"type": "input_text", "text": part} if isinstance(part, str) else
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{base64.b64encode(part).decode('ascii')}"}
        for part in parts
    ]


def ask_with_pictures(
    brains: list[Brain], instructions: str, parts: list[str | bytes], schema: dict, meter: Meter, models: dict[str, str],
) -> dict:
    """能用的几家挨个问，前一家没成才问后一家。models 是每一家用哪个型号：QUICK 或 SENIOR。"""
    problems = []
    for brain in brains:
        if brain.id not in QUICK:
            continue
        chosen = replace(brain, model=models[brain.id])
        try:
            answer, usage = ask_json_usage(chosen, instructions, _content(brain.id, parts), schema)
        except IntentError as error:
            problems.append(str(error))
            continue
        meter.add(chosen.model, usage)
        return answer
    raise IntentError(reasons_of(problems) or "挑片要靠大模型看图，得先在 .env 里填 DeepSeek、Claude 或 GPT 的密钥。")
