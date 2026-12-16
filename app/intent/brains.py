"""谁来做「判断」和「改写」这两步：Claude、GPT 或 Gemini。

各家用同一份提示词和回话格式，只是接口不同，所以在别的代码看来它们是一样的东西：
一个名字、一个客户端、一个型号、一个判断的函数、一个改写的函数。

谁来判断，和后面用哪家的型号出图出视频，是两回事。型号是第 2 步按标签选的（choose.py），
所以「Claude 判断、GPT Image 出图」和「GPT 判断、万相出视频」都走得通。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from app.intent.claude import classify_with_claude
from app.intent.gemini import classify_with_gemini, rewrite_with_gemini
from app.intent.gpt import classify_with_gpt, rewrite_with_gpt
from app.intent.rewrite import rewrite_with_claude


@dataclass(frozen=True)
class Brain:
    id: str  # 识别做法的名字都以服务商 id 开头
    name: str  # 给人看的名字
    key_setting: str  # 缺密钥时，告诉人去 .env 里填哪一项
    client: object | None
    model: str
    classify: Callable[..., dict]
    rewrite: Callable[..., dict]


def all_brains(state) -> list[Brain]:
    """全部识别服务。INTENT_BRAIN 点了名的排在前面。"""
    brains = [
        Brain("claude", "Claude", "ANTHROPIC_API_KEY", state.intent_client, state.intent_model, classify_with_claude, rewrite_with_claude),
        Brain("gpt", "GPT", "OPENAI_API_KEY", state.gpt_client, state.gpt_model, classify_with_gpt, rewrite_with_gpt),
        Brain("gemini", "Gemini", "GEMINI_API_KEY", state.gemini_client, state.gemini_model, classify_with_gemini, rewrite_with_gemini),
    ]
    return sorted(brains, key=lambda brain: brain.id != state.intent_brain)


def usable_brains(state) -> list[Brain]:
    """填了密钥、现在能用的几家，排在前面的先用。"""
    return [brain for brain in all_brains(state) if brain.client is not None]


def auto_brains(state) -> list[Brain]:
    """仅配置密钥不代表允许自动调用 Gemini，即使其他客户端失败也不额外请求。"""
    return [brain for brain in usable_brains(state) if brain.id != "gemini" or state.intent_brain == "gemini"]


def brain_for(state, method: str) -> Brain | None:
    """一种识别做法（比如 gpt-zero）归哪一家。规则、比字面这些本机算的做法返回 None。"""
    return next((brain for brain in all_brains(state) if method.split("-")[0] == brain.id), None)
