"""Gemini 文本判断和改写。复用其他两家的提示词、JSON Schema 和结果解析。

接口 https://aistudio.google.com/api-reference/generate-content
仅发送文字和附件数量，不上传图片。每步请求一次，不自动重试。
"""

from __future__ import annotations

import copy
import re
import time

import httpx

from app.config import DEFAULT_GEMINI_INTENT_MODEL as DEFAULT_MODEL
from app.intent import rewrite as rewriting
from app.intent.claude import OUTPUT_SCHEMA, IntentError, read_judgement, refused_result, system_prompt, user_message
from app.intent.skills import Skill


class GeminiClient:
    """仅连接 Google 官方入口。测试传入 MockTransport。"""

    def __init__(self, api_key: str, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(
            base_url="https://generativelanguage.googleapis.com/v1beta/",
            headers={"x-goog-api-key": api_key},
            timeout=httpx.Timeout(60, connect=10),
            transport=transport,
        )
        self._timeout = self._http.timeout

    def with_options(self, *, timeout: float, max_retries: int) -> GeminiClient:
        """同一条连接，换一种等法，用法和另两家一样。它本来就只请求一次，max_retries 用不上。"""
        other = copy.copy(self)
        other._timeout = httpx.Timeout(timeout)
        return other

    def close(self) -> None:
        self._http.close()

    def generate(self, model: str, instructions: str, message: str, schema: dict) -> tuple[str | None, dict]:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", model):
            raise IntentError("GEMINI_INTENT_MODEL 只填型号名，不带网址或路径。")
        body = {
            "systemInstruction": {"parts": [{"text": instructions}]},
            "contents": [{"role": "user", "parts": [{"text": message}]}],
            "generationConfig": {
                "responseMimeType": "application/json", "responseJsonSchema": schema, "maxOutputTokens": 2048,
            },
        }
        started = time.perf_counter()
        try:
            response = self._http.post(f"models/{model}:generateContent", json=body, timeout=self._timeout)
        except httpx.TimeoutException as error:
            raise IntentError("Gemini 接口超时。") from error
        except httpx.TransportError as error:
            raise IntentError("没连上 Gemini 接口，检查网络。") from error
        if not response.is_success:
            # 不回显请求头、服务端原文或代理错误页。
            messages = {
                400: "Gemini 请求参数有误，请检查 GEMINI_API_KEY 和 GEMINI_INTENT_MODEL。",
                401: "Gemini 密钥无效，检查 GEMINI_API_KEY。",
                403: "Gemini 权限不足，检查 GEMINI_API_KEY 和型号权限。",
                404: "Gemini 型号不可用，检查 GEMINI_INTENT_MODEL。",
                429: "Gemini 请求过快或可用额度不足。",
            }
            raise IntentError(messages.get(response.status_code, f"Gemini 接口报错（{response.status_code}）。"))
        try:
            payload = response.json()
            usage = payload.get("usageMetadata") or {}
            cached = usage.get("cachedContentTokenCount", 0)
            extra = {
                "model": payload.get("modelVersion") or model,
                "seconds": round(time.perf_counter() - started, 2),
                "usage": {
                    "input_tokens": max(0, usage.get("promptTokenCount", 0) - cached),
                    "output_tokens": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
                    "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0,
                },
            }
            if (payload.get("promptFeedback") or {}).get("blockReason"):
                return None, extra
            candidate = payload["candidates"][0]
            finish = candidate.get("finishReason")
            if finish in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"):
                return None, extra
            if finish == "MAX_TOKENS":
                raise IntentError("Gemini 回话被字数上限截断了。")
            if finish != "STOP":
                raise IntentError("Gemini 没有正常完成回答。")
            parts = candidate["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
            if not text.strip():
                raise IntentError("Gemini 没有返回文字。")
            return text, extra
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            raise IntentError("Gemini 返回的数据格式不完整。") from error


def classify_with_gemini(
    text: str, *, client: GeminiClient, model: str = DEFAULT_MODEL, few_shot: bool = True,
    history: list[dict] | None = None, attachments: int = 0, corrected: str = "",
) -> dict:
    answer, extra = client.generate(
        model, system_prompt(few_shot), user_message(text, history or [], attachments, corrected), OUTPUT_SCHEMA,
    )
    if answer is None:
        return refused_result("Gemini", extra)
    return read_judgement(answer, "Gemini", extra)


def rewrite_with_gemini(
    brief: str, *, task: str, style_label: str, style_stated: bool, model_label: str,
    skills: list[Skill], client: GeminiClient, model: str = DEFAULT_MODEL, kind: str = "",
    shots: int = 0, has_image: bool = False,
) -> dict:
    contract = rewriting.contract_for(kind, shots)
    message = rewriting.user_message(
        brief, task=task, style_label=style_label, style_stated=style_stated, model_label=model_label, skills=skills,
        has_image=has_image,
    )
    answer, extra = client.generate(model, contract.instructions, message, contract.schema)
    if answer is None:
        raise IntentError("Gemini 因为安全规则没有改写这句话。")
    return {**contract.read(answer, "Gemini"), "usage": extra["usage"], "seconds": extra["seconds"]}
