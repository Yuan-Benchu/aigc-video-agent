"""让 GPT 来做第 1 步（判断、贴标签）和第 4 步（改写）。

提示词、回话格式、整理结果的代码都和 Claude 那边是同一份（claude.py、rewrite.py），这里只管换一家接口发出去。
所以两家能在同一份考卷上直接比。谁来判断和谁来出图也是两回事：可以 Claude 判断、GPT Image 出图，反过来也行。

走 OpenAI 的 Responses 接口（POST /v1/responses），用 httpx 直接发，不装它的 SDK：只用到这一个接口。
回话用「结构化输出」（strict 的 JSON Schema），和 Claude 那边一个意思：回来的一定是约定的格式。
store 填 False：不让对方把这次对话存下来。

接口文档：https://developers.openai.com/api/docs/guides/structured-outputs
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Iterator

import httpx

from app.intent import rewrite as rewriting
from app.intent.claude import (
    OUTPUT_SCHEMA,
    IntentError,
    read_judgement,
    refused_result,
    system_prompt,
    user_message,
)
from app.intent.skills import Skill

OFFICIAL_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-6.1-terra"
NAME = "GPT"
REQUEST_TIMEOUT_SECONDS = 60.0
CONNECT_TIMEOUT_SECONDS = 10.0
MAX_OUTPUT_TOKENS = 2048  # 回话前想的那些字也算在里面，所以不能卡得太死
EFFORT = "low"  # 「想多深」。分类和改写这种小事用 low，回得快也省钱
RETRY_WAITS_SECONDS = (1.0, 2.0)  # 连不上、被限流、对方出错时，等这么久再发一次
OUT_OF_MONEY_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached"})


class GPTClient:
    """连 OpenAI 文字接口的客户端。密钥明着传进来，不去环境变量里找。测试时 transport 换成假服务器。"""

    def __init__(self, api_key: str, transport: httpx.BaseTransport | None = None, retries: int = len(RETRY_WAITS_SECONDS)) -> None:
        self._http = httpx.Client(
            base_url=OFFICIAL_BASE_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
            transport=transport,
        )
        self._retries = retries
        self._timeout = self._http.timeout

    def with_options(self, *, timeout: float, max_retries: int) -> GPTClient:
        """同一条连接，换一种等法。名字和用法照 Anthropic 的 SDK 来，接力那边对两家用同一行代码。"""
        other = copy.copy(self)
        other._timeout, other._retries = httpx.Timeout(timeout), max_retries
        return other

    def create(self, body: dict) -> httpx.Response:
        """发一次请求。值得重试的失败（连不上、限流、对方服务器出错）等一下再发，最多重发 retries 次。"""
        for attempt in range(self._retries + 1):
            is_last = attempt == self._retries
            try:
                response = self._http.post("/responses", json=body, timeout=self._timeout)
            except httpx.TransportError:
                if is_last:
                    raise
            else:
                if is_last or not _worth_retrying(response):
                    return response
            time.sleep(RETRY_WAITS_SECONDS[min(attempt, len(RETRY_WAITS_SECONDS) - 1)])
        raise AssertionError("走不到这里")

    def events(self, body: dict) -> Iterator[dict]:
        """同一个接口，边写边收：对方写出一点就送来一条事件，最后一条里是整份回话。连不上、限流的，还没开始收就重发。"""
        model, started = body["model"], False
        for attempt in range(self._retries + 1):
            is_last = attempt == self._retries
            try:
                with self._http.stream("POST", "/responses", json={**body, "stream": True}, timeout=self._timeout) as response:
                    if response.status_code == 200:
                        started = True
                        yield from _read_events(response)
                        return
                    response.read()
                    if is_last or not _worth_retrying(response):
                        raise _failure(response, model)
            except httpx.TimeoutException as error:
                raise IntentError("OpenAI 的接口太久没回话。") from error
            except httpx.TransportError as error:
                if is_last or started:  # 收到一半断的不重发：已经写出来的那些还得重写一遍、再收一次钱
                    raise IntentError("和 OpenAI 的接口断了线，检查网络。") from error
            time.sleep(RETRY_WAITS_SECONDS[min(attempt, len(RETRY_WAITS_SECONDS) - 1)])


def _read_events(response: httpx.Response) -> Iterator[dict]:
    for line in response.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            yield json.loads(line.removeprefix("data: "))


def _error_of(response: httpx.Response) -> dict:
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return {}
    return error if isinstance(error, dict) else {}


def _worth_retrying(response: httpx.Response) -> bool:
    if response.status_code >= 500:
        return True
    return response.status_code == 429 and _error_of(response).get("code") not in OUT_OF_MONEY_CODES


def _failure(response: httpx.Response, model: str) -> IntentError:
    """把出错的回话翻成给人看的一句话。"""
    status, error = response.status_code, _error_of(response)
    if error.get("code") in OUT_OF_MONEY_CODES:
        return IntentError("OpenAI 账户的额度用完了。")
    if status == 401:
        return IntentError("OpenAI 的密钥不对或者已经失效，检查 .env 里的 OPENAI_API_KEY。")
    if status == 403:
        return IntentError(f"这把密钥没有权限用 {model}。")
    if status == 404:
        return IntentError(f"没有 {model} 这个型号，检查 .env 里的 OPENAI_INTENT_MODEL。")
    if status == 429:
        return IntentError("OpenAI 那边说请求太快了，过一会儿再试。")
    return IntentError(f"OpenAI 接口报错（{status}）：{error.get('message') or response.text[:200]}")


def ask_gpt(client: GPTClient, model: str, instructions: str, message: str, schema_name: str, schema: dict) -> tuple[dict, float]:
    """发一次请求，回（接口的回话，等了几秒）。各种失败都翻成 IntentError，消息是给人看的。"""
    body = {
        "model": model,
        "instructions": instructions,
        "input": [{"role": "user", "content": message}],
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "store": False,
        "reasoning": {"effort": EFFORT},
        "text": {"format": {"type": "json_schema", "name": schema_name, "strict": True, "schema": schema}},
    }
    started = time.perf_counter()
    try:
        response = client.create(body)
        if response.status_code == 400 and str(_error_of(response).get("param") or "").startswith("reasoning"):
            # 有的型号回话前不会「先想一想」，不收这个参数：去掉再发一次
            body.pop("reasoning")
            response = client.create(body)
    except httpx.TimeoutException as error:
        raise IntentError("OpenAI 的接口太久没回话。") from error
    except httpx.TransportError as error:
        raise IntentError("没连上 OpenAI 的接口，检查网络。") from error
    return read_payload(response, model), time.perf_counter() - started


def read_payload(response: httpx.Response, model: str) -> dict:
    """接口的回话 → 里面的 JSON。出错的、不是约定格式的，都翻成 IntentError。"""
    if response.status_code != 200:
        raise _failure(response, model)
    try:
        payload = response.json()
    except ValueError as error:
        raise IntentError("OpenAI 回的不是 JSON。") from error
    if not isinstance(payload, dict):
        raise IntentError("OpenAI 回的不是约定的格式。")
    return payload


def usage_of(usage: dict | None) -> dict:
    """换成和 Claude 那边一样的四个数，页面和算钱的代码不用分两套。

    OpenAI 的 input_tokens 把读缓存的也算在里面，Claude 的不算，所以这里减掉；它写缓存不另外加价，记 0。
    """
    usage = usage or {}
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
    return {
        "input_tokens": max(0, (usage.get("input_tokens", 0) or 0) - cached),
        "output_tokens": usage.get("output_tokens", 0) or 0,
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": 0,
    }


def answer_of(payload: dict, doing: str) -> tuple[str, bool]:
    """从回话里取出（那段 JSON 文字，是不是因为安全规则不肯回）。被字数上限截断的算出错。"""
    if payload.get("status") == "incomplete":
        raise IntentError(f"{NAME} {doing}到一半被字数上限截断了，没拿到完整结果。")
    parts = [
        part
        for item in payload.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
    ]
    refused = any(part.get("type") == "refusal" for part in parts)
    text = "".join(part.get("text", "") for part in parts if part.get("type") == "output_text")
    return text, refused


def classify_with_gpt(
    text: str,
    *,
    client: GPTClient,
    model: str = DEFAULT_MODEL,
    few_shot: bool = True,
    history: list[dict] | None = None,
    attachments: int = 0,
    corrected: str = "",
) -> dict:
    """问一次 GPT：判断是哪件事、贴标签。参数和回的东西都和 classify_with_claude 一样。"""
    payload, seconds = ask_gpt(
        client, model, system_prompt(few_shot), user_message(text, history or [], attachments, corrected), "intent", OUTPUT_SCHEMA
    )
    extra = {"model": str(payload.get("model") or model), "usage": usage_of(payload.get("usage")), "seconds": round(seconds, 2)}
    answer, refused = answer_of(payload, "判断")
    if refused:
        return refused_result(NAME, extra)
    return read_judgement(answer, NAME, extra)


def rewrite_with_gpt(
    brief: str,
    *,
    task: str,
    style_label: str,
    style_stated: bool,
    model_label: str,
    skills: list[Skill],
    client: GPTClient,
    model: str,
    kind: str = "",
    shots: int = 0,
    has_image: bool = False,
) -> dict:
    """照着选中的 skill 卡片改写或写大纲。参数和回的东西都和 rewrite_with_claude 一样。没成抛 IntentError。"""
    contract = rewriting.contract_for(kind, shots)
    message = rewriting.user_message(
        brief, task=task, style_label=style_label, style_stated=style_stated, model_label=model_label, skills=skills,
        has_image=has_image,
    )
    payload, seconds = ask_gpt(client, model, contract.instructions, message, "rewrite", contract.schema)
    answer, refused = answer_of(payload, "改写")
    if refused:
        raise IntentError(f"{NAME} 因为安全规则没有改写这句话。")
    return {
        **contract.read(answer, NAME),
        "usage": usage_of(payload.get("usage")),
        "seconds": round(seconds, 2),
    }
