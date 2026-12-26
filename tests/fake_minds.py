"""假的大模型，照两家真接口的样子一点一点往回送字。测试用它，走查页面的脚本也用它（scripts/smoke_assistant.py）。

一步写成一个 dict：{"think": ["在想的标题"], "say": "说的话", "use": [("工具名", {填的格子})], "stop": 可以不写}。
"""

from __future__ import annotations

import json
from itertools import count

import httpx
import httpx2  # Anthropic 的 SDK 用的是它

from app.intent.claude import build_client
from app.intent.gpt import GPTClient

PIECE = 24  # 一次送这么多个字
_numbers = count(1)


def _pieces(text: str) -> list[str]:
    return [text[start : start + PIECE] for start in range(0, len(text), PIECE)]


def claude_events(step: dict) -> list[bytes]:
    """一步 → Anthropic 流式接口的一串事件。"""
    events: list[dict] = [{"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 8000, "cache_creation_input_tokens": 0},
    }}]
    blocks: list[tuple[dict, list[dict]]] = []
    if step.get("think"):
        blocks.append(({"type": "thinking", "thinking": "", "signature": ""},
                       [*({"type": "thinking_delta", "thinking": f"{title}\n"} for title in step["think"]), {"type": "signature_delta", "signature": "sig"}]))
    if step.get("say"):
        blocks.append(({"type": "text", "text": ""}, [{"type": "text_delta", "text": piece} for piece in _pieces(step["say"])]))
    for name, given in step.get("use", []):
        written = given if isinstance(given, str) else json.dumps(given, ensure_ascii=False)
        blocks.append(({"type": "tool_use", "id": f"toolu_{next(_numbers)}", "name": name, "input": {}},
                       [{"type": "input_json_delta", "partial_json": piece} for piece in _pieces(written)]))
    for index, (start, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events += [{"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas]
        events.append({"type": "content_block_stop", "index": index})
    stop = step.get("stop") or ("tool_use" if step.get("use") else "end_turn")
    events += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 200}}, {"type": "message_stop"}]
    return [f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n".encode() for event in events]


def gpt_events(step: dict) -> list[bytes]:
    """一步 → OpenAI Responses 接口的一串事件。"""
    events: list[dict] = [{"type": "response.created"}]
    output: list[dict] = []
    if step.get("say"):
        events += [{"type": "response.output_text.delta", "delta": piece} for piece in _pieces(step["say"])]
        output.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": step["say"]}]})
    for name, given in step.get("use", []):
        written = given if isinstance(given, str) else json.dumps(given, ensure_ascii=False)
        call = {"type": "function_call", "call_id": f"call_{next(_numbers)}", "name": name, "arguments": written}
        events.append({"type": "response.output_item.added", "item": {**call, "arguments": ""}})
        events += [{"type": "response.function_call_arguments.delta", "delta": piece} for piece in _pieces(written)]
        output.append(call)
    events.append({"type": "response.completed", "response": {
        "status": "completed", "model": "gpt-6.2-sol", "output": output, "usage": {"input_tokens": 100, "output_tokens": 200, "input_tokens_details": {"cached_tokens": 0}},
    }})
    return [f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode() for event in events]


class Script:
    """照剧本演的大模型：问一次，演一步。asked 是它收到的每一次请求；演完了还来问，就说「没词了」。

    一步里写 "cut": 异常，就是送到一半断线。一步也可以是数字（接口回这个错误码）、异常（断线），或者一个函数（拿请求当场决定演哪一步）。
    """

    def __init__(self, *steps) -> None:
        self.steps = list(steps)
        self.asked: list[dict] = []

    def _next(self, request):
        body = json.loads(request.content)
        self.asked.append(body)
        step = self.steps.pop(0) if self.steps else {"say": "没词了"}
        return step(body) if callable(step) else step

    def claude(self, request: httpx2.Request) -> httpx2.Response:
        return self._reply(request, claude_events, httpx2.Response)

    def gpt(self, request: httpx.Request) -> httpx.Response:
        return self._reply(request, gpt_events, httpx.Response)

    def _reply(self, request, events, response):
        step = self._next(request)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, int):
            return response(step, json={"type": "error", "error": {"type": "api_error", "message": "假的错"}})
        if "cut" in step:
            return response(200, headers={"content-type": "text/event-stream"}, content=_cut_short(events(step), step["cut"]))
        return response(200, headers={"content-type": "text/event-stream"}, content=b"".join(events(step)))


def _cut_short(events: list[bytes], error: Exception):
    yield from events[: len(events) // 2]
    raise error


def fake_claude(script: Script):
    return build_client("not-real", http_client=httpx2.Client(transport=httpx2.MockTransport(script.claude)), max_retries=0)


def fake_gpt(script: Script, retries: int = 0) -> GPTClient:
    return GPTClient("not-real", transport=httpx.MockTransport(script.gpt), retries=retries)
