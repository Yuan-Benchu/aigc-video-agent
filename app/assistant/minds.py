"""替助手想事情的大模型：DeepSeek、Claude 和 GPT。接口有两种样子，这里包成同一个，外面不用管现在是谁在想。

走一步（step）＝把到现在为止的话和工具清单交过去，它回：说几句话，或者要用几样工具，或者两样都有。
要用工具的，turn.py 去办，把结果接在后面再走下一步；不用工具，这一轮就说完了。

它是一边写一边送回来的（流式）：写一份剧本要几十秒，得让人看着它一格一格长出来，不能对着转圈干等。

交给它的话（turns）是一条条普通的 dict，和哪一家无关：
  {"role": "user", "text": 话, "pictures": [图片路径]}
  {"role": "assistant", "text": 话, "calls": [{"id", "name", "input"}], "raw": (哪一家, 它的原话)}
  {"role": "tools", "results": [{"id", "text", "error", "picture"}]}
raw 只在同一轮里、同一家用：它想到哪了都记在里面，原样交回去才接得上。换了一家、换了一轮，就按 text 和 calls 重新摆。
"""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jiter import from_json  # Anthropic 的 SDK 带着的：写到一半的 JSON 也读得出来
from PIL import Image

from app.intent.claude import FALLBACK_BETA, FALLBACK_MODELS, IntentError, plain_errors, usage_of as claude_usage
from app.intent.gpt import answer_of, usage_of as gpt_usage

MAX_TOKENS = 32000  # 一步最多写这么多，想的那部分也算在里面。一份六十秒的分镜大约五千
EFFORT = "medium"  # 「想多深」
WAIT_SECONDS = 180.0  # 这么久一个字都没来，就当断了。写着的时候一直有东西来，不会碰到
TITLES_BETA = "thinking-display-titles-2026-12-01"  # 它在想的时候，给一句短标题：不然页面上要干等十几秒
CHINESE = re.compile(r"[\u4e00-\u9fff]")
PICTURE_SIDE = 1568  # 给大模型看的图，长边最多这么多像素，再大它也是先缩小再看


@dataclass(frozen=True)
class Call:
    """它要用一样工具。input 是 None：填的东西读不出来。"""

    id: str
    name: str
    input: dict | None


@dataclass(frozen=True)
class Step:
    text: str
    calls: tuple[Call, ...]
    raw: tuple[str, list]
    model: str
    usage: dict


# 边写边报：text 是正在说的话（到现在为止的整段），status 是它在想什么（一句短标题），thought 是它想的原话（DeepSeek 会送过来），tool 和 written 是正在填哪样工具、填到哪了
Show = Callable[..., None]


def half_written(text: str) -> dict:
    """写到一半的 JSON → 已经写出来的那部分。"""
    try:
        value = from_json(text.encode(), partial_mode="trailing-strings") if text.strip() else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _whole(text: str) -> dict | None:
    """写完的 JSON。读不出来回 None：宁可叫它重填，不能拿残缺的去存稿。"""
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def can_open(content: bytes) -> bool:
    """这张图打得开吗。只看后缀不够：坏图进了对话，后面每一句都会卡在它上面。"""
    try:
        with Image.open(io.BytesIO(content)) as picture:
            picture.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False
    return True


@lru_cache(maxsize=32)
def _encoded(path: Path) -> str:
    """给大模型看的那一份：缩小、转成 JPEG。用户传的原图不动，出图时用的还是原图。"""
    with Image.open(path) as picture:
        small = picture.convert("RGB")
        small.thumbnail((PICTURE_SIDE, PICTURE_SIDE))
        kept = io.BytesIO()
        small.save(kept, "JPEG", quality=90)
    return base64.b64encode(kept.getvalue()).decode("ascii")


class ClaudeMind:
    id, name = "claude", "Claude"

    def __init__(self, client, model: str) -> None:
        self._client, self.model = client.with_options(timeout=WAIT_SECONDS), model

    def step(self, system: str, tools: list[dict], turns: list[dict], show: Show, keep: int = 0) -> Step:
        """keep 是 turns 前面有几条下一轮还会原样再来：在那里做个记号，对方记得住，再来时只收很少的钱。"""
        request = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            # 规矩和工具每次都一样，叫对方记一小时：人看稿子常常要看上十几分钟
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            # 工具填到一半就送过来，不等填完
            "tools": [{**tool, "eager_input_streaming": True} for tool in tools],
            "messages": _claude_messages(turns, keep),
            "thinking": {"type": "adaptive", "display": "titles"},
            "output_config": {"effort": EFFORT},
            "cache_control": {"type": "ephemeral"},
            "betas": [TITLES_BETA],
        }
        if self.model in FALLBACK_MODELS:
            request["betas"], request["fallbacks"] = [*request["betas"], FALLBACK_BETA], "default"
        said, thought, tool, written, arguments = "", "", "", "", {}
        try:
            with plain_errors(self.model), self._client.beta.messages.stream(**request) as stream:
                for event in stream:
                    if event.type == "content_block_start" and event.content_block.type == "tool_use":
                        tool, written = event.content_block.name, ""
                        show(tool=tool, written="")
                    elif event.type == "content_block_stop" and event.content_block.type == "tool_use":
                        arguments[event.content_block.id] = written
                    elif event.type == "content_block_delta" and event.delta.type == "input_json_delta":
                        written += event.delta.partial_json
                        show(tool=tool, written=written)
                    elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                        said += event.delta.text
                        show(text=said)
                    elif event.type == "content_block_delta" and event.delta.type == "thinking_delta":
                        thought += event.delta.thinking
                        titles = [title for title in thought.split("\n")[:-1] if CHINESE.search(title)]  # 写完一句才换行；偶尔蹦出外文的，不给人看
                        show(status=titles[-1] if titles else "")
                response = stream.get_final_message()
        except ValueError as error:  # 工具那段 JSON 写坏了，SDK 直接报错，连是哪一次调用都拿不到
            raise IntentError("Claude 填的东西格式坏了。") from error
        if response.stop_reason == "refusal":
            raise IntentError("Claude 因为安全规则没有往下写。")
        if response.stop_reason not in ("end_turn", "tool_use", "stop_sequence"):
            raise IntentError("Claude 写到一半被截断了，没拿到完整的。")
        return Step(
            text="\n\n".join(block.text for block in response.content if block.type == "text" and block.text.strip()),
            calls=tuple(Call(block.id, block.name, _whole(arguments.get(block.id, ""))) for block in response.content if block.type == "tool_use"),
            raw=(self.id, response.content), model=response.model, usage=claude_usage(response.usage),
        )


def _claude_messages(turns: list[dict], keep: int) -> list[dict]:
    messages = []
    for turn in turns:
        if turn["role"] == "user":
            pictures = [{"type": "image", "source": _claude_picture(path)} for path in turn.get("pictures", [])]
            messages.append({"role": "user", "content": [*pictures, {"type": "text", "text": turn["text"]}]})
        elif turn["role"] == "tools":
            messages.append({"role": "user", "content": [_claude_result(result) for result in turn["results"]]})
        elif turn.get("raw") and turn["raw"][0] == ClaudeMind.id:
            messages.append({"role": "assistant", "content": turn["raw"][1]})
        else:
            said = [{"type": "text", "text": turn["text"]}] if turn["text"] else []
            messages.append({"role": "assistant", "content": [*said, *({"type": "tool_use", **call} for call in turn.get("calls", []))]})
    if keep:
        last = messages[keep - 1]["content"][-1]
        messages[keep - 1]["content"][-1] = {**last, "cache_control": {"type": "ephemeral"}}
    return messages


def _claude_picture(path: Path) -> dict:
    return {"type": "base64", "media_type": "image/jpeg", "data": _encoded(path)}


def _claude_result(result: dict) -> dict:
    content: list[dict] = [{"type": "text", "text": result["text"]}]
    if result.get("picture"):
        content.append({"type": "image", "source": _claude_picture(result["picture"])})
    return {"type": "tool_result", "tool_use_id": result["id"], "content": content, "is_error": result["error"]}


class GPTMind:
    id, name = "gpt", "GPT"

    def __init__(self, client, model: str) -> None:
        self._client, self.model = client.with_options(timeout=WAIT_SECONDS, max_retries=2), model

    def step(self, system: str, tools: list[dict], turns: list[dict], show: Show, keep: int = 0) -> Step:
        """keep 用不着：这两家自己会认出开头一样的部分。"""
        body = {
            "model": self.model, "instructions": system, "input": _gpt_input(turns, self.id), "max_output_tokens": MAX_TOKENS, "store": False,
            "reasoning": {"effort": EFFORT}, "include": ["reasoning.encrypted_content"],  # 不存在对方那里，它想到哪了就得自己带着
            "tools": [{"type": "function", "name": tool["name"], "description": tool["description"], "parameters": tool["input_schema"], "strict": False} for tool in tools],
        }
        said, thought, tool, written, payload = "", "", "", "", None
        for event in self._client.events(body):
            kind = event["type"]
            if kind == "response.output_text.delta":
                said += event["delta"]
                show(text=said)
            elif kind == "response.output_item.added" and event["item"]["type"] == "function_call":
                tool, written = event["item"]["name"], ""
                show(tool=tool, written="")
            elif kind == "response.function_call_arguments.delta":
                written += event["delta"]
                show(tool=tool, written=written)
            elif kind == "response.reasoning_text.delta":
                thought += event["delta"]
                show(thought=thought)
            elif kind in ("response.completed", "response.incomplete", "response.failed"):
                payload = event["response"]
            else:
                show()  # 它还在想，没什么可报的；用户点了停，也在这里停下
        if payload is None:
            raise IntentError(f"和 {self._client.house.company} 的接口断了线，检查网络。")
        if payload.get("status") == "failed":
            raise IntentError(f"{self._client.house.company} 接口报错：{(payload.get('error') or {}).get('message', '没说原因')}")
        text, refused = answer_of(payload, "写", self.name)
        if refused:
            raise IntentError(f"{self.name} 因为安全规则没有往下写。")
        calls = [item for item in payload["output"] if item["type"] == "function_call"]
        return Step(
            text=text.strip(), calls=tuple(Call(item["call_id"], item["name"], _whole(item["arguments"])) for item in calls),
            raw=(self.id, payload["output"]), model=payload.get("model") or self.model, usage=gpt_usage(payload.get("usage")),
        )


class DeepSeekMind(GPTMind):
    """接口和 GPT 一个样子，只是换一家。"""

    id, name = "deepseek", "DeepSeek"


def _gpt_input(turns: list[dict], mind_id: str) -> list[dict]:
    items = []
    for turn in turns:
        if turn["role"] == "user":
            pictures = [_gpt_picture(path) for path in turn.get("pictures", [])]
            items.append({"role": "user", "content": [*pictures, {"type": "input_text", "text": turn["text"]}]})
        elif turn["role"] == "tools":
            for result in turn["results"]:
                output = [{"type": "input_text", "text": result["text"]}, _gpt_picture(result["picture"])] if result.get("picture") else result["text"]
                items.append({"type": "function_call_output", "call_id": result["id"], "output": output})
        elif turn.get("raw") and turn["raw"][0] == mind_id:
            items += turn["raw"][1]
        else:
            if turn["text"]:
                items.append({"role": "assistant", "content": [{"type": "output_text", "text": turn["text"]}]})
            items += [
                {"type": "function_call", "call_id": call["id"], "name": call["name"], "arguments": json.dumps(call["input"], ensure_ascii=False)}
                for call in turn.get("calls", [])
            ]
    return items


def _gpt_picture(path: Path) -> dict:
    return {"type": "input_image", "image_url": f"data:image/jpeg;base64,{_encoded(path)}"}


def minds_for(state, who: str = "auto") -> list[ClaudeMind | GPTMind]:
    """填了密钥的几家，先 DeepSeek，再 Claude，再 GPT：前一家没回来，后一家接着办。用户点名要哪一家的，就只用那一家。"""
    minds = [
        DeepSeekMind(state.deepseek_client, state.deepseek_model) if state.deepseek_client is not None else None,
        ClaudeMind(state.intent_client, state.agent_model) if state.intent_client is not None else None,
        GPTMind(state.gpt_client, state.gpt_agent_model) if state.gpt_client is not None else None,
    ]
    return [mind for mind in minds if mind is not None and who in ("auto", mind.id)]
