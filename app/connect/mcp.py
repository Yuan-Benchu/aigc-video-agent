"""最小的 MCP 客户端：握手、列工具、调工具，走 Streamable HTTP。

一次调用就是一个 POST，里面装一条 JSON-RPC 请求。对方可能直接回一份 JSON，也可能回一条 SSE 流：
先推几条进度，最后一条才是结果。两种都收，进度不看。

最要紧的是分清「能不能再发一次」，因为多发一次生成，就可能多扣一次积分：
- 连不上，或者握手没成：工具肯定没跑，抛 NotSent。
- 令牌不对（401）、会话没了（404）：在门口就被挡回来了，工具也没跑。换好令牌、重新握手，原样再发。
- 断线、超时、对方服务器出错（5xx）：说不准它做了没有，抛 CallUncertain，绝不重发。

协议：https://modelcontextprotocol.io/specification/2025-06-18/basic/transports
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
from contextlib import suppress
from dataclasses import dataclass

import httpx

from app.connect.errors import CallUncertain, NotSent, ToolFailed
from app.connect.line import NEVER_LEFT, Line
from app.providers.http_support import ERROR_BODY_PREVIEW_CHARACTERS

# 不用更新的 2025-11-25：那一版允许对方中途挂断，要我们过会儿回来接着取，这里用不上
PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "paopao-studio", "version": "1.0"}
HANDSHAKE_SECONDS = 30.0
ANSWER_SECONDS = 300.0  # 一次调用从头到尾最多等这么久。LibTV 收一张首帧图，见过要 270 秒的
TAIL_SECONDS = 1.0
MAX_TOOL_PAGES = 50
INTERNAL_ERROR = -32603
LINE_END = re.compile(rb"\r\n|\n|\r(?!\Z)")  # 末尾的 \r 先留着：后半个 \n 可能还在下一段里


class TokenRefused(Exception):
    """对方不认这把令牌（401）。"""


class SessionGone(Exception):
    """对方不认这个会话了：放久了过期，或者它重启过。"""


@dataclass(frozen=True)
class Session:
    id: str  # 对方没给就是空的，说明它不记会话
    version: str


class MCPClient:
    def __init__(self, url: str, line: Line) -> None:
        self._url = url
        self._line = line
        self._session: Session | None = None
        self._greeting = asyncio.Lock()
        self._ids = itertools.count(1)

    async def call(self, token: str, tool: str, arguments: dict) -> dict:
        """调一个工具，原样回它的结果（content、structuredContent、isError）。"""
        return await self._request(token, "tools/call", {"name": tool, "arguments": arguments})

    async def tools(self, token: str) -> list[dict]:
        """对方现在有哪些工具。一次给不完，它会分几页给。"""
        tools, params = [], {}
        for _ in range(MAX_TOOL_PAGES):
            page = await self._request(token, "tools/list", params)
            tools += page.get("tools") or []
            if not page.get("nextCursor"):
                break
            params = {"cursor": page["nextCursor"]}
        return tools

    def forget_session(self) -> None:
        """换了账号：旧会话是用旧账号开的，别再用。"""
        self._session = None

    async def _request(self, token: str, method: str, params: dict) -> dict:
        session = await self._session_for(token)
        try:
            return await self._ask(token, method, params, session)
        except SessionGone:
            session = await self._session_for(token, instead_of=session)
        try:
            return await self._ask(token, method, params, session)
        except SessionGone as error:
            raise NotSent("LibTV 连着两次不认会话") from error

    async def _session_for(self, token: str, instead_of: Session | None = None) -> Session:
        """现在用着的会话。还没有，或者就是刚被退回来的那个，才重新握手。几个调用一起来也只握一次。"""
        async with self._greeting:
            if self._session is None or self._session is instead_of:
                self._session = None
                self._session = await self._shake_hands(token)
            return self._session

    async def _shake_hands(self, token: str) -> Session:
        hello = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO}
        try:
            reply, headers = await self._post(token, "initialize", hello, None, HANDSHAKE_SECONDS)
            version = reply.get("protocolVersion")
            session = Session(headers.get("mcp-session-id", ""), version if isinstance(version, str) else PROTOCOL_VERSION)
            await self._post(token, "notifications/initialized", None, session, HANDSHAKE_SECONDS)
        except (CallUncertain, SessionGone) as error:
            raise NotSent(f"和 LibTV 握手没成：{error}") from error  # 说不准的是握手，工具肯定还没调
        return session

    async def _ask(self, token: str, method: str, params: dict, session: Session) -> dict:
        reply, _ = await self._post(token, method, params, session, ANSWER_SECONDS)
        return reply

    async def _post(
        self, token: str, method: str, params: dict | None, session: Session | None, seconds: float
    ) -> tuple[dict, httpx.Headers]:
        """发一条消息，回（结果，响应头）。通知（notifications/ 开头的）没有编号，对方也不回答。"""
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        is_notice = method.startswith("notifications/")
        if not is_notice:
            message["id"] = next(self._ids)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json, text/event-stream"}
        if session is not None:
            headers["MCP-Protocol-Version"] = session.version
            if session.id:
                headers["Mcp-Session-Id"] = session.id
        try:
            async with asyncio.timeout(seconds), self._line.use() as client:
                async with client.stream("POST", self._url, headers=headers, json=message) as response:
                    await _check(response, session)
                    if is_notice:
                        await response.aread()  # 回话要读完，这条连接才能接着用
                        return {}, response.headers
                    answer = await _answer_in(response, message["id"])
        except NEVER_LEFT as error:
            raise NotSent(f"连不上 LibTV（{error!r}）") from error
        except TimeoutError as error:
            raise CallUncertain(f"等了 {seconds:.0f} 秒没有结果") from error
        except httpx.LocalProtocolError:  # 请求头不合规矩，没发出去。它的报错会把请求头整个抄进来，里面有令牌，不能往外写
            raise NotSent("请求没发出去，存下来的授权坏了，断开再连一次") from None
        except httpx.RequestError as error:
            raise CallUncertain(f"连接断了（{error!r}）") from error
        if answer is None:
            raise CallUncertain("没给结果就断开了")
        return _result_of(answer), response.headers


async def _check(response: httpx.Response, session: Session | None) -> None:
    status = response.status_code
    if status in (200, 202):
        return
    if status == 401:
        raise TokenRefused
    body = (await response.aread()).decode("utf-8", errors="replace")
    # 有的网关、代理出错时会把收到的请求头原样贴回来。这段话要写到页面和记录里，先把令牌抠掉
    token = response.request.headers["Authorization"].removeprefix("Bearer ")
    body = body.replace(token, "（令牌）")[:ERROR_BODY_PREVIEW_CHARACTERS]
    # 会话没了，协议规定回 404，官方 SDK 的老版本回的是 400
    if session is not None and session.id and (status == 404 or status == 400 and "session" in body.lower()):
        raise SessionGone(f"HTTP {status}")
    if status >= 500:
        raise CallUncertain(f"LibTV 的服务器出错了（HTTP {status}）")
    raise ToolFailed(f"LibTV 没收这次请求（HTTP {status}）：{body}", retryable=status == 429)


async def _answer_in(response: httpx.Response, wanted: int) -> dict | None:
    """等到编号是 wanted 的那条回答。流断了还没等到，回 None。"""
    if not response.headers.get("content-type", "").lower().startswith("text/event-stream"):
        return _pick(await response.aread(), wanted)
    events, chunks = EventReader(), response.aiter_bytes()
    async for chunk in chunks:
        for event in events.feed(chunk):
            if answer := _pick(event, wanted):
                # 后面只剩收尾，读完它，这条连接才能接着用。它要是迟迟不收，就不等了，答案已经有了
                with suppress(TimeoutError, httpx.RequestError):
                    async with asyncio.timeout(TAIL_SECONDS):
                        async for _ in chunks:
                            pass
                return answer
    return None


class EventReader:
    """把 SSE 流里一段段的字节拼回一条条事件，只要 data 那几行。

    按字节拼：一段可能断在半个汉字或者 \\r\\n 中间。
    不用 httpx 自带的 aiter_lines：它把 U+2028 这类字符也当成换行，提示词里混进一个，整条结果就解析不了。
    """

    def __init__(self) -> None:
        self._unfinished = b""
        self._data: list[bytes] = []

    def feed(self, chunk: bytes) -> list[bytes]:
        *lines, self._unfinished = LINE_END.split(self._unfinished + chunk)
        events = []
        for line in lines:
            if line.startswith(b"data:"):
                self._data.append(line.removeprefix(b"data:").removeprefix(b" "))
            elif not line and self._data:  # 空行是一条事件的结尾
                events.append(b"\n".join(self._data))
                self._data = []
        return events


def _pick(body: bytes, wanted: int) -> dict | None:
    """这一段是不是我们等的回答。进度、解析不了的都不是。"""
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    for message in payload if isinstance(payload, list) else [payload]:
        # 对方也能反过来问我们。两边的编号各数各的，会撞上，带 method 的就不是回答
        if isinstance(message, dict) and message.get("id") == wanted and "method" not in message:
            return message
    return None


def _result_of(answer: dict) -> dict:
    error = answer.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        raise ToolFailed(f"{error.get('message') or 'LibTV 没说原因'}（{code}）", retryable=code == INTERNAL_ERROR)
    result = answer.get("result")
    return result if isinstance(result, dict) else {}
