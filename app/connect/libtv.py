"""和 LibTV 的连接：平台后端替用户去调它的工具，人一直待在我们自己的页面上。

用户在页面上点一次「连接 LibTV」，去它的网页点同意，回来就连好了。以后令牌快到期时自动续。
令牌只在 app/connect/ 里用：不回给页面，不写日志，抛出去的错误里也不带。

别处只用三样：connected（连没连）、call()（调一个工具）、它们会抛的错（errors.py）。
页面上那几个按钮走 routes.py。
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import httpx

from app.connect.errors import CallUncertain, LoginFailed, NotConnected, NotSent, ToolFailed
from app.connect.grants import Grant, GrantFile
from app.connect.line import Line
from app.connect.mcp import MCPClient, TokenRefused
from app.connect.oauth import AuthServer, Refused

__all__ = ["CallUncertain", "LibTV", "LoginFailed", "NotConnected", "NotSent", "ToolFailed"]

MCP_URL = "https://mcp.liblib.tv/mcp"
LOGIN_SECONDS = 600.0  # 点了「连接 LibTV」以后，十分钟内要在那边点完同意
RENEW_AHEAD_SECONDS = 60.0
CHECK_SECONDS = 20.0  # 看一眼能不能用，最多等这么久，别把页面卡住
REVOKE_SECONDS = 15.0
# 同一个项目同时只能写一处，撞上了会整个退回来，什么都没做。它自己的说明也是「过一会儿原样再来」
TRY_LATER_CODES = ("PROJECT_WRITE_BUSY", "REVISION_CONFLICT", "REVISION_MISMATCH")
NO_CREDITS_NOTE = "还剩多少它不给程序查，要去 LibTV 网页的「积分管理」看。"

T = TypeVar("T")


@dataclass(frozen=True)
class Login:
    """点了「连接 LibTV」、还没回来的一次授权。"""

    client_id: str
    redirect_uri: str
    verifier: str = field(repr=False)
    started_at: float


class LibTV:
    def __init__(
        self,
        folder: Path,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
        url: str = MCP_URL,
    ) -> None:
        """folder：授权存在哪个文件夹（里面的 libtv.json）。url：平时就是真的 LibTV，走查页面时才指到本机假的那个。
        transport 和 clock 只有测试时才给。"""
        # 假的 LibTV 另存一个文件。混着用的话，真的那份令牌会被拿去给它看，它不认，平台就当授权过期，把真的删了
        self._grants = GrantFile(folder / ("libtv.json" if url == MCP_URL else "libtv_fake.json"))
        self._line = Line(transport)
        self._auth = AuthServer(url, self._line, clock)
        self._mcp = MCPClient(url, self._line)
        self._clock = clock
        self._logins: dict[str, Login] = {}  # 按 state 找
        self._renewals: set[asyncio.Task] = set()

    @property
    def connected(self) -> bool:
        return self._grants.read() is not None

    async def call(self, tool: str, arguments: dict) -> dict:
        """调一个工具，回它的结构化结果；没有就把文字当 JSON 解析，解析不了回 {"text": 原文}。

        除了在门口就被挡回来的（令牌过期、会话没了），绝不自动重发。
        """
        result = await self._with_token(lambda token: self._mcp.call(token, tool, arguments))
        return _read_result(tool, result)

    async def tools(self) -> list[dict]:
        """LibTV 现在有哪些工具，连同每个工具的参数说明。"""
        return await self._with_token(self._mcp.tools)

    async def status(self) -> dict:
        """给页面看的：连没连、能不能用、还剩多少积分。不带令牌，也不带账号信息。"""
        if not self.connected:
            return _status(False, False, "还没连接。在 LibTV 的页面上点同意，令牌只存在这台电脑上。")
        try:
            async with asyncio.timeout(CHECK_SECONDS):
                report = await self.call("doctor", {})
        except NotConnected as error:
            return _status(self.connected, False, f"{error}，要重新连一次。")
        except (ToolFailed, CallUncertain, TimeoutError) as error:
            return _status(True, False, f"授权还在，但现在用不了：{str(error) or 'LibTV 太久没回话'}。")
        admission = report.get("executionAdmission")
        if isinstance(admission, dict) and admission.get("canvasRun") is False:
            return _status(True, False, "连着，但 LibTV 现在不接新的生成，过一会儿再看。")
        return _status(True, True, "可以生成了，扣的是你 LibTV 账号里的积分。")

    async def start(self, redirect_uris: list[str]) -> str:
        """开始一次授权，回 LibTV 的授权网址。redirect_uris 里第一个是用户正开着的这个地址，同意以后就跳回那里。

        每次都新注册一个客户端，不留着旧编号：哪天 LibTV 把旧编号清掉了，人会卡在它的报错页上，我们却不知道。
        """
        state, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(64)
        try:
            client_id = await self._auth.register(redirect_uris)
            url = await self._auth.authorize_url(client_id, redirect_uris[0], state, verifier)
        except Refused as error:
            raise LoginFailed(f"LibTV 没让我们注册（{error}）") from error
        now = self._clock()
        self._logins = {key: login for key, login in self._logins.items() if now - login.started_at < LOGIN_SECONDS}
        self._logins[state] = Login(client_id, redirect_uris[0], verifier, now)
        return url

    async def finish(self, state: str, code: str, error: str) -> None:
        """用户从 LibTV 回来了：拿授权码换成令牌存好。没办成抛 LoginFailed。"""
        if self.connected:
            return  # 开了两个授权页，或者把成功那一页又刷新了一遍：已经连着，不用再换
        login = self._logins.pop(state, None)  # 用一次就没了
        if login is None or self._clock() - login.started_at > LOGIN_SECONDS:
            raise LoginFailed("这次授权过期了，或者不是从这个泡泡片场点开的")
        if error or not code:
            raise LoginFailed("你在 LibTV 那边没有点同意" if error == "access_denied" else "LibTV 没有给授权")
        try:
            grant = await self._auth.exchange(login.client_id, code, login.redirect_uri, login.verifier)
        except Refused as refused:
            raise LoginFailed(f"LibTV 没给令牌（{refused}）") from refused
        async with self._grants.only_me():
            self._grants.write(grant)
        self._mcp.forget_session()

    async def disconnect(self) -> str:
        """断开：先请 LibTV 作废这份授权，成不成都把本机的删掉。回一句给人看的话。"""
        async with self._grants.only_me():
            grant = self._grants.read()
            if grant is None:
                return "本来就没连着。"
            try:
                async with asyncio.timeout(REVOKE_SECONDS):
                    await self._auth.revoke(grant)
                said = "断开了。LibTV 那边的授权已经作废，这台电脑上存的也删了。"
            except (Refused, NotSent, TimeoutError) as error:
                why = str(error) or "LibTV 太久没回话"
                said = f"断开了，这台电脑上存的授权已经删掉。没能请 LibTV 作废它那边的，要等它自己过期。原因：{why}。"
            finally:
                self._grants.delete()
        self._mcp.forget_session()
        return said

    async def close(self) -> None:
        """关平台时调。续到一半的先等它存好：LibTV 已经换了新令牌，这边丢了就得重新连。"""
        await asyncio.gather(*self._renewals, return_exceptions=True)
        await self._line.close()

    async def _with_token(self, ask: Callable[[str], Awaitable[T]]) -> T:
        token = await self._token()
        try:
            return await ask(token)
        except TokenRefused:
            token = await self._token(refused=token)  # 没到时间它就不认了：续一把，原样再来
        try:
            return await ask(token)
        except TokenRefused as error:
            # 刚换的也不认，多半是它那边一时出了毛病。授权先留着：真被收回了，续期那一步会知道
            raise NotSent("LibTV 连刚换的令牌都不认，过一会儿再试，一直这样就断开重新连一次") from error

    async def _token(self, refused: str = "") -> str:
        """现在能用的令牌。快到期的，或者刚被 LibTV 退回来的那把（refused），先续一把新的。

        续期放在单独的任务里，外面等烦了取消掉，它也会做完、存好。
        不这样的话，LibTV 换了新令牌我们却没存下来，旧的再拿去换就会被当成盗用，整份授权都没了。
        """
        grant = self._grants.read()
        if grant is not None and self._good(grant, refused):
            return grant.access_token
        renewal = asyncio.create_task(self._renew(refused))
        self._renewals.add(renewal)  # 得有人一直拿着它，不然做到一半可能被当垃圾收走
        renewal.add_done_callback(self._renewals.discard)
        return await asyncio.shield(renewal)

    async def _renew(self, refused: str) -> str:
        async with self._grants.only_me():
            grant = self._grants.read()
            if grant is None:
                raise NotConnected("还没有授权")
            if self._good(grant, refused):
                return grant.access_token  # 排队的时候，别的调用或者另一个泡泡片场已经续好了
            try:
                fresh = await self._auth.renew(grant)
            except Refused as error:
                self._grants.delete()
                raise NotConnected(f"授权过期了，LibTV 不肯再续（{error}）") from error
            self._grants.write(fresh)
            return fresh.access_token

    def _good(self, grant: Grant, refused: str) -> bool:
        expiring = grant.expires_at and grant.expires_at - self._clock() < RENEW_AHEAD_SECONDS
        return not expiring and grant.access_token != refused


def _status(connected: bool, usable: bool, message: str) -> dict:
    return {
        "connected": connected,
        "usable": usable,
        "credits": None,  # 翻过它的工具，没有一个会报余额。照实说不知道，不拿会员档位的数字顶替
        "credits_note": NO_CREDITS_NOTE if connected else "",
        "message": message,
    }


def _read_result(tool: str, result: dict) -> dict:
    parts = result.get("content")
    if not isinstance(parts, list):
        parts = []
    text = "\n".join(str(part.get("text", "")) for part in parts if isinstance(part, dict) and part.get("type") == "text")
    if result.get("isError"):
        raise ToolFailed(text or f"{tool} 没做成，LibTV 没说原因", retryable=any(code in text for code in TRY_LATER_CODES))
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    try:
        payload = json.loads(text)
    except ValueError:
        return {"text": text}
    return payload if isinstance(payload, dict) else {"text": text}
