"""假的 LibTV：授权服务加 MCP 服务，都在测试进程里，不联网，也不碰真账号。

照它公开的元数据和它用的官方 Python SDK（1.29.1）的规矩回话，该较真的地方都较真：PKCE 真的算一遍，
授权码只能用一次，续期令牌换过就作废、旧的再用一次就把整份授权收回，会话不认识就回 404。
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
from fastapi import FastAPI

from app.connect.libtv import MCP_URL, LibTV
from app.connect.routes import router
from app.local_access import LocalAccessMiddleware

ORIGIN = "https://mcp.liblib.tv"
TOKEN_LASTS_SECONDS = 3600
SCOPES = [f"libtv:{name}" for name in (
    "account:read", "project:read", "project:write", "media:write", "task:write", "export:write",
)]
# 这两份是 2026-12-25 从它公开的 /.well-known/ 抄的
RESOURCE_METADATA = {
    "resource": MCP_URL,
    "authorization_servers": [f"{ORIGIN}/"],
    "scopes_supported": SCOPES,
}
SERVER_METADATA = {
    "issuer": f"{ORIGIN}/",
    "authorization_endpoint": f"{ORIGIN}/authorize",
    "token_endpoint": f"{ORIGIN}/token",
    "registration_endpoint": f"{ORIGIN}/register",
    "scopes_supported": SCOPES,
    "response_types_supported": ["code"],
    "grant_types_supported": ["authorization_code", "refresh_token"],
    "token_endpoint_auth_methods_supported": ["client_secret_post", "client_secret_basic", "none"],
    "revocation_endpoint": f"{ORIGIN}/revoke",
    "code_challenge_methods_supported": ["S256"],
}
DOCTOR = {
    "status": "ready",
    "executionAdmission": {"canvasRun": True, "agentStart": True, "videoSelection": True},
    "identity": {"userId": 10086, "nickname": "某个昵称"},
}
SUPPORTED_VERSIONS = ("2025-03-26", "2025-06-18", "2025-11-25")

Respond = Callable[[httpx.Request], Awaitable[httpx.Response]]


class ToolError(Exception):
    """假工具说没做成。"""


class FakeLibTV:
    def __init__(self) -> None:
        self.now = 1_798_000_000.0  # 假的钟：测「一小时以后」不用真等
        self.requests: list[httpx.Request] = []
        self.clients: dict[str, dict] = {}
        self.codes: dict[str, dict] = {}
        self.access_tokens: dict[str, tuple[str, float]] = {}  # 令牌 → （哪个客户端的，什么时候过期）
        self.refresh_tokens: dict[str, str] = {}  # 还能换的续期令牌 → 哪个客户端的
        self.spent_refresh_tokens: dict[str, str] = {}
        self.renewals = 0
        self.sessions: dict[str, bool] = {}  # 会话 → 握手走完没有
        self.ran: list[tuple[str, dict]] = []  # 真的跑过的工具
        self.issued: set[str] = set()  # 发出去过的每一个不该让别人看到的字符串
        self.tools: dict[str, Callable[[dict], dict | str]] = {"doctor": lambda _: DOCTOR, "echo": lambda given: given}
        self.sse_piece = 0  # 大于 0 就改用 SSE 回话，每次只推这么多字节
        self.tools_per_page = 1
        # 想让它出毛病时换掉：能在真的处理之前、之后插手，也可以干脆不处理
        self.meddle: Callable[[httpx.Request, Respond], Awaitable[httpx.Response]] | None = None

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._receive)

    def clock(self) -> float:
        return self.now

    # ---- 用户在它的网页上做的事 ----

    def agree(self, authorize_url: str) -> str:
        """用户点了同意。回浏览器接下来要跳去的地址。"""
        asked = self._read_authorize_url(authorize_url)
        code = self._new_secret("code")
        self.codes[code] = asked
        return f"{asked['redirect_uri']}?{urlencode({'code': code, 'state': asked['state']})}"

    def refuse(self, authorize_url: str) -> str:
        asked = self._read_authorize_url(authorize_url)
        said = {"error": "access_denied", "error_description": "<b>no</b>", "state": asked["state"]}
        return f"{asked['redirect_uri']}?{urlencode(said)}"

    def _read_authorize_url(self, url: str) -> dict:
        assert url.startswith(f"{ORIGIN}/authorize?")
        asked = {name: values[0] for name, values in parse_qs(urlsplit(url).query).items()}
        assert asked["redirect_uri"] in self.clients[asked["client_id"]]["redirect_uris"]
        assert (asked["response_type"], asked["code_challenge_method"]) == ("code", "S256")
        assert asked["resource"] == MCP_URL and len(asked["state"]) >= 32
        return asked

    # ---- 收请求 ----

    async def _receive(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.meddle is not None:
            return await self.meddle(request, self._respond)
        return await self._respond(request)

    async def _respond(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "mcp.liblib.tv" and request.url.scheme == "https"
        await asyncio.sleep(0)  # 真的服务不会瞬间回话：让同时来的几个请求有机会交错
        answers = {
            ("GET", "/.well-known/oauth-protected-resource"): lambda: httpx.Response(200, json=RESOURCE_METADATA),
            ("GET", "/.well-known/oauth-authorization-server"): lambda: httpx.Response(200, json=SERVER_METADATA),
            ("POST", "/register"): lambda: self._register(json.loads(request.content)),
            ("POST", "/token"): lambda: self._token(_form(request)),
            ("POST", "/revoke"): lambda: self._revoke(_form(request)),
            ("POST", "/mcp"): lambda: self._mcp(request),
        }
        return answers[request.method, request.url.path]()

    def _register(self, asked: dict) -> httpx.Response:
        assert asked["token_endpoint_auth_method"] == "none"
        assert {"authorization_code", "refresh_token"} <= set(asked["grant_types"]) and "code" in asked["response_types"]
        client_id = f"client-{len(self.clients) + 1}"
        self.clients[client_id] = asked
        return httpx.Response(201, json={**asked, "client_id": client_id})

    def _token(self, form: dict) -> httpx.Response:
        client_id = form["client_id"]
        assert client_id in self.clients and form["resource"] == MCP_URL
        if form["grant_type"] == "authorization_code":
            self.issued.add(form["code_verifier"])
            asked = self.codes.pop(form["code"], None)
            digest = hashlib.sha256(form["code_verifier"].encode()).digest()
            if (
                asked is None
                or asked["client_id"] != client_id
                or asked["redirect_uri"] != form["redirect_uri"]
                or asked["code_challenge"] != base64.urlsafe_b64encode(digest).decode().rstrip("=")
            ):
                return _refused("invalid_grant")
            return self._new_tokens(client_id)
        old = form["refresh_token"]
        if old in self.spent_refresh_tokens:  # 换过一次的又来换：当成被盗，整份授权收回
            self._forget_client(client_id)
            return _refused("invalid_grant")
        if self.refresh_tokens.pop(old, None) != client_id:
            return _refused("invalid_grant")
        self.spent_refresh_tokens[old] = client_id
        self.renewals += 1
        return self._new_tokens(client_id)

    def _new_tokens(self, client_id: str) -> httpx.Response:
        access, refresh = self._new_secret("access"), self._new_secret("refresh")
        self.access_tokens[access] = (client_id, self.now + TOKEN_LASTS_SECONDS)
        self.refresh_tokens[refresh] = client_id
        return httpx.Response(200, json={
            "access_token": access, "token_type": "Bearer", "expires_in": TOKEN_LASTS_SECONDS, "refresh_token": refresh,
        })

    def _revoke(self, form: dict) -> httpx.Response:
        if "client_secret" not in form:  # 1.29.1 的毛病：公共客户端没有密钥，它也非要这一项
            return _refused("invalid_request")
        if form["token"] in self.refresh_tokens or form["token"] in self.access_tokens:
            self._forget_client(form["client_id"])
        return httpx.Response(200)

    def _forget_client(self, client_id: str) -> None:
        self.access_tokens = {token: owner for token, owner in self.access_tokens.items() if owner[0] != client_id}
        self.refresh_tokens = {token: owner for token, owner in self.refresh_tokens.items() if owner != client_id}

    def _new_secret(self, kind: str) -> str:
        secret = f"{kind}-{secrets.token_urlsafe(24)}"
        self.issued.add(secret)
        return secret

    # ---- MCP ----

    def _mcp(self, request: httpx.Request) -> httpx.Response:
        token = request.headers["authorization"].removeprefix("Bearer ")
        if self.access_tokens.get(token, ("", 0.0))[1] <= self.now:
            return httpx.Response(401, json={"error": "invalid_token"}, headers={"WWW-Authenticate": "Bearer"})
        assert {"application/json", "text/event-stream"} <= {
            part.strip() for part in request.headers["accept"].split(",")
        }
        message = json.loads(request.content)
        if message["method"] == "initialize":
            session = secrets.token_hex(16)
            self.sessions[session] = False
            version = message["params"]["protocolVersion"]
            assert version in SUPPORTED_VERSIONS
            result = {"protocolVersion": version, "capabilities": {"tools": {}}, "serverInfo": {"name": "fake"}}
            return self._reply(message["id"], {"result": result}, {"Mcp-Session-Id": session})

        session = request.headers.get("mcp-session-id")
        if session not in self.sessions:
            return httpx.Response(404, json=_rpc_error("server-error", -32600, "Session not found"))
        assert request.headers["mcp-protocol-version"] in SUPPORTED_VERSIONS
        if message["method"] == "notifications/initialized":
            self.sessions[session] = True
            return httpx.Response(202)
        assert self.sessions[session], "还没握完手就来调工具"
        if message["method"] == "tools/list":
            return self._reply(message["id"], {"result": self._page_of_tools(message["params"])})
        return self._reply(message["id"], self._run(message["params"]))

    def _page_of_tools(self, params: dict) -> dict:
        start = int(params.get("cursor", 0))
        names = sorted(self.tools)
        end = start + self.tools_per_page
        page = {"tools": [{"name": name, "inputSchema": {"type": "object"}} for name in names[start:end]]}
        return page | ({"nextCursor": str(end)} if end < len(names) else {})

    def _run(self, params: dict) -> dict:
        name, arguments = params["name"], params["arguments"]
        if name not in self.tools:
            return {"error": {"code": -32602, "message": f"Unknown tool: {name}"}}
        self.ran.append((name, arguments))
        try:
            made = self.tools[name](arguments)
        except ToolError as error:
            text = f"Error executing tool {name}: {error}"
            return {"result": {"content": [{"type": "text", "text": text}], "isError": True}}
        if isinstance(made, str):
            return {"result": {"content": [{"type": "text", "text": made}]}}
        text = json.dumps(made, ensure_ascii=False)
        return {"result": {"content": [{"type": "text", "text": text}], "structuredContent": made}}

    def _reply(self, message_id: int, body: dict, headers: dict | None = None) -> httpx.Response:
        message = {"jsonrpc": "2.0", "id": message_id, **body}
        if not self.sse_piece:
            return httpx.Response(200, json=message, headers=headers)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream; charset=utf-8", **(headers or {})},
            content=_pieces(_sse_stream(message), self.sse_piece),
        )


def _form(request: httpx.Request) -> dict:
    # keep_blank_values：真的服务收到「client_secret=」也算有这一项
    return {name: values[0] for name, values in parse_qs(request.content.decode(), keep_blank_values=True).items()}


def _refused(error: str) -> httpx.Response:
    return httpx.Response(400, json={"error": error, "error_description": "对方的原话，不该出现在我们这边"})


def _rpc_error(message_id: int | str, code: int, text: str) -> dict:
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": text}}


def _sse_stream(message: dict) -> bytes:
    """真的流里除了结果还有别的：心跳、进度、对方反过来问我们的（编号可能正好和我们的一样）。"""
    progress = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 5.2, "message": "在做了"}}
    ping = {"jsonrpc": "2.0", "id": message["id"], "method": "ping"}
    stream = ": ping - 2026-12-25\r\n\r\nid: 1\r\ndata: \r\n\r\n"
    for item in (progress, ping, message):
        lines = json.dumps(item, ensure_ascii=False, indent=1).split("\n")  # 一条消息可以分几行 data 写
        stream += "event: message\r\n" + "".join(f"data: {line}\r\n" for line in lines) + "\r\n"
    return stream.encode("utf-8")


async def _pieces(content: bytes, size: int) -> AsyncIterator[bytes]:
    for start in range(0, len(content), size):
        yield content[start:start + size]


def studio_with(fake: FakeLibTV, folder: Path) -> FastAPI:
    """只装了连接这几个接口的小平台。本机请求的规矩和真平台用的是同一个。"""
    app = FastAPI()
    app.add_middleware(LocalAccessMiddleware)
    app.include_router(router)
    app.state.libtv = LibTV(folder, fake.transport, fake.clock)
    return app


async def connect(libtv: LibTV, fake: FakeLibTV) -> None:
    """不经过页面，直接把一次授权走完。"""
    url = await libtv.start(["http://127.0.0.1:8765/api/connect/libtv/callback"])
    back = parse_qs(urlsplit(fake.agree(url)).query)
    await libtv.finish(back["state"][0], back["code"][0], "")
