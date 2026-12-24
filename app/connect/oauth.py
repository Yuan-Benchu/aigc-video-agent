"""和 LibTV 的授权服务打交道：注册、拿授权码换令牌、续期、作废。

连一次要走这几步（OAuth 2.1 加 PKCE）：
1. 问清楚它的几个网址在哪，再注册成它的一个客户端。我们没有密钥可藏，注册的是「公共客户端」。
2. 编一串随机字留在手里，只把它的摘要写进授权网址。人去 LibTV 的网页上点同意。
3. 浏览器带回一个一次性的授权码，拿它加上手里那串字换令牌。授权码就算被人看到，没有那串字也换不成。
4. 令牌一小时过期，拿续期令牌换一套新的。换过一次，旧的续期令牌就作废了。

出错时只往外说它的错误码，不带它的原话：这几步的来回里都有令牌。
只有它照规矩给了错误码，才算拒绝（Refused）；别的一律当成这会儿不行（NotSent）。
续期被拒绝就要请用户重新连，不能因为中间的防火墙拦了一下就当真。

协议：https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin

import httpx

from app.connect.errors import NotSent
from app.connect.grants import Grant
from app.connect.line import Line
from app.providers.http_support import response_json

CLIENT_NAME = "泡泡片场"  # LibTV 的授权页会写「谁想连你的账号」
ANSWER_SECONDS = 15.0  # 每个请求从头到尾最多等这么久。续一次期最多三个请求，加起来要比锁的寿命短（grants.py）


class Refused(Exception):
    """授权服务明确说不行。内容是它的错误码，比如 invalid_grant。"""


@dataclass(frozen=True)
class Endpoints:
    authorize: str
    token: str
    register: str
    revoke: str


class AuthServer:
    def __init__(self, resource: str, line: Line, clock: Callable[[], float] = time.time) -> None:
        """resource：要连的 MCP 地址。令牌只对它有效。"""
        self._resource = resource
        self._line = line
        self._clock = clock
        self._endpoints: Endpoints | None = None

    async def register(self, redirect_uris: list[str]) -> str:
        """注册成它的一个客户端，回客户端编号。redirect_uris 是用户同意以后允许跳回来的几个地址。"""
        reply = await self._send(
            "POST",
            (await self._find_endpoints()).register,
            json={
                "client_name": CLIENT_NAME,
                "redirect_uris": redirect_uris,
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        if not isinstance(reply.get("client_id"), str):
            raise NotSent("LibTV 的授权服务没给客户端编号")
        return reply["client_id"]

    async def authorize_url(self, client_id: str, redirect_uri: str, state: str, verifier: str) -> str:
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        # 不写 scope（要哪些权限）：不写就是 LibTV 默认的那一套，以前连它的客户端也都没写
        params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "state": state,
            "code_challenge": base64.urlsafe_b64encode(digest).decode("ascii").rstrip("="),
            "code_challenge_method": "S256",
            "resource": self._resource,
        }
        return str(httpx.URL((await self._find_endpoints()).authorize).copy_merge_params(params))

    async def exchange(self, client_id: str, code: str, redirect_uri: str, verifier: str) -> Grant:
        """拿授权码换令牌。"""
        form = {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri, "code_verifier": verifier}
        return await self._ask_for_tokens(client_id, form)

    async def renew(self, grant: Grant) -> Grant:
        """拿续期令牌换一套新的。没等到回音时，对方可能已经换过了，那旧的就不能再用，只能重新连。"""
        if not grant.refresh_token:
            raise Refused("它没给续期的令牌")
        form = {"grant_type": "refresh_token", "refresh_token": grant.refresh_token}
        return await self._ask_for_tokens(grant.client_id, form, grant.refresh_token)

    async def revoke(self, grant: Grant) -> None:
        """让 LibTV 作废这份授权。"""
        url = (await self._find_endpoints()).revoke
        for kind, token in (("refresh_token", grant.refresh_token), ("access_token", grant.access_token)):
            if not token:
                continue
            form = {"token": token, "token_type_hint": kind, "client_id": grant.client_id}
            try:
                await self._send("POST", url, data=form)
            except Refused:
                # LibTV 用的官方 SDK（1.29.1）有个毛病：没有密钥的客户端，它也要表单里有 client_secret 这一项，空的就行
                await self._send("POST", url, data=form | {"client_secret": ""})

    async def _ask_for_tokens(self, client_id: str, form: dict, old_refresh_token: str = "") -> Grant:
        asked_at = self._clock()
        reply = await self._send(
            "POST",
            (await self._find_endpoints()).token,
            data=form | {"client_id": client_id, "resource": self._resource},
        )
        token, lasts = reply.get("access_token"), reply.get("expires_in")
        if not isinstance(token, str) or not token:
            raise NotSent("LibTV 的授权服务没给令牌")
        return Grant(
            client_id=client_id,
            access_token=token,
            refresh_token=reply.get("refresh_token") or old_refresh_token,  # 没给新的，就是旧的接着用
            expires_at=asked_at + lasts if isinstance(lasts, (int, float)) else 0.0,
        )

    async def _find_endpoints(self) -> Endpoints:
        """先问 MCP 地址「你归哪个授权服务管」，再问那个服务它的几个网址。问到了就记着。"""
        if self._endpoints is None:
            resource = await self._send("GET", urljoin(self._resource, "/.well-known/oauth-protected-resource"))
            issuer = (resource.get("authorization_servers") or [self._resource])[0]
            found = await self._send("GET", urljoin(issuer, "/.well-known/oauth-authorization-server"))
            if "S256" not in (found.get("code_challenge_methods_supported") or []):
                raise NotSent("LibTV 的授权服务没说支持 PKCE")  # 没有这一道，授权码被人看到就能换走令牌
            names = ("authorization_endpoint", "token_endpoint", "registration_endpoint", "revocation_endpoint")
            urls = [found.get(name) for name in names]
            # 它自己走 https，给的网址就都得是 https，不然令牌会明着发出去。走查用的假 LibTV 在本机，走的是 http
            secure = f"{httpx.URL(self._resource).scheme}://"
            if not all(isinstance(url, str) and url.startswith(secure) for url in urls):
                raise NotSent("LibTV 的授权服务给的网址不全，或者不是 https")
            self._endpoints = Endpoints(*urls)
        return self._endpoints

    async def _send(self, method: str, url: str, **body) -> dict:
        try:
            async with asyncio.timeout(ANSWER_SECONDS), self._line.use() as client:
                response = await client.request(method, url, **body)
        except (httpx.RequestError, TimeoutError) as error:
            raise NotSent(f"连不上 LibTV 的授权服务（{error!r}）") from error
        reply = response_json(response)
        if response.is_success:
            return reply
        code = str(reply.get("error", ""))
        if response.status_code in (400, 401, 403) and re.fullmatch(r"[a-z_]{1,40}", code):
            raise Refused(code)
        raise NotSent(f"LibTV 的授权服务这会儿不行（HTTP {response.status_code}）")
