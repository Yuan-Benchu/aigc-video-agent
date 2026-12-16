"""本机页面的浏览器请求检查。服务仍应只监听回环地址。"""

import re

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def _allowed(scope: Scope) -> bool:
    headers = Headers(scope=scope)
    hosts = headers.getlist("host")
    if len(hosts) != 1:
        return False
    host = hosts[0].lower()
    match = re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\]|testserver)(?::([0-9]{1,5}))?", host)
    if not match:
        return False
    name, port = match.groups()
    # 仅允许进程内 TestClient 的虚拟服务器使用测试域名。
    if name == "testserver" and (scope.get("server") or ("",))[0] != "testserver":
        return False
    if port and not 1 <= int(port) <= 65535:
        return False
    if scope["method"] in {"GET", "HEAD", "OPTIONS"}:
        return True

    # 同站不同端口也不能替当前页面提交。无浏览器头的命令行请求仍然可用。
    sites = headers.getlist("sec-fetch-site")
    if sites and sites != ["same-origin"]:
        return False
    origins = headers.getlist("origin")
    if not origins:
        return True
    scheme = scope["scheme"]
    default = "443" if scheme == "https" else "80"
    expected = {f"{scheme}://{name}:{port or default}"}
    if not port or port == default:
        expected.add(f"{scheme}://{name}")
    return len(origins) == 1 and origins[0].lower() in expected


class LocalAccessMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def protect(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.append("Content-Security-Policy", "frame-ancestors 'none'")
                headers["X-Frame-Options"] = "DENY"
            await send(message)

        if not _allowed(scope):
            response = PlainTextResponse("请从本机工作台发起请求。", status_code=403)
            await response(scope, receive, protect)
            return
        await self.app(scope, receive, protect)
