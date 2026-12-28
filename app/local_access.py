"""只认本机来的请求：看来访地址、Host 头，和浏览器说的来源。

小程序是例外：它发来的请求总带着微信的来源，照上面的规矩一条都进不来。带对了通行码（.env 里的 MINIPROGRAM_KEY）就放行，
别的网页不知道通行码，还是冒充不了。来访地址照样要是本机：放到服务器上，也只收同一台机器上的反向代理转过来的。
"""

import hmac
import re
from ipaddress import ip_address

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def _from_this_machine(scope: Scope) -> bool:
    """来访地址是不是这台电脑。Host 头是对方自己写的，只看它，局域网里的机器照样能冒充。"""
    client = scope.get("client")
    if client is None or client[0] == "testclient":  # 没有网络地址的，和进程内的测试
        return True
    try:
        address = ip_address(client[0])
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


KEY_HEADER = "x-studio-key"


def _allowed(scope: Scope, key: str) -> bool:
    if not _from_this_machine(scope):
        return False
    headers = Headers(scope=scope)
    if key and hmac.compare_digest(headers.get(KEY_HEADER, "").encode(), key.encode()):
        return True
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
    def __init__(self, app: ASGIApp, key: str = "") -> None:
        self.app, self.key = app, key  # key 空着就是没开小程序那条路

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

        if not _allowed(scope, self.key):
            response = PlainTextResponse("请从本机工作台发起请求。", status_code=403)
            await response(scope, receive, protect)
            return
        await self.app(scope, receive, protect)
