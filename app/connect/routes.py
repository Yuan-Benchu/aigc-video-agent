"""页面上「连接 LibTV」用的四个接口。哪一个都不会把令牌交给页面。

  GET  /api/connect/libtv             连没连、能不能用、还剩多少积分（LibTV 不给查，会照实说）
  POST /api/connect/libtv/start       回 LibTV 的授权网址，页面拿它开一个新标签页
  GET  /api/connect/libtv/callback    人在那边点完同意，浏览器带着一次性的授权码跳回这里
  POST /api/connect/libtv/disconnect  请 LibTV 作废这份授权，再删掉本机存的

只认本机来的请求：全站的 LocalAccessMiddleware 已经把别的地址、别的网站发来的 POST 都挡掉了。
callback 本来就是从 LibTV 的网页跳回来的，没法按来源挡，靠一次性的 state 认：对不上就什么都不做。
"""

from __future__ import annotations

import json
from html import escape
from string import Template

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from app.connect.libtv import LibTV, LoginFailed, NotConnected, NotSent

router = APIRouter(prefix="/api/connect/libtv")

# 平台平时开在这几个地址上，注册时一起报给 LibTV。开在别的端口也能连：正开着的那个地址总会报上去
USUAL_CALLBACKS = tuple(
    f"http://{host}:{port}{router.prefix}/callback" for port in (8765, 8766) for host in ("127.0.0.1", "localhost")
)

PAGE = Template("""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>$title</title>
  <link rel="icon" href="/bunny.svg" type="image/svg+xml">
  <link rel="stylesheet" href="/style.css">
  <link rel="stylesheet" href="/studio.css">
  <style>
    body { display: grid; place-items: center; padding: var(--space-4); }
    main { width: min(100%, 440px); text-align: center; }
    h1 { display: block; margin: var(--space-4) 0 var(--space-2); }
    p { color: var(--ink-soft); }
  </style>
</head>
<body>
  <main class="card">
    <img src="/bunny.svg" alt="" width="64" height="64">
    <h1>$title</h1>
    <p>$detail</p>
  </main>
  <script>
    // 网址里有一次性的授权码，用完就从地址栏和历史记录里抹掉
    history.replaceState(null, "", location.pathname);
    // 喊打开这一页的那一页重读一遍状态。不用 window.opener：中间去过别的网站，它可能已经断了
    new BroadcastChannel("libtv").postMessage({ connected: $connected });
  </script>
</body>
</html>
""")


def _libtv(request: Request) -> LibTV:
    return request.app.state.libtv


def _page(title: str, detail: str, connected: bool) -> HTMLResponse:
    html = PAGE.substitute(title=escape(title), detail=escape(detail), connected=json.dumps(connected))
    return HTMLResponse(html, status_code=200 if connected else 400, headers={"Cache-Control": "no-store"})


@router.get("")
async def read_status(request: Request) -> dict:
    return await _libtv(request).status()


@router.post("/start")
async def start(request: Request) -> dict:
    libtv = _libtv(request)
    if libtv.connected:
        raise HTTPException(status_code=409, detail="已经连着 LibTV 了。要换一个账号，先点「断开」。")
    here = str(request.url_for("libtv_callback"))  # 从 localhost 打开的就跳回 localhost：换了地址，浏览器会当成两个网站
    try:
        url = await libtv.start([here, *(other for other in USUAL_CALLBACKS if other != here)])
    except (LoginFailed, NotSent) as error:
        raise HTTPException(status_code=502, detail=f"{error}。过一会儿再点一次「连接 LibTV」。") from error
    return {"url": url}


@router.get("/callback", name="libtv_callback", include_in_schema=False)
async def callback(request: Request, state: str = "", code: str = "", error: str = "") -> HTMLResponse:
    # 服务的访问日志会记下整个网址。授权码已经拿到手了，把它从这次请求里抹掉，日志里只留路径
    request.scope["query_string"] = b""
    try:
        await _libtv(request).finish(state, code, error)
    except (LoginFailed, NotConnected, NotSent) as failure:
        return _page("没连上", f"{failure}。回泡泡片场再点一次「连接 LibTV」。", connected=False)
    return _page("连好了，可以关掉这一页", "泡泡片场那一页会自己刷新，接着用就行。", connected=True)


@router.post("/disconnect")
async def disconnect(request: Request) -> dict:
    try:
        return {"connected": False, "message": await _libtv(request).disconnect()}
    except NotConnected as error:
        raise HTTPException(status_code=500, detail=f"没断开：{error}") from error
