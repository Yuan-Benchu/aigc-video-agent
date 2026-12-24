"""假的 LibTV，开在本机的一个端口上：授权页、授权服务、MCP 服务、存文件的地方都有。不联网，不扣积分。

拿它走查页面（scripts/smoke_libtv.py），也能照着演示一遍。先起它，再另开一个 PowerShell 窗口，让平台连它：

    python scripts/fake_libtv.py --port 8799
    $env:LIBTV_MCP_URL = "http://127.0.0.1:8799/mcp"
    $env:DATA_DIR = "demo_data"        换个数据文件夹，假片子就不会混进真的生成记录。用完整个删掉
    然后在这个窗口里照常启动平台

它的授权另存一个文件（libtv_fake.json），真的那份碰不到。
授权和 MCP 的规矩用的是测试里那一套（tests/connect_helpers.py）：PKCE 真的算一遍，授权码只能用一次，令牌不对就回 401。
交上来的每一条，「生成」出来的都是同一段现画的短片，想换成别的就用 --clip 指一段。
"""

from __future__ import annotations

import argparse
import itertools
import sys
import tempfile
import time
from html import escape
from pathlib import Path
from urllib.parse import quote

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import httpx
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Route

from tests.connect_helpers import ORIGIN, FakeLibTV, ToolError

PROJECT = "0123456789abcdef0123456789abcdef"
MAKING_SECONDS = 2.0  # 一条片子装作做这么久，页面上的「生成中」才看得见
# 这几个网址转给测试里那个假 LibTV 去回
PASSED_ON = (
    ("GET", "/.well-known/oauth-protected-resource"), ("GET", "/.well-known/oauth-authorization-server"),
    ("POST", "/register"), ("POST", "/token"), ("POST", "/revoke"), ("POST", "/mcp"),
)
KEPT_HEADERS = ("content-type", "mcp-session-id", "www-authenticate")

CONSENT = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>假的 LibTV</title><body style="font:16px/1.7 system-ui;max-width:420px;margin:15vh auto;padding:0 20px">
<h1 style="font-size:20px">「{client}」想连接你的 LibTV 账号</h1><p>这是本机的假页面，点了不会碰到真的账号。</p>
<p><a id="agree" href="/agree?{query}">同意</a>　<a id="refuse" href="/refuse?{query}">不同意</a></p></body></html>"""


class Canvas:
    """假的画布：建项目、收首帧图、交生成、查状态、读节点。回话的样子照以前真实调用的返回写，只留用得到的字段。"""

    def __init__(self, base: str, clip_type: str) -> None:
        self._base, self._clip_type = base, clip_type
        self._numbers = itertools.count(1)
        self.files: dict[str, bytes] = {}
        self.images: set[str] = set()
        self.clips: dict[str, dict] = {}
        self.holding = False  # 走查「片子做到一半断开」时用：先别做完

    def tools(self) -> dict:
        return {
            "list_projects": lambda given: {"data": {"projectMetaList": []}},
            "create_project": lambda given: {"projectId": PROJECT, "status": "completed"},
            "target_project": lambda given: {"projectId": PROJECT, "canEdit": True},
            "upload_ticket": self.upload_ticket,
            "upload_complete": lambda given: {"file_ref": given["path"]},
            "upload_media": self.upload_media,
            "create_node": self.create_node,
            "task_status": self.task_status,
            "read_node": self.read_node,
        }

    def upload_ticket(self, given: dict) -> dict:
        path = f"files/{next(self._numbers)}-{given['file_name']}"
        part = {"partNumber": 1, "url": f"{self._base}/{path}?Signature=fake", "method": "PUT"}
        return {"uploadId": "0A1B", "path": path, "parts": [part]}

    def upload_media(self, given: dict) -> dict:
        if given["fileRef"] not in self.files:
            raise ToolError("FILE_NOT_FOUND: 图还没传上来")
        node = f"i-{next(self._numbers)}"
        self.images.add(node)
        return {"status": "completed", "nodeId": node, "resource": {"review": {"state": "passed"}}}

    def create_node(self, given: dict) -> dict:
        frame = given.get("startFrameNode")
        if frame and frame not in self.images:
            raise ToolError("NODE_VALIDATION_FAILED: startFrameNode 不在这个项目里")
        if frame and given["model"] == "kling-v4-5" and "ratio" in given["params"]:
            raise ToolError("NODE_VALIDATION_FAILED: 给了首帧图，比例跟着图走，不能再传 ratio")
        number = next(self._numbers)
        self.clips[f"v-{number}"] = {"task": f"2026{number:06d}", "name": given["name"], "started": time.time()}
        return {"ok": True, "status": "accepted", "task_id": f"2026{number:06d}", "operationResult": {"subjectNodeId": f"v-{number}"}}

    def task_status(self, given: dict) -> dict:
        node = next(node for node, clip in self.clips.items() if clip["task"] == given["task_id"])
        if self.holding or time.time() - self.clips[node]["started"] < MAKING_SECONDS:
            return {"readiness": "PROCESSING", "outcome": None, "error": None, "artifacts": []}
        return {"readiness": "TERMINAL_READY", "outcome": "SUCCEEDED", "error": None, "artifacts": [{"kind": "video", "node_key": node}]}

    def read_node(self, given: dict) -> dict:
        node = next((node for node, clip in self.clips.items() if given["node"] in (node, clip["name"])), None)
        if node is None:
            raise ToolError("NODE_NOT_FOUND: 没有这个节点")
        task = {"taskId": self.clips[node]["task"], "status": 2}
        return {"nodeId": node, "node": {"data": {"url": [f"{self._base}/clip/{node}.{self._clip_type}"], "taskInfo": task}}}


def draw_clip() -> bytes:
    """现画两秒：太阳从左边走到右边。用 VP8 编码，浏览器放得了，也不用另外装 ffmpeg。"""
    height, width, count = 480, 848, 48
    sky = np.linspace((235, 190, 120), (150, 205, 250), height).astype(np.uint8)[:, None].repeat(width, axis=1)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.webm"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), 24, (width, height))
        for index in range(count):
            frame = sky.copy()
            cv2.circle(frame, (120 + index * (width - 240) // count, 190), 58, (90, 200, 255), -1, cv2.LINE_AA)
            cv2.rectangle(frame, (0, 360), (width, height), (140, 110, 60), -1)
            writer.write(frame)
        writer.release()
        return path.read_bytes()


def fake_app(base: str, clip: bytes, clip_type: str) -> Starlette:
    """base 是这个服务自己的地址，比如 http://127.0.0.1:8799。clip_type 是片子的扩展名。"""
    fake, canvas = FakeLibTV(), Canvas(base, clip_type)
    fake.tools |= canvas.tools()
    fake.sse_piece = 64  # 照真的那样一小段一小段推

    def swap(content: bytes, old: str, new: str) -> bytes:
        for one, other in ((old, new), (quote(old, safe=""), quote(new, safe=""))):
            content = content.replace(one.encode(), other.encode())
        return content

    async def relay(request: Request) -> Response:
        """转给测试里那个假 LibTV。它只认真的网址，所以进来时换成真的，出去时换回本机的。"""
        fake.now = time.time()
        asked = httpx.Request(
            request.method, ORIGIN + request.url.path,
            headers={name: value for name, value in request.headers.items() if name not in ("host", "content-length")},
            content=swap(await request.body(), base, ORIGIN),
        )
        reply = await fake.transport.handle_async_request(asked)
        headers = {name: value for name, value in reply.headers.items() if name in KEPT_HEADERS}
        if reply.headers.get("content-type", "").startswith("text/event-stream"):
            return StreamingResponse(reply.aiter_raw(), headers=headers)
        return Response(swap(await reply.aread(), ORIGIN, base), reply.status_code, headers=headers)

    async def authorize(request: Request) -> Response:
        client = fake.clients[request.query_params["client_id"]]["client_name"]
        page = CONSENT.format(client=escape(client), query=escape(request.url.query))
        return HTMLResponse(page, headers={"Cross-Origin-Opener-Policy": "same-origin"})  # 真网站常带这个头，会切断 window.opener

    async def answer(request: Request) -> Response:
        url = f"{ORIGIN}/authorize?{swap(request.url.query.encode(), base, ORIGIN).decode()}"
        return RedirectResponse(fake.agree(url) if request.url.path == "/agree" else fake.refuse(url), 302)

    async def store(request: Request) -> Response:
        if "content-type" in request.headers:  # 真的签名地址，多带一个头签名就对不上
            return Response("SignatureDoesNotMatch", 403)
        canvas.files[request.url.path.lstrip("/")] = await request.body()
        return Response()

    async def ran(request: Request) -> Response:
        """给走查的脚本核对：真的跑过哪些工具，参数是什么。"""
        return JSONResponse(fake.ran)

    async def hold(request: Request) -> Response:
        canvas.holding = request.url.path == "/hold"
        return Response()

    async def take_back(request: Request) -> Response:
        """用户在 LibTV 那边把授权收回了。"""
        fake.access_tokens.clear(), fake.refresh_tokens.clear()
        return Response()

    return Starlette(routes=[
        Route("/authorize", authorize),
        Route("/agree", answer),
        Route("/refuse", answer),
        Route("/files/{name}", store, methods=["PUT"]),
        Route("/clip/{name}", lambda request: Response(clip)),
        Route("/ran", ran),
        Route("/hold", hold),
        Route("/let-go", hold),
        Route("/take-back", take_back),
        *(Route(path, relay, methods=[method]) for method, path in PASSED_ON),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="假的 LibTV，只在本机，不扣积分")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--clip", type=Path, help="拿哪段片子当「生成」的结果。不给就现画一段")
    args = parser.parse_args()
    clip = args.clip.read_bytes() if args.clip else draw_clip()
    clip_type = args.clip.suffix.lstrip(".") if args.clip else "webm"
    uvicorn.run(fake_app(f"http://127.0.0.1:{args.port}", clip, clip_type), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
