"""真接口测试共用的小工具。

这些测试不联网，也不调收费接口：用 httpx 自带的 MockTransport 顶替网络，
我们自己写一个函数假装是对方的服务器，照官方文档里的返回格式回话。
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from app.providers.base import GenerationRequest
from app.tasks.models import Capability

TEST_API_KEY = "test-key-not-real"
RESULT_FILE_HOST = "files.example"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class RecordingServer:
    """假装是对方的服务器：记下收到的每个请求，并交给 respond 函数决定怎么回。"""

    def __init__(self, respond) -> None:
        self.requests: list[httpx.Request] = []
        self._respond = respond

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._respond(request)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def api_requests(self) -> list[httpx.Request]:
        """只看发给模型接口的请求，不算下载结果文件的。"""
        return [request for request in self.requests if request.url.host != RESULT_FILE_HOST]

    def body_of(self, index: int) -> dict:
        return json.loads(self.api_requests()[index].content)


def generation_request(
    capability: Capability, params: dict, image_path: Path | None = None
) -> GenerationRequest:
    return GenerationRequest(
        capability=capability,
        prompt="一只橘猫在窗台上晒太阳",
        seed=42,
        params=params,
        input_image_path=str(image_path) if image_path else None,
    )


def write_small_image(tmp_path: Path) -> Path:
    image_path = tmp_path / "input.png"
    image_path.write_bytes(PNG_SIGNATURE + b"fake-pixels")
    return image_path
