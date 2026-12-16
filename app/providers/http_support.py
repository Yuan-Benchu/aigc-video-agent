"""几家真接口共用的 HTTP 小工具：发请求、下载结果、把本机图片变成能塞进请求里的文字。"""

from __future__ import annotations

import base64
from pathlib import Path
from urllib.parse import urlparse

import httpx

from app.providers.base import ProviderError, SubmitUncertainError
from app.tasks.models import ErrorKind

CONNECT_TIMEOUT_SECONDS = 10.0
SYNC_IMAGE_TIMEOUT_SECONDS = 180.0  # 同步生图：这一次请求要等到模型把图画完
ASYNC_CALL_TIMEOUT_SECONDS = 30.0  # 异步提交和查询：对方只是登记或查表，应该很快
DOWNLOAD_TIMEOUT_SECONDS = 300.0
DOWNLOAD_ATTEMPTS = 3
ERROR_BODY_PREVIEW_CHARACTERS = 300
MIME_BY_EXTENSION = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "bmp": "image/bmp",
}


class DownloadFailed(Exception):
    """对方已经生成好了，但结果文件没能下载下来。"""


def new_client(
    transport: httpx.AsyncBaseTransport | None, read_timeout_seconds: float
) -> httpx.AsyncClient:
    timeout = httpx.Timeout(read_timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS)
    return httpx.AsyncClient(transport=transport, timeout=timeout)


async def send_submit(
    client: httpx.AsyncClient, url: str, headers: dict, body: dict, files: list | None = None
) -> httpx.Response:
    """发「提交生成」的请求，并把网络层的出错分成两种。

    连接都没建立：请求肯定没发出去，可以放心重试。
    连接建立之后才断或超时：对方可能已经收到，不能重发。

    平时 body 按 JSON 发。给了 files 就改成表单上传（body 是表单里的文字项），有的接口要这样收图片。
    """
    try:
        if files:
            return await client.post(url, headers=headers, data=body, files=files)
        return await client.post(url, headers=headers, json=body)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as error:
        raise ProviderError(
            ErrorKind.NETWORK, f"连不上模型接口：{error!r}", retryable=True
        ) from error
    except httpx.TransportError as error:
        raise SubmitUncertainError(f"请求发出后没等到回音：{error!r}") from error


async def download_bytes(client: httpx.AsyncClient, url: str) -> bytes:
    """下载结果文件。结果链接过一阵就失效，所以拿到链接要马上下载。"""
    last_error: Exception | None = None
    for _ in range(DOWNLOAD_ATTEMPTS):
        try:
            response = await client.get(
                url, timeout=DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=True
            )
            response.raise_for_status()
            return response.content
        except httpx.HTTPError as error:
            last_error = error
    raise DownloadFailed(f"结果文件下载了 {DOWNLOAD_ATTEMPTS} 次都没成功：{last_error!r}")


async def download_generated_image(client: httpx.AsyncClient, url: str) -> bytes:
    """同步生图拿到链接后下载。下载不下来也不让任务系统重试。

    图已经生成、钱已经算了，再提交一次就是再生成一张、再收一次钱。
    """
    try:
        return await download_bytes(client, url)
    except DownloadFailed as error:
        raise ProviderError(ErrorKind.NETWORK, str(error), retryable=False) from error


def response_json(response: httpx.Response) -> dict:
    """对方的返回不一定是 JSON 对象（有的出错时只回一句话），统一包成字典。"""
    try:
        payload = response.json()
    except ValueError:
        return {"text": response.text[:ERROR_BODY_PREVIEW_CHARACTERS]}
    return payload if isinstance(payload, dict) else {"text": str(payload)}


def error_preview(response: httpx.Response) -> str:
    return response.text[:ERROR_BODY_PREVIEW_CHARACTERS]


def image_data_uri(image_path: str) -> str:
    """把本机图片变成 data:image/png;base64,... 这种写法，直接放进请求体。

    这样不需要先把图片传到一个公网地址。
    """
    path = Path(image_path)
    mime_type = MIME_BY_EXTENSION.get(path.suffix.lstrip(".").lower(), "image/png")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def image_placeholder(image_path: str) -> str:
    """存进记录里的替身：整段 base64 太长，记一句话就够了。"""
    path = Path(image_path)
    return f"<本机图片 {path.name}，{path.stat().st_size} 字节，请求里是 base64>"


def extension_from_url(url: str, default: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lstrip(".").lower()
    return suffix if suffix.isalnum() and suffix else default
