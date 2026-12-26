"""硅基流动的 MiniMax H3（生视频，按秒收费），和这家几个型号共用的小工具。

H3 是异步的：提交后只拿到一个编号 requestId，要拿编号反复去查，查到「成功」才有视频链接。
视频链接只留一小时，所以拿到链接马上下载到本机。

生图型号（Kolors、Z-Image、Qwen-Image）在 siliconflow_images.py，和 H3 用同一个密钥。

接口文档：
  https://api-docs.siliconflow.cn/docs/api/video-submit-post
  https://api-docs.siliconflow.cn/docs/api/video-status-post
"""

from __future__ import annotations

import httpx

from app.providers.base import (
    GenerationRequest,
    ParamField,
    ProviderError,
    QueryOutcome,
    RemoteState,
    SubmitOutcome,
    SubmitUncertainError,
    refuse_long_prompt,
)
from app.providers.http_support import (
    ASYNC_CALL_TIMEOUT_SECONDS,
    download_bytes,
    error_preview,
    extension_from_url,
    image_data_uri,
    image_placeholder,
    new_client,
    response_json,
    send_submit,
)
from app.tasks.models import Capability, ErrorKind

BASE_URL = "https://api.siliconflow.cn/v1"
H3_MODEL = "MiniMaxAI/MiniMax-H3"
H3_RESOLUTIONS = ("480p", "768p")
H3_DURATIONS_SECONDS = (5, 10, 15)
H3_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")
H3_YUAN_PER_SECOND = 0.5
H3_PROMPT_LIMIT = 7_000  # MiniMax 官方写的上限。硅基流动的文档没写，照官方的来
FIRST_FRAME_ROLE = "first_frame"
HTTP_GATEWAY_TIMEOUT = 504

# 状态码 → （失败大类，重试有没有意义，给人看的说明）
STATUS_MEANINGS: dict[int, tuple[ErrorKind, bool, str]] = {
    400: (ErrorKind.PROGRAM, False, "请求参数不对"),
    401: (ErrorKind.PROGRAM, False, "密钥不对"),
    402: (ErrorKind.PROVIDER, False, "账户余额不足"),
    403: (ErrorKind.PROVIDER, False, "没有权限，可能要先实名认证或充值"),
    404: (ErrorKind.PROGRAM, False, "接口地址或型号名不对"),
    429: (ErrorKind.PROVIDER, True, "请求太频繁，被限流"),
}
# 视频查询返回的 status → 我们自己的四种状态
VIDEO_STATES = {
    "InQueue": RemoteState.QUEUED,
    "InProgress": RemoteState.RUNNING,
    "Succeed": RemoteState.SUCCEEDED,
    "Failed": RemoteState.FAILED,
}


def auth_headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def error_from_response(response: httpx.Response) -> ProviderError:
    status = response.status_code
    if status in STATUS_MEANINGS:
        kind, retryable, meaning = STATUS_MEANINGS[status]
    elif status >= 500:
        kind, retryable, meaning = ErrorKind.PROVIDER, True, "对方服务器出错"
    else:
        kind, retryable, meaning = ErrorKind.PROGRAM, False, "请求被拒绝"
    return ProviderError(
        kind, f"{meaning}（HTTP {status}）：{error_preview(response)}", retryable=retryable
    )


class MiniMaxH3VideoProvider:
    name = "siliconflow-minimax-h3"
    label = "MiniMax H3（硅基流动，每秒 0.50 元）"
    capabilities = frozenset({Capability.TEXT_TO_VIDEO, Capability.IMAGE_TO_VIDEO})
    # 官方价格页只写了这一个价，没按清晰度分档，所以每一档都照它估
    cost_note = "每秒 0.50 元，各档清晰度都按这个价估"
    yuan_per_second = {resolution: H3_YUAN_PER_SECOND for resolution in H3_RESOLUTIONS}
    yuan_per_image = 0.0
    prompt_limit = H3_PROMPT_LIMIT

    def __init__(self, api_key: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._api_key = api_key
        self._transport = transport

    def supports_seed(self, capability: Capability) -> bool:
        return True

    def param_fields(self, capability: Capability) -> tuple[ParamField, ...]:
        return (
            ParamField("resolution", "清晰度", H3_RESOLUTIONS, H3_RESOLUTIONS[0]),
            ParamField("duration", "时长（秒）", H3_DURATIONS_SECONDS, H3_DURATIONS_SECONDS[0]),
            ParamField("ratio", "画面比例", H3_RATIOS, H3_RATIOS[0]),
        )

    async def submit(self, request: GenerationRequest) -> SubmitOutcome:
        refuse_long_prompt(request.prompt, self.prompt_limit)
        body = {
            "model": H3_MODEL,
            "prompt": request.prompt,
            "duration": request.params["duration"],
            "resolution": request.params["resolution"],
            "ratio": request.params["ratio"],
            "seed": request.seed,
        }
        logged_request = dict(body)
        if request.input_image_path:
            body["images"] = [
                {"url": image_data_uri(request.input_image_path), "role": FIRST_FRAME_ROLE}
            ]
            logged_request["images"] = [
                {"url": image_placeholder(request.input_image_path), "role": FIRST_FRAME_ROLE}
            ]

        async with new_client(self._transport, ASYNC_CALL_TIMEOUT_SECONDS) as client:
            response = await send_submit(
                client, f"{BASE_URL}/video/submit", auth_headers(self._api_key), body
            )
        if response.status_code == HTTP_GATEWAY_TIMEOUT:
            # 网关超时：请求可能已经到了后面的服务并开始计费，和「没等到回音」一样对待
            raise SubmitUncertainError("对方网关超时（HTTP 504），不知道任务建没建成")
        if response.status_code != 200:
            raise error_from_response(response)
        payload = response_json(response)
        request_id = payload.get("requestId")
        if not isinstance(request_id, str) or not request_id:
            raise ProviderError(
                ErrorKind.PROVIDER, "对方说提交成功，但返回里没有编号 requestId", retryable=False
            )
        return SubmitOutcome(
            raw_request=logged_request, raw_response=payload, provider_task_id=request_id
        )

    async def query(self, provider_task_id: str) -> QueryOutcome:
        async with new_client(self._transport, ASYNC_CALL_TIMEOUT_SECONDS) as client:
            response = await client.post(
                f"{BASE_URL}/video/status",
                headers=auth_headers(self._api_key),
                json={"requestId": provider_task_id},
            )
            if response.status_code != 200:
                # 查询出错不代表生成失败。抛出去，任务系统会记一笔，下一轮再问
                raise error_from_response(response)
            payload = response_json(response)
            state = VIDEO_STATES.get(payload.get("status"))
            if state is None:
                raise ProviderError(
                    ErrorKind.PROVIDER,
                    f"看不懂对方返回的状态：{payload.get('status')!r}",
                    retryable=True,
                )
            if state is RemoteState.FAILED:
                return QueryOutcome(
                    state,
                    payload,
                    error_kind=ErrorKind.MODEL_LIMIT,
                    error_message=f"模型生成失败：{payload.get('reason') or '对方没给原因'}",
                )
            if state is not RemoteState.SUCCEEDED:
                return QueryOutcome(state, payload)

            results = payload.get("results")
            video_url = first_url(results.get("videos") if isinstance(results, dict) else None)
            if video_url is None:
                return QueryOutcome(
                    RemoteState.FAILED,
                    payload,
                    error_kind=ErrorKind.PROVIDER,
                    error_message="对方说成功了，但返回里没有视频地址",
                )
            video_bytes = await download_bytes(client, video_url)

        return QueryOutcome(
            state,
            payload,
            result_bytes=video_bytes,
            result_extension=extension_from_url(video_url, default="mp4"),
        )


def first_url(items: object) -> str | None:
    """从 [{"url": "..."}] 这种返回里取第一个地址。对方的返回不能默认可信，逐层检查。"""
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        return None
    url = items[0].get("url")
    return url if isinstance(url, str) and url.startswith("http") else None
