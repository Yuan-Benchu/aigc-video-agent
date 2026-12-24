"""阿里百炼的两个生视频型号，万相 wan3.0-video 和 HappyWan：文生视频和图生视频，按秒收费。同一个地址，只是型号名和几个参数不同。

只能异步调用：提交后拿到一个任务号 task_id，再拿任务号去查，查到 SUCCEEDED 才有视频链接。
任务号和视频链接都只留 24 小时。

几个默认值会多花钱或让结果对不上，所以这里每次都明确写出来：
- resolution 不写就是 1080P（最贵的一档）。
- audio 不写就带声音。
- 万相的 prompt_extend 不写就会自动改写提示词，生成的东西和你写的提示词就对不上了。HappyWan 没有这个开关。
- HappyWan 的 duration 不写就由它自己定几秒，最长 45 秒，一条能多花十几块。
提示词太长时对方会悄悄截掉后面的，所以超了就不交。

接口文档：https://help.aliyun.com/zh/model-studio/wan3-video-generation-api-reference
          https://help.aliyun.com/zh/model-studio/happywan-video-generation-api-reference
错误码：https://help.aliyun.com/zh/model-studio/error-code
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
    extension_from_url,
    image_data_uri,
    image_placeholder,
    new_client,
    response_json,
    send_submit,
)
from app.tasks.models import Capability, ErrorKind

# 接口还支持 1080P（每秒 1.2 元），万相最长 30 秒、HappyWan 最长 45 秒。这里故意不放进选项，免得点错一次花几十块
YUAN_PER_SECOND = {"480P": 0.3, "720P": 0.6}
DURATIONS_SECONDS = (2, 3, 5, 10)
TEXT_TO_VIDEO_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")
RATIO_FOLLOW_INPUT_IMAGE = "adaptive"
FIRST_FRAME_TYPE = "first_frame"
SERVER_TIMEOUT_CODE = "RequestTimeOut"

# 错误码开头 → （失败大类，重试有没有意义，给人看的说明）。从上往下，先配上的算数，
# 所以「额度用完」要排在笼统的「限流」前面。
ERROR_CODE_RULES: tuple[tuple[tuple[str, ...], ErrorKind, bool, str], ...] = (
    (("InvalidApiKey", "invalid_api_key"), ErrorKind.PROGRAM, False, "密钥不对"),
    (
        ("DataInspectionFailed", "data_inspection_failed"),
        ErrorKind.PROMPT,
        False,
        "内容审核没通过",
    ),
    (
        ("Throttling.AllocationQuota", "AllocationQuota", "insufficient_quota"),
        ErrorKind.PROVIDER,
        False,
        "额度用完了",
    ),
    (("Arrearage", "INSUFFICIENT_BALANCE"), ErrorKind.PROVIDER, False, "账户欠费或余额不足"),  # 后一个是 12-25 真碰到的，文档里没写
    (
        ("Throttling", "LimitRequests", "limit_requests", "rate_limit_exceeded"),
        ErrorKind.PROVIDER,
        True,
        "请求太频繁，被限流",
    ),
    (("InvalidParameter", "invalid_request"), ErrorKind.PROGRAM, False, "请求参数不对"),
    (
        ("ModelNotFound", "model_not_found", "AccessDenied", "access_denied", "Model."),
        ErrorKind.PROGRAM,
        False,
        "型号名不对，或这个账号没有权限",
    ),
)
TASK_STATES = {
    "PENDING": RemoteState.QUEUED,
    "RUNNING": RemoteState.RUNNING,
    "SUCCEEDED": RemoteState.SUCCEEDED,
    "FAILED": RemoteState.FAILED,
}
# 这两种不是「生成失败」，是任务本身没了，单独说明
GONE_TASK_MESSAGES = {
    "CANCELED": "任务被取消了",
    "UNKNOWN": "对方查不到这个任务，多半是任务号过了 24 小时已失效",
}


def base_url_for(workspace_id: str) -> str:
    """百炼的接口地址里带着业务空间编号（Workspace ID），北京地域。"""
    return f"https://{workspace_id}.cn-beijing.maas.aliyuncs.com/api/v1"


def classify_error(code: str, http_status: int) -> tuple[ErrorKind, bool, str]:
    for prefixes, kind, retryable, meaning in ERROR_CODE_RULES:
        if code.startswith(prefixes):
            return kind, retryable, meaning
    if http_status >= 500:
        return ErrorKind.PROVIDER, True, "对方服务器出错"
    return ErrorKind.PROGRAM, False, "请求被拒绝"


def submit_error(payload: dict, http_status: int) -> Exception:
    """提交被拒绝时该抛哪种错。生视频和生图的出错格式一样，共用这一个。"""
    code = str(payload.get("code", ""))
    if code == SERVER_TIMEOUT_CODE:
        # 对方自己处理超时：任务可能已经建了，和「没等到回音」一样对待
        return SubmitUncertainError("对方处理超时（RequestTimeOut），不知道生成了没有")
    kind, retryable, meaning = classify_error(code, http_status)
    return ProviderError(
        kind,
        f"{meaning}（{code or http_status}）：{payload.get('message', '')}",
        retryable=retryable,
    )


class Wan3VideoProvider:
    name = "bailian-wan3-video"
    label = "万相 wan3.0（阿里百炼，480P 每秒 0.3 元）"
    capabilities = frozenset({Capability.TEXT_TO_VIDEO, Capability.IMAGE_TO_VIDEO})
    cost_note = "480P 每秒 0.3 元，720P 每秒 0.6 元。生成失败不收费"
    yuan_per_second = YUAN_PER_SECOND
    yuan_per_image = 0.0
    model = "wan3.0-video"  # 百炼里的型号名
    prompt_limit = 20_000

    def __init__(
        self,
        api_key: str,
        workspace_id: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url_for(workspace_id)
        self._transport = transport

    def supports_seed(self, capability: Capability) -> bool:
        return True

    def param_fields(self, capability: Capability) -> tuple[ParamField, ...]:
        resolutions = tuple(YUAN_PER_SECOND)
        fields = (
            ParamField("resolution", "清晰度", resolutions, resolutions[0]),
            ParamField("duration", "时长（秒）", DURATIONS_SECONDS, DURATIONS_SECONDS[0]),
        )
        if capability is Capability.IMAGE_TO_VIDEO:
            return fields  # 图生视频的画面比例跟着上传的图走，不用选
        return fields + (
            ParamField("ratio", "画面比例", TEXT_TO_VIDEO_RATIOS, TEXT_TO_VIDEO_RATIOS[0]),
        )

    def _own_parameters(self, request: GenerationRequest) -> dict:
        """两个型号不一样的那几个参数。"""
        return {"seed": request.seed, "prompt_extend": False}

    async def submit(self, request: GenerationRequest) -> SubmitOutcome:
        refuse_long_prompt(request.prompt, self.prompt_limit)
        parameters = {
            "resolution": request.params["resolution"],
            "duration": request.params["duration"],
            "ratio": request.params.get("ratio", RATIO_FOLLOW_INPUT_IMAGE),
            "audio": False,
            "watermark": False,
            **self._own_parameters(request),
        }
        body = {"model": self.model, "input": {"prompt": request.prompt}, "parameters": parameters}
        # 存进记录的那一份单独建：下面往 body 里塞整段 base64 图片时，不会跟着进记录
        logged_request = {
            "model": self.model,
            "input": {"prompt": request.prompt},
            "parameters": parameters,
        }
        if request.input_image_path:
            body["input"]["media"] = [
                {"type": FIRST_FRAME_TYPE, "url": image_data_uri(request.input_image_path)}
            ]
            logged_request["input"]["media"] = [
                {"type": FIRST_FRAME_TYPE, "url": image_placeholder(request.input_image_path)}
            ]

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",  # 不带这个请求头，对方直接报错：这个型号只能异步调
        }
        async with new_client(self._transport, ASYNC_CALL_TIMEOUT_SECONDS) as client:
            response = await send_submit(
                client,
                f"{self._base_url}/services/aigc/video-generation/video-synthesis",
                headers,
                body,
            )
        payload = response_json(response)
        if response.status_code != 200:
            raise submit_error(payload, response.status_code)

        output = payload.get("output")
        task_id = output.get("task_id") if isinstance(output, dict) else None
        if not isinstance(task_id, str) or not task_id:
            raise ProviderError(
                ErrorKind.PROVIDER, "对方说提交成功，但返回里没有任务号 task_id", retryable=False
            )
        return SubmitOutcome(
            raw_request=logged_request, raw_response=payload, provider_task_id=task_id
        )

    async def query(self, provider_task_id: str) -> QueryOutcome:
        async with new_client(self._transport, ASYNC_CALL_TIMEOUT_SECONDS) as client:
            response = await client.get(
                f"{self._base_url}/tasks/{provider_task_id}",
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            payload = response_json(response)
            output = payload.get("output")
            if response.status_code != 200 or not isinstance(output, dict):
                # 查询出错不代表生成失败。抛出去，任务系统会记一笔，下一轮再问
                raise ProviderError(
                    ErrorKind.PROVIDER,
                    f"查询任务出错（HTTP {response.status_code}）：{payload.get('message', '')}",
                    retryable=True,
                )

            task_status = output.get("task_status")
            if task_status in GONE_TASK_MESSAGES:
                return QueryOutcome(
                    RemoteState.FAILED,
                    payload,
                    error_kind=ErrorKind.PROVIDER,
                    error_message=GONE_TASK_MESSAGES[task_status],
                )
            state = TASK_STATES.get(task_status)
            if state is None:
                raise ProviderError(
                    ErrorKind.PROVIDER, f"看不懂对方返回的状态：{task_status!r}", retryable=True
                )
            if state is RemoteState.FAILED:
                return _failed_outcome(payload, output)
            if state is not RemoteState.SUCCEEDED:
                return QueryOutcome(state, payload)

            video_url = output.get("video_url")
            if not isinstance(video_url, str) or not video_url.startswith("http"):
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


class HappyWanVideoProvider(Wan3VideoProvider):
    name = "bailian-happywan"
    label = "HappyWan（阿里百炼，480P 每秒 0.3 元）"
    model = "happywan"
    prompt_limit = 25_000

    def supports_seed(self, capability: Capability) -> bool:
        return False  # 接口文档里没有 seed

    def _own_parameters(self, request: GenerationRequest) -> dict:
        return {"reference_task_type": "auto"}  # 文生视频、图生视频都只能填 auto


def _failed_outcome(payload: dict, output: dict) -> QueryOutcome:
    """任务生成失败时，按对方给的错误码分到「提示词问题」「程序错误」等大类。

    配不上任何已知错误码的，算模型自己没生成出来（模型能力边界）。
    """
    code = str(output.get("code", ""))
    known = next(
        (rule for rule in ERROR_CODE_RULES if code.startswith(rule[0])), None
    )
    if known is not None:
        kind, meaning = known[1], known[3]
    elif code.startswith(("InternalError", "internal_error", "ServiceUnavailable")):
        kind, meaning = ErrorKind.PROVIDER, "对方服务器出错"
    else:
        kind, meaning = ErrorKind.MODEL_LIMIT, "模型生成失败"
    return QueryOutcome(
        RemoteState.FAILED,
        payload,
        error_kind=kind,
        error_message=f"{meaning}（{code or '没给错误码'}）：{output.get('message', '')}",
    )
