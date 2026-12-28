"""OpenAI 的 GPT Image 2：文生图和改图，按张收费。

同步接口：发一次请求，等十几秒到两分钟，图直接在回话里（base64 文字），不用另外下载。
文生图发 JSON 到 /images/generations；改图要把原图当文件传到 /images/edits（表单上传）。

同一个型号分低、中、高三档画质，价钱差几十倍，所以每一档算平台里的一个「型号」，
点之前就知道这一张多少钱。这个接口不能指定 seed：同一句提示词每次出的图都不一样。

官方按美元收费，页面上的人民币是按 YUAN_PER_USD 折出来的大概数；按张价是方图的，
横图竖图略便宜，这里统一按贵的那个报。改图时传上去的原图要另外算钱（按 token），
低档时这笔比出图本身还贵，所以单独记成 yuan_per_input_image，页面上加在一起报。

2.5、2.6（Flare、Sunburst）没有接：官方给了它们每个 token 的价，但没说每档画质一张图用多少 token，
点之前算不出一张多少钱。要接，得先各真调一次量出来。

接口文档：https://developers.openai.com/api/docs/guides/image-generation
价格：https://developers.openai.com/api/docs/pricing （2026-12-09 抄的）
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.providers.base import (
    GenerationRequest,
    ParamField,
    ProviderError,
    QueryOutcome,
    SubmitOutcome,
)
from app.providers.http_support import (
    MIME_BY_EXTENSION,
    SYNC_IMAGE_TIMEOUT_SECONDS,
    error_preview,
    new_client,
    response_json,
    send_submit,
)
from app.tasks.models import Capability, ErrorKind

BASE_URL = "https://api.openai.com/v1"
MODEL = "gpt-image-2"
YUAN_PER_USD = 7.2  # 折算用的大概汇率。只影响页面上显示的人民币数，实际扣的是美元
SIZES = ("1024x1024", "1536x1024", "1024x1536")  # 方图、横图、竖图
OUTPUT_FORMAT = "png"
# 改图时传上去的那张原图的钱。真调过一次：1024x1536 的原图算 1536 个 token，
# 图片输入每 100 万 token 8 美元，合 0.012 美元一张。原图更大更小会有出入
USD_PER_INPUT_IMAGE = 0.012
# 对方说「这句话或这张图过不了内容审核」时用的错误代码
BLOCKED_CODES = frozenset({"moderation_blocked", "content_policy_violation"})
# 对方说「钱不够了」时用的错误代码。这种等一会儿再试也没用
OUT_OF_MONEY_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached", "credit_balance_exhausted"})


@dataclass(frozen=True)
class OpenAIImageSpec:
    name: str  # 平台里的型号编号，存进数据库
    quality: str  # 发给接口的画质档
    tier: str  # 给人看的档名
    usd_per_image: float  # 官方价目表里 1024x1024 一张的美元价

    @property
    def yuan_per_image(self) -> float:
        return round(self.usd_per_image * YUAN_PER_USD, 2)

    @property
    def label(self) -> str:
        return f"GPT Image 2 {self.tier}（OpenAI，每张约 {self.yuan_per_image:.2f} 元）"

    @property
    def yuan_per_input_image(self) -> float:
        return round(USD_PER_INPUT_IMAGE * YUAN_PER_USD, 2)

    @property
    def cost_note(self) -> str:
        return (
            f"每张约 {self.yuan_per_image:.2f} 元（官方价 {self.usd_per_image} 美元，"
            f"按 1 美元约 {YUAN_PER_USD} 元折算；横图竖图略便宜）。"
            f"改图时传上去的原图另算，一张约 {self.yuan_per_input_image:.2f} 元"
        )


GPT_IMAGE_2_LOW = OpenAIImageSpec("openai-gpt-image-2-low", "low", "低档", 0.006)
GPT_IMAGE_2_MEDIUM = OpenAIImageSpec("openai-gpt-image-2-medium", "medium", "中档", 0.053)
GPT_IMAGE_2_HIGH = OpenAIImageSpec("openai-gpt-image-2-high", "high", "高档", 0.211)
OPENAI_IMAGE_SPECS = (GPT_IMAGE_2_LOW, GPT_IMAGE_2_MEDIUM, GPT_IMAGE_2_HIGH)


def error_from_response(response: httpx.Response) -> ProviderError:
    """OpenAI 出错时回 {"error": {"message", "type", "code"}}。按代码和状态码分到平台的几类失败里。"""
    status = response.status_code
    error = response_json(response).get("error")
    error = error if isinstance(error, dict) else {}
    code = str(error.get("code") or error.get("type") or "")
    detail = str(error.get("message") or error_preview(response))
    if code in BLOCKED_CODES:
        kind, retryable, meaning = ErrorKind.PROMPT, False, "提示词或图片没过对方的内容审核"
    elif code in OUT_OF_MONEY_CODES:
        kind, retryable, meaning = ErrorKind.PROVIDER, False, "OpenAI 账户的额度用完了"
    elif status == 401:
        kind, retryable, meaning = ErrorKind.PROGRAM, False, "密钥不对"
    elif status == 403:
        kind, retryable, meaning = ErrorKind.PROVIDER, False, "没有权限用这个型号，可能要先在 OpenAI 后台做组织认证"
    elif status == 429:
        kind, retryable, meaning = ErrorKind.PROVIDER, True, "请求太频繁，被限流"
    elif status >= 500:
        kind, retryable, meaning = ErrorKind.PROVIDER, True, "对方服务器出错"
    else:
        kind, retryable, meaning = ErrorKind.PROGRAM, False, "请求参数不对"
    return ProviderError(kind, f"{meaning}（HTTP {status} {code}）：{detail}", retryable=retryable)


def _without_image(payload: dict, image_bytes: bytes) -> dict:
    """存进记录的回话：整段 base64 有几百万个字，换成一句话。"""
    note = f"<图片 {len(image_bytes)} 字节，base64 没存进记录>"
    items = [{**item, "b64_json": note} if "b64_json" in item else item for item in payload.get("data", [])]
    return {**payload, "data": items}


class OpenAIImageProvider:
    yuan_per_second: dict[str, float] = {}
    capabilities = frozenset({Capability.TEXT_TO_IMAGE, Capability.IMAGE_TO_IMAGE})

    def __init__(
        self,
        spec: OpenAIImageSpec,
        api_key: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._spec = spec
        self._api_key = api_key
        self._transport = transport
        self.name = spec.name
        self.label = spec.label
        self.cost_note = spec.cost_note
        self.yuan_per_image = spec.yuan_per_image
        self.yuan_per_input_image = spec.yuan_per_input_image

    def supports_seed(self, capability: Capability) -> bool:
        return False  # 接口没有 seed 这个参数

    def param_fields(self, capability: Capability) -> tuple[ParamField, ...]:
        return (ParamField("size", "图片尺寸", SIZES, SIZES[0]),)

    async def submit(self, request: GenerationRequest) -> SubmitOutcome:
        body = {
            "model": MODEL,
            "prompt": request.prompt,
            "size": request.params["size"],
            "quality": self._spec.quality,
            "n": 1,  # 明确只要一张：多一张就多收一张的钱
            "output_format": OUTPUT_FORMAT,
        }
        logged_request = dict(body)
        headers = {"Authorization": f"Bearer {self._api_key}"}

        async with new_client(self._transport, SYNC_IMAGE_TIMEOUT_SECONDS) as client:
            if request.input_image_path:
                path = Path(request.input_image_path)
                mime_type = MIME_BY_EXTENSION.get(path.suffix.lstrip(".").lower(), "image/png")
                logged_request["image"] = f"<本机图片 {path.name}，{path.stat().st_size} 字节，当文件传上去>"
                response = await send_submit(
                    client,
                    f"{BASE_URL}/images/edits",
                    headers,
                    {name: str(value) for name, value in body.items()},  # 表单里的值都是文字
                    files=[("image[]", (path.name, path.read_bytes(), mime_type))],
                )
            else:
                response = await send_submit(client, f"{BASE_URL}/images/generations", headers, body)

        if response.status_code != 200:
            raise error_from_response(response)
        payload = response_json(response)
        items = payload.get("data")
        encoded = items[0].get("b64_json") if isinstance(items, list) and items and isinstance(items[0], dict) else None
        try:
            image_bytes = base64.b64decode(encoded, validate=True) if encoded else b""
        except (binascii.Error, ValueError):
            image_bytes = b""
        if not image_bytes:
            # 图已经算了钱，再提交一次就是再收一次，所以不让任务系统重试
            raise ProviderError(ErrorKind.PROVIDER, "对方说成功了，但返回里没有图片", retryable=False)

        return SubmitOutcome(
            raw_request=logged_request,
            raw_response=_without_image(payload, image_bytes),
            result_bytes=image_bytes,
            result_extension=OUTPUT_FORMAT,
        )

    async def query(self, provider_task_id: str) -> QueryOutcome:
        raise ProviderError(ErrorKind.PROGRAM, f"{MODEL} 是同步接口，没有任务号可查", retryable=False)
