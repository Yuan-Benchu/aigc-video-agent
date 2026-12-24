"""阿里百炼的生图型号：万相 wan2.7-image 和通义千问 qwen-image-2.0，各有普通版和 pro 版，按张收费。

四个型号走同一个同步接口：发一次请求，等十几秒到一两分钟，直接拿到图片链接。
文生图和图生图（改图）也是同一个接口，差别只在消息里带不带输入图。
图片链接留 24 小时，拿到马上下载到本机。生成失败不收费。

有几个默认值会让结果对不上或者多花钱，所以每次都明确写出来：
- n 不写的话，有的型号一次出好几张，按张收费。这里固定出 1 张。
- prompt_extend（千问）不写就会自动改写提示词，生成的东西和写的提示词就对不上了。
- watermark 明确关掉。

接口文档：
  https://help.aliyun.com/zh/model-studio/wan-image-generation-and-editing-api-reference
  https://help.aliyun.com/zh/model-studio/qwen-image-api
  https://help.aliyun.com/zh/model-studio/qwen-image-edit-api
"""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from app.providers.bailian import base_url_for, submit_error
from app.providers.base import (
    GenerationRequest,
    ParamField,
    ProviderError,
    QueryOutcome,
    SubmitOutcome,
    refuse_long_prompt,
)
from app.providers.http_support import (
    SYNC_IMAGE_TIMEOUT_SECONDS,
    download_generated_image,
    extension_from_url,
    image_data_uri,
    image_placeholder,
    new_client,
    response_json,
    send_submit,
)
from app.tasks.models import Capability, ErrorKind

TEXT_AND_EDIT = frozenset({Capability.TEXT_TO_IMAGE, Capability.IMAGE_TO_IMAGE})
GENERATION_PATH = "/services/aigc/multimodal-generation/generation"
# 万相两种写法都收：写档位（1K、2K），没有输入图时出的是方图；写「宽*高」，横竖比例自己定。
# 宽高的总像素要在 768*768 到 2048*2048 之间。4K 只有 pro 版的文生图能用，这里不放
WAN_SIZES = ("1K", "2K", "1280*720", "720*1280", "1280*960", "960*1280")
# 千问用「宽*高」写大小（中间是星号）。后四个是文档推荐的横竖比例
QWEN_SIZES = ("1024*1024", "2048*2048", "2688*1536", "1536*2688", "2368*1728", "1728*2368")
WAN_PROMPT_LIMIT = 5_000
QWEN_PROMPT_LIMIT = 1_300  # 文档按 token 算，上限 1300。一个汉字最多算一个 token，按字数拦不会漏
WAN_FIXED_PARAMETERS = {"n": 1, "watermark": False}
QWEN_FIXED_PARAMETERS = {"n": 1, "prompt_extend": False, "watermark": False}


@dataclass(frozen=True)
class BailianImageSpec:
    name: str  # 平台里的型号编号，存进数据库
    model: str  # 发给百炼的型号名
    label: str
    yuan_per_image: float
    sizes: tuple[str, ...]
    size_when_editing: bool  # 改图时还发不发 size；不发的话出图大小跟着输入图走
    prompt_limit: int  # 提示词最多多少字。文档写明超了「自动截断」，所以在这里先拦下
    fixed_parameters: dict = field(default_factory=dict)


WAN27_IMAGE = BailianImageSpec(
    name="bailian-wan27-image",
    model="wan2.7-image",
    label="万相 wan2.7-image（阿里百炼，每张 0.20 元）",
    yuan_per_image=0.20,
    sizes=WAN_SIZES,
    size_when_editing=True,
    prompt_limit=WAN_PROMPT_LIMIT,
    fixed_parameters=WAN_FIXED_PARAMETERS,
)
WAN27_IMAGE_PRO = BailianImageSpec(
    name="bailian-wan27-image-pro",
    model="wan2.7-image-pro",
    label="万相 wan2.7-image-pro（阿里百炼，每张 0.50 元）",
    yuan_per_image=0.50,
    sizes=WAN_SIZES,
    size_when_editing=True,
    prompt_limit=WAN_PROMPT_LIMIT,
    fixed_parameters=WAN_FIXED_PARAMETERS,
)
QWEN_IMAGE_2 = BailianImageSpec(
    name="bailian-qwen-image-2",
    model="qwen-image-2.0",
    label="千问 qwen-image-2.0（阿里百炼，每张 0.20 元）",
    yuan_per_image=0.20,
    sizes=QWEN_SIZES,
    size_when_editing=False,
    prompt_limit=QWEN_PROMPT_LIMIT,
    fixed_parameters=QWEN_FIXED_PARAMETERS,
)
QWEN_IMAGE_2_PRO = BailianImageSpec(
    name="bailian-qwen-image-2-pro",
    model="qwen-image-2.0-pro",
    label="千问 qwen-image-2.0-pro（阿里百炼，每张 0.50 元）",
    yuan_per_image=0.50,
    sizes=QWEN_SIZES,
    size_when_editing=False,
    prompt_limit=QWEN_PROMPT_LIMIT,
    fixed_parameters=QWEN_FIXED_PARAMETERS,
)
BAILIAN_IMAGE_SPECS = (WAN27_IMAGE, QWEN_IMAGE_2, WAN27_IMAGE_PRO, QWEN_IMAGE_2_PRO)


class BailianImageProvider:
    capabilities = TEXT_AND_EDIT
    yuan_per_second: dict[str, float] = {}

    def __init__(
        self,
        spec: BailianImageSpec,
        api_key: str,
        workspace_id: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._spec = spec
        self._api_key = api_key
        self._url = base_url_for(workspace_id) + GENERATION_PATH
        self._transport = transport
        self.name = spec.name
        self.label = spec.label
        self.cost_note = f"每张 {spec.yuan_per_image:.2f} 元。生成失败不收费"
        self.yuan_per_image = spec.yuan_per_image
        self.prompt_limit = spec.prompt_limit

    def supports_seed(self, capability: Capability) -> bool:
        return True  # 文档写明：同一个 seed 结果会接近，但不保证一模一样

    def param_fields(self, capability: Capability) -> tuple[ParamField, ...]:
        if capability is Capability.IMAGE_TO_IMAGE and not self._spec.size_when_editing:
            return ()
        sizes = self._spec.sizes
        return (ParamField("size", "图片大小", sizes, sizes[0]),)

    async def submit(self, request: GenerationRequest) -> SubmitOutcome:
        refuse_long_prompt(request.prompt, self.prompt_limit)
        parameters = {"seed": request.seed, **self._spec.fixed_parameters}
        if "size" in request.params:
            parameters["size"] = request.params["size"]
        body = self._body(request.prompt, parameters, request.input_image_path, image_data_uri)
        # 存进记录的那一份单独建：整段 base64 图片不进记录，只记一句话
        logged_request = self._body(
            request.prompt, parameters, request.input_image_path, image_placeholder
        )

        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        async with new_client(self._transport, SYNC_IMAGE_TIMEOUT_SECONDS) as client:
            response = await send_submit(client, self._url, headers, body)
            payload = response_json(response)
            if response.status_code != 200:
                raise submit_error(payload, response.status_code)
            image_url = _image_url(payload)
            if image_url is None:
                raise ProviderError(
                    ErrorKind.PROVIDER, "对方说成功了，但返回里没有图片地址", retryable=False
                )
            image_bytes = await download_generated_image(client, image_url)

        return SubmitOutcome(
            raw_request=logged_request,
            raw_response=payload,
            result_bytes=image_bytes,
            result_extension=extension_from_url(image_url, default="png"),
        )

    def _body(self, prompt: str, parameters: dict, image_path: str | None, show_image) -> dict:
        # 消息里先放输入图、再放提示词，这是文档要求的顺序
        content = [{"image": show_image(image_path)}] if image_path else []
        content.append({"text": prompt})
        return {
            "model": self._spec.model,
            "input": {"messages": [{"role": "user", "content": content}]},
            "parameters": parameters,
        }

    async def query(self, provider_task_id: str) -> QueryOutcome:
        raise ProviderError(
            ErrorKind.PROGRAM, f"{self._spec.model} 是同步接口，没有任务号可查", retryable=False
        )


def _image_url(payload: dict) -> str | None:
    """图片地址在 output.choices[0].message.content 这个列表里，是带 image 的那一项。"""
    try:
        content = payload["output"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if not isinstance(content, list):
        return None
    for item in content:
        url = item.get("image") if isinstance(item, dict) else None
        if isinstance(url, str) and url.startswith("http"):
            return url
    return None
