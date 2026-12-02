"""硅基流动的生图型号：免费的 Kolors，和按张收费的通义 Z-Image、Qwen-Image 系列。

这些型号走同一个接口（POST /images/generations），都是同步的：发一次请求，
等几秒到几十秒，直接拿到图片链接。差别只在型号名、能选的尺寸、要带的固定参数和价格，
所以每个型号写成一条「规格」（ImageModelSpec），调用的代码只有一份。

图片链接只留一小时，拿到马上下载到本机。生成失败不收费，成功一张收一张的钱。

接口文档：https://api-docs.siliconflow.cn/docs/api/images-generations-post
价格：https://siliconflow.cn/pricing
"""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from app.providers.base import (
    GenerationRequest,
    ParamField,
    ProviderError,
    QueryOutcome,
    SubmitOutcome,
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
from app.providers.siliconflow import BASE_URL, auth_headers, error_from_response, first_url
from app.tasks.models import Capability, ErrorKind

TEXT_ONLY = frozenset({Capability.TEXT_TO_IMAGE})
EDIT_ONLY = frozenset({Capability.IMAGE_TO_IMAGE})
TEXT_AND_EDIT = frozenset({Capability.TEXT_TO_IMAGE, Capability.IMAGE_TO_IMAGE})


@dataclass(frozen=True)
class ImageModelSpec:
    name: str  # 平台里的型号编号，存进数据库
    model: str  # 发给硅基流动的型号名
    label: str
    capabilities: frozenset[Capability]
    yuan_per_image: float  # 0 表示免费
    sizes: tuple[str, ...]  # 留空表示这个型号不收尺寸参数，出图大小跟着输入图走
    fixed_body: dict = field(default_factory=dict)  # 每次都明确带上的参数

    @property
    def cost_note(self) -> str:
        if not self.yuan_per_image:
            return "免费"
        return f"每张 {self.yuan_per_image:.2f} 元。生成失败不收费"


KOLORS = ImageModelSpec(
    name="siliconflow-kolors",
    model="Kwai-Kolors/Kolors",
    label="Kolors（硅基流动，免费）",
    capabilities=TEXT_AND_EDIT,
    yuan_per_image=0.0,
    sizes=("1024x1024", "960x1280", "768x1024", "720x1440", "720x1280"),
    # 文档里的默认值，明确写出来，对方换了默认值也不受影响
    fixed_body={"num_inference_steps": 20, "guidance_scale": 7.5},
)
Z_IMAGE_TURBO = ImageModelSpec(
    name="siliconflow-z-image-turbo",
    model="Tongyi-MAI/Z-Image-Turbo",
    label="Z-Image-Turbo（硅基流动，每张 0.10 元）",
    capabilities=TEXT_ONLY,
    yuan_per_image=0.10,
    # 官方示例只出现过 1024x1024，后两个尺寸没核实，不行的话对方会报参数错
    sizes=("1024x1024", "1280x720", "720x1280"),
    # 接口文档没写这个型号的步数和引导强度，官方示例也没带，所以这里不带，用对方的设置
)
Z_IMAGE = ImageModelSpec(
    name="siliconflow-z-image",
    model="Tongyi-MAI/Z-Image",
    label="Z-Image（硅基流动，每张 0.30 元）",
    capabilities=TEXT_ONLY,
    yuan_per_image=0.30,
    sizes=("1024x1024", "1280x720", "720x1280"),
)
QWEN_IMAGE = ImageModelSpec(
    name="siliconflow-qwen-image",
    model="Qwen/Qwen-Image",
    label="Qwen-Image（硅基流动，每张 0.30 元）",
    capabilities=TEXT_ONLY,
    yuan_per_image=0.30,
    sizes=(
        "1328x1328",
        "1664x928",
        "928x1664",
        "1472x1140",
        "1140x1472",
        "1584x1056",
        "1056x1584",
    ),
    # cfg 只有这个型号认。要在图里写字，cfg 必须大于 1；50 步、cfg 4.0 是文档给的官方配置
    fixed_body={"num_inference_steps": 50, "cfg": 4.0},
)
QWEN_IMAGE_EDIT = ImageModelSpec(
    name="siliconflow-qwen-image-edit",
    model="Qwen/Qwen-Image-Edit-2509",
    label="Qwen-Image-Edit-2509（硅基流动，每张 0.30 元）",
    capabilities=EDIT_ONLY,
    yuan_per_image=0.30,
    sizes=(),  # 文档写明这个型号不收 image_size
    fixed_body={"num_inference_steps": 20},
)
SILICONFLOW_IMAGE_SPECS = (KOLORS, Z_IMAGE_TURBO, QWEN_IMAGE, QWEN_IMAGE_EDIT, Z_IMAGE)


class SiliconFlowImageProvider:
    yuan_per_second: dict[str, float] = {}

    def __init__(
        self,
        spec: ImageModelSpec,
        api_key: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._spec = spec
        self._api_key = api_key
        self._transport = transport
        self.name = spec.name
        self.label = spec.label
        self.capabilities = spec.capabilities
        self.cost_note = spec.cost_note
        self.yuan_per_image = spec.yuan_per_image

    def supports_seed(self, capability: Capability) -> bool:
        return True

    def param_fields(self, capability: Capability) -> tuple[ParamField, ...]:
        sizes = self._spec.sizes
        return (ParamField("image_size", "图片尺寸", sizes, sizes[0]),) if sizes else ()

    async def submit(self, request: GenerationRequest) -> SubmitOutcome:
        body = {"model": self._spec.model, "prompt": request.prompt, "seed": request.seed}
        if self._spec.sizes:
            body["image_size"] = request.params["image_size"]
        body.update(self._spec.fixed_body)
        # 存进记录的那一份单独建：下面往 body 里塞整段 base64 图片时，不会跟着进记录
        logged_request = dict(body)
        if request.input_image_path:
            body["image"] = image_data_uri(request.input_image_path)
            logged_request["image"] = image_placeholder(request.input_image_path)

        async with new_client(self._transport, SYNC_IMAGE_TIMEOUT_SECONDS) as client:
            response = await send_submit(
                client, f"{BASE_URL}/images/generations", auth_headers(self._api_key), body
            )
            if response.status_code != 200:
                raise error_from_response(response)
            payload = response_json(response)
            image_url = first_url(payload.get("images"))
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

    async def query(self, provider_task_id: str) -> QueryOutcome:
        raise ProviderError(
            ErrorKind.PROGRAM, f"{self._spec.model} 是同步接口，没有任务号可查", retryable=False
        )
