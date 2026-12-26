"""型号清单：平台认识哪些型号，哪些现在能用。

一个型号能不能用，看它需要的密钥有没有填在 .env 里；LibTV 的型号没有密钥，看页面上连好账号没有。
用不了的型号照样列出来，页面上显示成灰色并说明缺什么，这样一眼能看出还差哪一步。

假接口排在最前面：页面默认选第一个能用的型号，所以默认永远不会调到收费接口。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.connect.libtv import LibTV
from app.providers.bailian import HappyWanVideoProvider, Wan3VideoProvider
from app.providers.bailian_images import BAILIAN_IMAGE_SPECS, QWEN_IMAGE_2, WAN27_IMAGE, BailianImageProvider
from app.providers.base import Provider
from app.providers.fake import FakeProvider
from app.providers.libtv import HAPPY_WAN, KLING_4_5, LIBTV_MODELS, MINIMAX_H3, WAN_3, LibTVVideoProvider, Studio
from app.providers.openai_images import GPT_IMAGE_2_LOW, GPT_IMAGE_2_MEDIUM, OPENAI_IMAGE_SPECS, OpenAIImageProvider
from app.providers.siliconflow import MiniMaxH3VideoProvider
from app.providers.siliconflow_images import (
    KOLORS,
    QWEN_IMAGE,
    QWEN_IMAGE_EDIT,
    SILICONFLOW_IMAGE_SPECS,
    Z_IMAGE_TURBO,
    SiliconFlowImageProvider,
)

SILICONFLOW_KEY_SETTING = "SILICONFLOW_API_KEY"
BAILIAN_KEY_SETTING = "BAILIAN_API_KEY"
BAILIAN_WORKSPACE_SETTING = "BAILIAN_WORKSPACE_ID"
OPENAI_KEY_SETTING = "OPENAI_API_KEY"

# 替用户选型号时，几层依据都分不出先后，就照这里的先后来（intent/choose.py 读它）。
# 新接一个型号，在它能做的那几行里给它排个位置就行，选型号的代码不用动；没排进来的，排在最后。
# 这是暂定的：等「同一句提示词、不同型号」的对比表做出来，要按结果重排。
DEFAULT_ORDER: dict[str, tuple[str, ...]] = {
    "t2i": (KOLORS.name, Z_IMAGE_TURBO.name, WAN27_IMAGE.name, GPT_IMAGE_2_LOW.name),
    "i2i": (KOLORS.name, QWEN_IMAGE_EDIT.name, WAN27_IMAGE.name, GPT_IMAGE_2_LOW.name),
    # H3 在前：按元收的几家里，只有它照广告视频考过一整套题（docs/benchmark）。LibTV 的排在后面：同一个型号两边都能用时，先用按元标价的那边
    "t2v": (MiniMaxH3VideoProvider.name, Wan3VideoProvider.name, HappyWanVideoProvider.name, KLING_4_5.name, WAN_3.name, HAPPY_WAN.name, MINIMAX_H3.name),
    "i2v": (MiniMaxH3VideoProvider.name, Wan3VideoProvider.name, HappyWanVideoProvider.name, KLING_4_5.name, WAN_3.name, HAPPY_WAN.name, MINIMAX_H3.name),
}
# 图上要写字的（海报）换成这一份。GPT Image 2 的三档画质在优缺点表里是同一条、分数一样，这个场景又没测过时，
# 靠这里定用哪一档：要写字用中档，上面那种普通图片用最便宜的低档
DEFAULT_ORDER_FOR_TEXT: dict[str, tuple[str, ...]] = {
    "t2i": (QWEN_IMAGE_2.name, QWEN_IMAGE.name, WAN27_IMAGE.name, KOLORS.name, GPT_IMAGE_2_MEDIUM.name),
    "i2i": (WAN27_IMAGE.name, QWEN_IMAGE_EDIT.name, KOLORS.name, GPT_IMAGE_2_MEDIUM.name),
}


@dataclass(frozen=True)
class ModelListing:
    provider: Provider
    missing_settings: tuple[str, ...] = ()  # .env 里还没填的配置项名字

    @property
    def not_ready(self) -> str:
        """密钥以外还差哪一步。LibTV 的型号要先在页面上连好账号，连上那一刻就能用，所以每次现问。"""
        return getattr(self.provider, "not_ready", "")

    @property
    def available(self) -> bool:
        return not self.missing_settings and not self.not_ready


def _missing(**settings_by_name: str) -> tuple[str, ...]:
    return tuple(name for name, value in settings_by_name.items() if not value)


def build_model_listings(settings: Settings, libtv: LibTV | None = None) -> list[ModelListing]:
    """libtv 是和 LibTV 的连接。只要型号名字、不管能不能用的脚本可以不给，LibTV 的几个型号就一直是「先连接 LibTV」。"""
    siliconflow_missing = _missing(**{SILICONFLOW_KEY_SETTING: settings.siliconflow_api_key})
    bailian_missing = _missing(
        **{
            BAILIAN_KEY_SETTING: settings.bailian_api_key,
            BAILIAN_WORKSPACE_SETTING: settings.bailian_workspace_id,
        }
    )
    openai_missing = _missing(**{OPENAI_KEY_SETTING: settings.openai_api_key})
    siliconflow_key = settings.siliconflow_api_key
    bailian_key, workspace_id = settings.bailian_api_key, settings.bailian_workspace_id
    siliconflow_images = [
        SiliconFlowImageProvider(spec, siliconflow_key) for spec in SILICONFLOW_IMAGE_SPECS
    ]
    bailian_images = [
        BailianImageProvider(spec, bailian_key, workspace_id) for spec in BAILIAN_IMAGE_SPECS
    ]
    openai_images = [OpenAIImageProvider(spec, settings.openai_api_key) for spec in OPENAI_IMAGE_SPECS]
    studio = Studio(libtv, settings.data_dir / "libtv_project.json")
    return [
        *([ModelListing(FakeProvider())] if settings.practice_model else []),
        *(ModelListing(provider, siliconflow_missing) for provider in siliconflow_images),
        *(ModelListing(provider, bailian_missing) for provider in bailian_images),
        *(ModelListing(provider, openai_missing) for provider in openai_images),
        ModelListing(MiniMaxH3VideoProvider(siliconflow_key), siliconflow_missing),
        ModelListing(Wan3VideoProvider(bailian_key, workspace_id), bailian_missing),
        ModelListing(HappyWanVideoProvider(bailian_key, workspace_id), bailian_missing),
        *(ModelListing(LibTVVideoProvider(model, studio)) for model in LIBTV_MODELS),
    ]
