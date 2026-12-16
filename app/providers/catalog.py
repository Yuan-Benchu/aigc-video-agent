"""型号清单：平台认识哪些型号，哪些现在能用。

一个型号能不能用，只看它需要的密钥有没有填在 .env 里。
没填的型号照样列出来，页面上显示成灰色并说明缺什么，这样一眼能看出还差哪一步。

假接口排在最前面：页面默认选第一个能用的型号，所以默认永远不会调到收费接口。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.providers.bailian import Wan3VideoProvider
from app.providers.bailian_images import BAILIAN_IMAGE_SPECS, BailianImageProvider
from app.providers.base import Provider
from app.providers.fake import FakeProvider
from app.providers.openai_images import OPENAI_IMAGE_SPECS, OpenAIImageProvider
from app.providers.siliconflow import MiniMaxH3VideoProvider
from app.providers.siliconflow_images import SILICONFLOW_IMAGE_SPECS, SiliconFlowImageProvider

SILICONFLOW_KEY_SETTING = "SILICONFLOW_API_KEY"
BAILIAN_KEY_SETTING = "BAILIAN_API_KEY"
BAILIAN_WORKSPACE_SETTING = "BAILIAN_WORKSPACE_ID"
OPENAI_KEY_SETTING = "OPENAI_API_KEY"


@dataclass(frozen=True)
class ModelListing:
    provider: Provider
    missing_settings: tuple[str, ...] = ()  # .env 里还没填的配置项名字

    @property
    def available(self) -> bool:
        return not self.missing_settings


def _missing(**settings_by_name: str) -> tuple[str, ...]:
    return tuple(name for name, value in settings_by_name.items() if not value)


def build_model_listings(settings: Settings) -> list[ModelListing]:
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
    return [
        ModelListing(FakeProvider()),
        *(ModelListing(provider, siliconflow_missing) for provider in siliconflow_images),
        *(ModelListing(provider, bailian_missing) for provider in bailian_images),
        *(ModelListing(provider, openai_missing) for provider in openai_images),
        ModelListing(MiniMaxH3VideoProvider(siliconflow_key), siliconflow_missing),
        ModelListing(Wan3VideoProvider(bailian_key, workspace_id), bailian_missing),
    ]
