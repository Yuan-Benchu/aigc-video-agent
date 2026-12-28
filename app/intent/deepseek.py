"""DeepSeek：判断、改写、聊天写稿、拆镜头、看图都能做，填了密钥就排在第一。

它也有 Responses 接口（POST /responses），收的和回的都和 OpenAI 那边一个样子，所以发请求、读回话、报错全用 gpt.py 那一套，
这里只写它和 OpenAI 不一样的地方：地址、密钥填在哪、给它留多少字，还有一样：约好的回话格式它不是次次都守，
内容一长偶尔少一格、写坏一处，所以收到以后要查一遍，没守就再要。

为什么排第一：一百万字进、一百万字出加起来约十元，同样的活比 Claude 便宜十几倍，在国内也连得上。

接口文档：https://api-docs.deepseek.com/guides/responses_api/
"""

from __future__ import annotations

import httpx

from app.intent.gpt import RETRY_WAITS_SECONDS, GPTClient, House

DEFAULT_MODEL = "deepseek-flash"  # 看得了图、用得了工具。deepseek-v4-pro 看不了图，价钱是它的三四倍
# 它回话前想的字比 GPT 多，也算在上限里，所以留宽一点
DEEPSEEK = House(
    name="DeepSeek", company="DeepSeek", base_url="https://api.deepseek.com",
    key_setting="DEEPSEEK_API_KEY", model_setting="DEEPSEEK_MODEL", max_output_tokens=8192, keeps_format=False,
)


def deepseek_client(api_key: str, transport: httpx.BaseTransport | None = None, retries: int = len(RETRY_WAITS_SECONDS)) -> GPTClient:
    return GPTClient(api_key, transport=transport, retries=retries, house=DEEPSEEK)
