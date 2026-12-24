"""到 LibTV 的线路：一个 httpx 客户端，授权和调工具共用，用完不挂断。

连过去要经过代理，再加密握手。2026-12-25 量过：新开一条连接 2.6 秒，接着用只要 0.6 秒；
光造一个客户端也要 0.5 秒，这半秒里整个后端都动不了。点一次生成要调五六个工具，次次新开就白等十几秒。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx

from app.providers.http_support import CONNECT_TIMEOUT_SECONDS

# 闲过这么久的连接就不用了。见过的大多能撑一刻钟以上，怕的是闲久了被代理悄悄掐断，发出去才发现
KEEP_SECONDS = 30.0
# 这几种错都是连接没建起来，请求肯定没发出去
NEVER_LEFT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError)


class Line:
    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @asynccontextmanager
    async def use(self) -> AsyncIterator[httpx.AsyncClient]:
        """借用这个客户端发请求。总共等多久由借的人定（asyncio.timeout），这里只管多久算连不上。"""
        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:  # 连接只能在建它的那个事件循环里用
            self._client = httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(None, connect=CONNECT_TIMEOUT_SECONDS),
                limits=httpx.Limits(keepalive_expiry=KEEP_SECONDS),
            )
            self._loop = loop
        try:
            yield self._client
        except NEVER_LEFT:
            # 代理设置是造客户端时读的。用户可能刚开关过代理，下次重新造一个。
            # 只是不再用它，不去关它：别的调用可能还在它上面等结果
            self._client = None
            raise

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
