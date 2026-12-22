"""跨事件循环安全的 httpx.AsyncClient 持有器。

httpx.AsyncClient 的连接池与"创建时的 asyncio 循环"绑定：进程级单例客户端
（如 lru_cache 的 LLM / 检索器）跨 ``asyncio.run`` 复用时，复用死循环里的旧
连接会抛 ``Event loop is closed``。本持有器在检测到运行循环切换时惰性重建
客户端；注入的定制客户端（测试 Mock 用）原样透传，不受循环管理。
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import httpx


class LoopSafeHttp:
    """按运行事件循环惰性重建的 httpx.AsyncClient 持有器。"""

    def __init__(
        self,
        factory: Callable[[], httpx.AsyncClient],
        injected: httpx.AsyncClient | None = None,
    ):
        self._factory = factory
        self._injected = injected
        self._client: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def get(self) -> httpx.AsyncClient:
        """返回当前循环可用的客户端（注入客户端优先且恒定）。"""
        if self._injected is not None:
            return self._injected
        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:
            # 旧循环已死：连接不可复用，直接换新（旧对象交由 GC 回收）
            self._client = self._factory()
            self._loop = loop
        return self._client
