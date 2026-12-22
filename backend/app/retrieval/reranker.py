"""Rerank 层抽象。

- SiliconFlowReranker：真实 API（OpenAI 兼容 rerank 协议，默认 BAAI/bge-reranker-v2-m3）；
- NoopReranker：无 API/失败时的降级路径（保持 RRF 融合顺序）。
遵循架构风险预案：Rerank 层抽象 BaseReranker 接口，API 不可用时平滑降级，不阻塞检索。
"""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from app.core.config import Settings
from app.core.http_safe import LoopSafeHttp
from app.retrieval.hybrid_types import RetrievalHit

logger = logging.getLogger(__name__)


class BaseReranker(Protocol):
    name: str

    async def rerank(self, query: str, hits: list[RetrievalHit]) -> list[RetrievalHit]: ...


class NoopReranker:
    """降级用：保持输入顺序（RRF 融合序），不做二次打分。"""

    name = "noop"

    async def rerank(self, query: str, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        return hits


class SiliconFlowReranker:
    """调用 rerank API 对融合候选做 Cross-Encoder 重排。"""

    name = "api"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.api_key = settings.rerank_api_key
        self.base_url = settings.rerank_base_url.rstrip("/")
        self.model = settings.rerank_model
        self._http = LoopSafeHttp(
            lambda: httpx.AsyncClient(
                headers={"Authorization": f"Bearer {self.api_key}"}, timeout=20.0,
            ),
            injected=client,
        )

    async def rerank(self, query: str, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        if not hits:
            return hits
        try:
            resp = await self._http.get().post(
                f"{self.base_url}/rerank",
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [h.text for h in hits],
                    "top_n": len(hits),
                },
            )
            resp.raise_for_status()
            results = resp.json()["results"]
        except Exception as exc:  # noqa: BLE001 —— Rerank 故障降级为 RRF 序
            logger.warning("Rerank API 失败，降级为 RRF 融合序：%s", exc)
            return hits
        for item in results:
            hits[item["index"]].rerank_score = float(item["relevance_score"])
            hits[item["index"]].score = float(item["relevance_score"])
        return sorted(hits, key=lambda h: h.rerank_score or 0.0, reverse=True)


def build_reranker(settings: Settings, client: httpx.AsyncClient | None = None) -> BaseReranker:
    try:
        return SiliconFlowReranker(settings, client=client)
    except Exception:  # noqa: BLE001
        return NoopReranker()
