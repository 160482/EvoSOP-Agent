"""混合检索引擎：Qdrant Dense + BM25 Sparse → RRF 融合 → Rerank。

联合查询入口 `search_rag(query, top_k)`：
1. Dense：查询向量在 Qdrant 本地集合做余量余弦近邻；
2. Sparse：BM25Okapi 对 jieba 分词语料打分；
3. RRF：倒数排序融合（score += 1/(k + rank)，k=retrieval_rrf_k）；
4. Rerank：融合 Top-N 交 Cross-Encoder 重排（API 失败自动降级 RRF 序）。

任一引擎故障（如 Embedding API 不可用）自动退化为单引擎，保证可用性。
"""

from __future__ import annotations

import atexit
import logging
from functools import lru_cache
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.observability import observe
from app.retrieval.bm25_index import BM25Index
from app.retrieval.chunk_store import ChunkRecord, load_chunks
from app.retrieval.embeddings import BaseEmbedder, build_embedder
from app.retrieval.hybrid_types import RetrievalHit
from app.retrieval.reranker import BaseReranker, NoopReranker, build_reranker
from app.retrieval.vector_index import QdrantIndex

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(
        self,
        *,
        settings: Settings,
        embedder: BaseEmbedder,
        reranker: BaseReranker | None = None,
        qdrant_path: Path | None = None,
        chunks_path: Path | None = None,
    ):
        self.settings = settings
        self.embedder = embedder
        self.reranker = reranker or NoopReranker()
        self.chunks_path = chunks_path or (settings.data_dir / "derived" / "chunks.jsonl")
        self.qdrant = QdrantIndex(qdrant_path or settings.qdrant_db_dir)
        self._records: dict[str, ChunkRecord] = {}
        self._bm25 = BM25Index()

    def load(self) -> "HybridRetriever":
        """加载切片语料并构建 BM25 倒排；要求 Qdrant 索引已存在（先运行 ingest）。"""
        if not self.chunks_path.exists():
            raise RuntimeError(
                f"检索索引未构建：未找到切片文件 {self.chunks_path}，"
                f"请先运行 python -m app.retrieval.ingest"
            )
        chunks = load_chunks(self.chunks_path)
        self._records = {c.chunk_id: c for c in chunks}
        self._bm25.build(chunks)
        if self.qdrant.count() == 0:
            raise RuntimeError(
                "检索索引未构建：Qdrant 集合为空，请先运行 python -m app.retrieval.ingest"
            )
        return self

    def close(self) -> None:
        """释放本地 Qdrant 句柄（本地模式按路径加锁）。可重复调用。

        进程级单例若留到解释器收尾时才回收，``QdrantClient.__del__`` 会在模块卸载途中执行并打印
        ``sys.meta_path is None`` 告警；由 ``_build_and_load`` 注册到 atexit 提前关闭即可避免。
        """
        self.qdrant.close()

    @observe(name="search_rag")
    async def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        # 1) Dense 召回（Embedding 故障时退化为纯 BM25）
        dense_hits: list[tuple[str, float]] = []
        try:
            vectors = await self.embedder.embed([query])
            dense_hits = self.qdrant.search(vectors[0], self.settings.retrieval_dense_topn)
        except Exception as exc:  # noqa: BLE001 —— 单引擎故障不阻塞检索
            logger.warning("Dense 检索失败，退化为纯 BM25：%s", exc)

        # 2) Sparse 召回
        bm25_hits = self._bm25.search(query, self.settings.retrieval_bm25_topn)

        # 3) RRF 融合
        k = self.settings.retrieval_rrf_k
        agg: dict[str, float] = {}
        for ranked in (dense_hits, bm25_hits):
            for rank, (chunk_id, _score) in enumerate(ranked, start=1):
                agg[chunk_id] = agg.get(chunk_id, 0.0) + 1.0 / (k + rank)
        if not agg:
            return []

        # 4) Rerank（候选 Top-N 取 RAG Top-K，随上下文档位；无 API 时保持 RRF 序）
        candidates = sorted(agg.items(), key=lambda x: x[1], reverse=True)
        hits = []
        for chunk_id, rrf_score in candidates[: self.settings.rag_top_k]:
            record = self._records[chunk_id]
            hits.append(RetrievalHit.from_record(record, rrf_score))
        hits = await self.reranker.rerank(query, hits)
        for hit in hits:
            if hit.rerank_score is not None:
                hit.score = hit.rerank_score
        return hits[:top_k]


def get_retriever() -> HybridRetriever:
    """按全局配置构建并加载检索器（进程内单例）。"""
    return _build_and_load()


@lru_cache
def _build_and_load() -> HybridRetriever:
    settings = get_settings()
    retriever = HybridRetriever(
        settings=settings,
        embedder=build_embedder(settings),
        reranker=build_reranker(settings),
    ).load()
    atexit.register(retriever.close)  # 进程退出前释放 Qdrant 路径锁，避免解释器收尾告警
    return retriever


async def search_rag(query: str, top_k: int = 5) -> list[RetrievalHit]:
    """混合检索联合查询入口（契约接口）。"""
    return await get_retriever().search(query, top_k=top_k)
