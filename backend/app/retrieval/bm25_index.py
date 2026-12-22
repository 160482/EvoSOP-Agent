"""BM25 稀疏检索索引：基于 rank_bm25 + jieba 中文分词。

索引在进程内按 ChunkRecord 重建（几百个切片毫秒级），无需额外持久化；
词料与切片 JSONL 一一对应，保证 chunk_id 对齐。
"""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from app.retrieval.chunk_store import ChunkRecord
from app.retrieval.embeddings import tokenize_for_bm25


class BM25Index:
    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._ids: list[str] = []

    def build(self, chunks: list[ChunkRecord]) -> None:
        corpus = [tokenize_for_bm25(c.text) for c in chunks]
        self._ids = [c.chunk_id for c in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus and any(corpus) else None

    def search(self, query: str, top_n: int) -> list[tuple[str, float]]:
        """返回 [(chunk_id, bm25_score)]，按得分降序。"""
        if self._bm25 is None:
            return []
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(self._ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(score)) for cid, score in ranked[:top_n] if score > 0]
