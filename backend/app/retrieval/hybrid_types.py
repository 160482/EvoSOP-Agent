"""检索结果类型（独立小模块，避免 reranker/hybrid 循环依赖）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.retrieval.chunk_store import ChunkRecord


class RetrievalHit(BaseModel):
    """一次混合检索的命中项（chunk_id 与引用角标契约 [Doc:doc_id#chunk_id] 对齐）。"""

    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    category: str
    effective_date: str
    clause_no: str | None = None
    text: str
    token_count: int
    score: float  # 最终排序分：有 rerank 时为 rerank_score，否则为 rrf_score
    rrf_score: float
    rerank_score: float | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_record(cls, record: ChunkRecord, rrf_score: float) -> "RetrievalHit":
        return cls(
            chunk_id=record.chunk_id, doc_id=record.doc_id, doc_type=record.doc_type,
            title=record.title, category=record.category,
            effective_date=record.effective_date, clause_no=record.clause_no,
            text=record.text, token_count=record.token_count,
            score=rrf_score, rrf_score=rrf_score, meta=record.meta,
        )
