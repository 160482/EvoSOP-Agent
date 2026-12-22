"""检索层：Qdrant 向量检索 + BM25 稀疏检索 + Rerank 融合。

对外契约：`search_rag(query, top_k) -> list[RetrievalHit]`。
"""

from app.retrieval.chunk_store import ChunkRecord, load_chunks, save_chunks
from app.retrieval.chunker import chunk_dataset
from app.retrieval.hybrid import HybridRetriever, get_retriever, search_rag
from app.retrieval.hybrid_types import RetrievalHit
from app.retrieval.ingest import build_index

__all__ = [
    "ChunkRecord",
    "RetrievalHit",
    "HybridRetriever",
    "search_rag",
    "get_retriever",
    "build_index",
    "chunk_dataset",
    "load_chunks",
    "save_chunks",
]
