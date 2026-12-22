"""Qdrant 向量索引封装（本地模式）。

- 集合名固定 evosop_chunks；维度由 Embedding provider 决定（bge-m3=1024 / hash=256）；
- Point id 由 chunk_id 确定性生成，重复摄入幂等覆盖；
- 维度不一致（如从 hash 切换到 api）时自动重建集合；
- ``set_payload`` / ``fetch_points``：只读写 payload、不碰向量，供 v1.1 的 ``tenant_id`` 背填与核对。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from app.retrieval.chunk_store import ChunkRecord

COLLECTION = "evosop_chunks"


def _point_id(chunk_id: str) -> int:
    return int.from_bytes(hashlib.md5(chunk_id.encode("utf-8")).digest()[:8], "big")


class QdrantIndex:
    def __init__(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self._client = QdrantClient(path=str(path))

    def ensure_collection(self, dim: int) -> None:
        """确保集合存在且维度匹配；不匹配时删除重建。"""
        need_recreate = True
        try:
            info = self._client.get_collection(COLLECTION)
            size = info.config.params.vectors.size
            need_recreate = size != dim
        except Exception:  # noqa: BLE001 —— 集合不存在
            need_recreate = True
        if need_recreate:
            self._client.delete_collection(COLLECTION)
            self._client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def upsert(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> int:
        points = [
            models.PointStruct(id=_point_id(c.chunk_id), vector=vec, payload=c.model_dump())
            for c, vec in zip(chunks, vectors)
        ]
        self._client.upsert(COLLECTION, points=points, wait=True)
        return len(points)

    def search(self, vector: list[float], top_n: int) -> list[tuple[str, float]]:
        """返回 [(chunk_id, cosine_score)]，按相似度降序。"""
        result = self._client.query_points(COLLECTION, query=vector, limit=top_n)
        return [(p.payload["chunk_id"], float(p.score)) for p in result.points]

    def count(self) -> int:
        try:
            return self._client.count(COLLECTION).count
        except Exception:  # noqa: BLE001
            return 0

    def dim(self) -> int | None:
        """向量维度；集合不存在时为 None。"""
        try:
            return self._client.get_collection(COLLECTION).config.params.vectors.size
        except Exception:  # noqa: BLE001
            return None

    def set_payload(self, payload: dict, *, chunk_ids: list[str] | None = None) -> int:
        """只改 payload、不动向量（v1.1 背填用）：``chunk_ids`` 为 None 时作用于全部 point。

        与 Qdrant 的 set_payload 语义一致：按键合并，不覆盖 payload 里的其他字段。
        返回受影响的 point 数。
        """
        if chunk_ids is not None and not chunk_ids:
            return 0
        if chunk_ids is None:
            # 本地模式不接受 points=None；空条件的 FilterSelector 匹配全部 point
            selector: Any = models.FilterSelector(filter=models.Filter(must=[]))
        else:
            selector = [_point_id(c) for c in chunk_ids]
        self._client.set_payload(COLLECTION, payload=payload, points=selector, wait=True)
        return self.count() if chunk_ids is None else len(chunk_ids)

    def fetch_points(self, *, with_vectors: bool = False) -> list[models.Record]:
        """全量 scroll 返回所有 point（含 payload，可选含向量），供背填前后逐点核对。"""
        records: list[models.Record] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                COLLECTION, limit=256, offset=offset, with_payload=True, with_vectors=with_vectors
            )
            records.extend(points)
            if offset is None:
                return records

    def close(self) -> None:
        """释放本地存储句柄（qdrant 本地模式按路径加锁）。"""
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass
