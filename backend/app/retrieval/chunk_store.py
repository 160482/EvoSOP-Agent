"""切片记录模型与持久化（JSONL）。

ChunkRecord 是双引擎（Qdrant 向量 + BM25 倒排）共用的最小检索单元，
chunk_id 采用 `{doc_id}#{sub_key}` 格式（SOP 为条款号、公告为 body、工单为 summary），
与引用角标契约 `[Doc:doc_id#chunk_id]`（AGENTS.md §3.3）保持一致。

v1.1：记录带 ``tenant_id``（切片时从文档 frontmatter 取值，缺省 ``default``）。v1.0 写出的
JSONL 行与 Qdrant payload 没有该字段，读取时按缺省值补齐；落盘数据由
``app/retrieval/backfill.py`` 背填（不重新嵌入）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field

DEFAULT_TENANT_ID = "default"


class ChunkRecord(BaseModel):
    """一个可检索的文档切片。"""

    chunk_id: str
    doc_id: str
    doc_type: str  # sop | notice | ticket
    tenant_id: str = DEFAULT_TENANT_ID  # v1.1：字段入库、隔离预留；当前恒为 default，检索不过滤
    title: str
    category: str
    effective_date: str
    text: str
    token_count: int
    clause_no: str | None = None
    section: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


def save_chunks(path: Path, chunks: list[ChunkRecord]) -> None:
    """把切片列表持久化为 JSONL（覆盖写）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[ChunkRecord]:
    """从 JSONL 恢复切片列表。"""
    chunks: list[ChunkRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(ChunkRecord.model_validate(json.loads(line)))
    return chunks


def iter_chunk_ids(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["chunk_id"]
