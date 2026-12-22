"""检索索引摄取：切片 → 向量化 → Qdrant 写入 + BM25 语料落盘。

运行：cd backend && python -m app.retrieval.ingest [--provider api|hash] [--rebuild]
- provider=api：真实 Embedding API（需有效密钥，bge-m3 1024 维）
- provider=hash：本地确定性嵌入（占位密钥/离线，256 维）
- --rebuild：删除现有 Qdrant 数据后全量重建
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
from pathlib import Path

from app.core.config import get_settings
from app.retrieval.chunker import chunk_dataset
from app.retrieval.chunk_store import save_chunks
from app.retrieval.embeddings import build_embedder
from app.retrieval.vector_index import QdrantIndex


async def build_index(
    provider: str | None = None,
    *,
    raw_docs_dir: Path | None = None,
    qdrant_path: Path | None = None,
    chunks_path: Path | None = None,
) -> dict:
    """构建双引擎索引，返回摘要统计。

    同进程内若检索器单例已持有 Qdrant 路径锁（服务先应答过检索，再到达上传+reindex
    的生产顺序），必须先关闭其句柄再重建索引，否则第二个客户端报路径锁冲突
    （走查实测）；重建后下一次检索自动加载新索引。
    """
    from app.retrieval import hybrid as hybrid_mod

    if hybrid_mod._build_and_load.cache_info().currsize:
        retriever = hybrid_mod._build_and_load()
        hybrid_mod._build_and_load.cache_clear()
        retriever.close()
    settings = get_settings()
    raw_docs_dir = raw_docs_dir or settings.raw_docs_dir
    qdrant_path = qdrant_path or settings.qdrant_db_dir
    chunks_path = chunks_path or (settings.data_dir / "derived" / "chunks.jsonl")

    chunks = await chunk_dataset(raw_docs_dir)
    save_chunks(chunks_path, chunks)

    embedder = build_embedder(settings, provider)
    vectors = await embedder.embed([c.text for c in chunks])

    index = QdrantIndex(qdrant_path)
    index.ensure_collection(embedder.dim)
    points = index.upsert(chunks, vectors)
    index.close()

    return {
        "provider": embedder.provider,
        "dim": embedder.dim,
        "chunks": len(chunks),
        "points": points,
        "qdrant_path": str(qdrant_path),
        "chunks_path": str(chunks_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EvoSOP-Agent 检索索引摄取")
    parser.add_argument("--provider", choices=["api", "hash"], default=None,
                        help="Embedding 提供方（默认取配置 EMBEDDING_PROVIDER）")
    parser.add_argument("--rebuild", action="store_true", help="删除本地 Qdrant 数据后重建")
    args = parser.parse_args()

    settings = get_settings()
    if args.rebuild and settings.qdrant_db_dir.exists():
        shutil.rmtree(settings.qdrant_db_dir)
        print(f"[rebuild] 已删除 {settings.qdrant_db_dir}")

    summary = asyncio.run(build_index(args.provider))
    print("[ingest 完成]", summary)


if __name__ == "__main__":
    main()
