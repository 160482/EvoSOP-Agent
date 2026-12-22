"""``tenant_id`` 背填（v1.1 / ）：为 v1.0 写出的 ``chunks.jsonl`` 与 Qdrant payload
补上 ``tenant_id``，不重新嵌入、不改动向量。

运行（在 backend/ 目录下；``--apply`` 前须先停止后端——Qdrant 本地模式按路径加锁）：

    python -m app.retrieval.backfill            # 默认即 --check：只读核对，不改任何数据
    python -m app.retrieval.backfill --check
    python -m app.retrieval.backfill --apply

核对口径（技术方案 §11 背填对齐基线）：``chunks.jsonl`` 非空行数、不同 ``chunk_id`` 数、
Qdrant point 数三者相等才允许 ``--apply``；不相等时退出码 1，应先重建索引
（``python -m app.retrieval.ingest --rebuild``）。``--apply`` 后再次逐点核对：
point 数、维度、向量均不变，且每条 jsonl 行与每个 payload 都带 ``tenant_id``。

退出码：通过 0，否则 1。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import BaseModel

from app.core.config import get_settings
from app.retrieval.chunk_store import DEFAULT_TENANT_ID
from app.retrieval.vector_index import QdrantIndex


class BackfillError(RuntimeError):
    """背填前置条件不满足或执行后核对失败；后者意味着数据可能已部分更新。"""


class BackfillReport(BaseModel):
    """一次核对或背填的结果。``*_needing_backfill`` 是执行前的缺口，``*_updated`` 是本次实际写入量。"""

    chunks_path: str
    qdrant_path: str
    jsonl_lines: int = 0  # 非空行数
    distinct_chunk_ids: int = 0
    qdrant_points: int = 0
    dim: int | None = None
    jsonl_needing_backfill: int = 0
    payload_needing_backfill: int = 0
    applied: bool = False
    jsonl_updated: int = 0
    payload_updated: int = 0

    @property
    def aligned(self) -> bool:
        """三量相等且非空——允许写入的前置条件。"""
        return self.jsonl_lines > 0 and self.jsonl_lines == self.distinct_chunk_ids == self.qdrant_points

    @property
    def complete(self) -> bool:
        """对齐且已无缺口（执行后的验收口径）。"""
        return self.aligned and self.jsonl_needing_backfill == 0 and self.payload_needing_backfill == 0

    def render(self) -> str:
        lines = [
            f"[backfill] {'已执行' if self.applied else '只读核对'}｜chunks.jsonl={self.chunks_path}｜qdrant={self.qdrant_path}",
            f"  对齐：jsonl 非空行 {self.jsonl_lines}｜不同 chunk_id {self.distinct_chunk_ids}｜"
            f"Qdrant point {self.qdrant_points}｜维度 {self.dim} → "
            + ("一致 ✓" if self.aligned else "不一致 ✗（请先重建索引：python -m app.retrieval.ingest --rebuild）"),
            f"  tenant_id：jsonl 缺 {self.jsonl_needing_backfill} 行｜payload 缺 {self.payload_needing_backfill} 个 point",
        ]
        if self.applied:
            lines.append(
                f"  本次写入：jsonl {self.jsonl_updated} 行｜payload {self.payload_updated} 个 point（向量未改动）"
            )
        return "\n".join(lines)


def _has_tenant(record: dict) -> bool:
    return bool((record.get("tenant_id") or "").strip())


def _with_tenant(record: dict, tenant_id: str) -> dict:
    """把 tenant_id 插在 doc_type 之后，与 ``ChunkRecord.model_dump()`` 的字段顺序一致。"""
    items = list(record.items())
    if "doc_type" in record:
        at = [key for key, _ in items].index("doc_type") + 1
        return dict(items[:at] + [("tenant_id", tenant_id)] + items[at:])
    return {**record, "tenant_id": tenant_id}


def _scan_jsonl(path: Path) -> tuple[int, int, int]:
    """返回 (非空行数, 不同 chunk_id 数, 缺 tenant_id 的行数)。"""
    lines = needing = 0
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped:
                continue
            lines += 1
            record = json.loads(stripped)
            seen.add(record["chunk_id"])
            if not _has_tenant(record):
                needing += 1
    return lines, len(seen), needing


def _rewrite_jsonl(path: Path, tenant_id: str) -> int:
    """给缺 tenant_id 的行补字段后原子替换原文件；已有该字段的行保持原字节。返回改写的行数。"""
    updated = 0
    tmp = path.with_name(path.name + ".tmp")
    # newline=""：读写的行尾都原样保留，不改动的行逐字节不变
    with path.open("r", encoding="utf-8", newline="") as src, tmp.open("w", encoding="utf-8", newline="") as dst:
        for raw in src:
            stripped = raw.strip()
            record = json.loads(stripped) if stripped else None
            if record is None or _has_tenant(record):
                dst.write(raw)
                continue
            eol = "\r\n" if raw.endswith("\r\n") else "\n"
            dst.write(json.dumps(_with_tenant(record, tenant_id), ensure_ascii=False) + eol)
            updated += 1
    if updated:
        os.replace(tmp, path)
    else:
        tmp.unlink()
    return updated


def backfill_tenant(
    chunks_path: Path,
    qdrant_path: Path,
    *,
    tenant_id: str = DEFAULT_TENANT_ID,
    apply: bool = False,
) -> BackfillReport:
    """核对（默认）或执行 ``tenant_id`` 背填。

    - ``apply=False``：只读，不改任何数据；
    - ``apply=True``：三量不相等则抛 ``BackfillError`` 且不写入；否则只给缺失的 jsonl 行与 payload
      补字段（幂等：重复执行写入量为 0），随后逐点核对 point 数、维度、向量不变。
    """
    if not chunks_path.exists():
        raise BackfillError(f"chunks.jsonl 不存在：{chunks_path}（请先运行 python -m app.retrieval.ingest）")
    lines, distinct, jsonl_needing = _scan_jsonl(chunks_path)
    try:
        index = QdrantIndex(qdrant_path)
        points = index.fetch_points()
    except Exception as exc:  # noqa: BLE001 —— 多为后端未停止导致的路径锁冲突
        raise BackfillError(
            f"无法读取 Qdrant 本地库 {qdrant_path}：{exc!r}（Qdrant 本地模式按路径加锁，请先停止后端）"
        ) from exc

    report = BackfillReport(
        chunks_path=str(chunks_path), qdrant_path=str(qdrant_path),
        jsonl_lines=lines, distinct_chunk_ids=distinct, qdrant_points=len(points), dim=index.dim(),
        jsonl_needing_backfill=jsonl_needing,
        payload_needing_backfill=sum(1 for p in points if not _has_tenant(p.payload or {})),
    )
    try:
        if not apply:
            return report
        if not report.aligned:
            raise BackfillError(
                "三量不相等，拒绝写入（应先重建索引）："
                f"jsonl 非空行 {lines}｜不同 chunk_id {distinct}｜Qdrant point {len(points)}"
            )
        report.applied = True
        vectors_before = {p.id: p.vector for p in index.fetch_points(with_vectors=True)}
        pending_ids = [p.payload["chunk_id"] for p in points if not _has_tenant(p.payload or {})]

        report.jsonl_updated = _rewrite_jsonl(chunks_path, tenant_id)
        report.payload_updated = index.set_payload({"tenant_id": tenant_id}, chunk_ids=pending_ids)

        # 执行后逐点核对：point 数 / 维度 / 向量不变，且不再有缺口
        after = index.fetch_points(with_vectors=True)
        lines_after, distinct_after, jsonl_needing_after = _scan_jsonl(chunks_path)
        payload_needing_after = sum(1 for p in after if not _has_tenant(p.payload or {}))
        report.jsonl_needing_backfill, report.payload_needing_backfill = jsonl_needing_after, payload_needing_after
        vectors_after = {p.id: p.vector for p in after}
        problems = []
        if (lines_after, distinct_after, len(after)) != (lines, distinct, len(points)):
            problems.append(f"数量变化：行 {lines}->{lines_after}｜chunk_id {distinct}->{distinct_after}｜point {len(points)}->{len(after)}")
        if index.dim() != report.dim:
            problems.append(f"维度变化：{report.dim}->{index.dim()}")
        if vectors_after != vectors_before:
            problems.append("向量发生变化")
        if jsonl_needing_after or payload_needing_after:
            problems.append(f"仍有缺口：jsonl 缺 {jsonl_needing_after} 行｜payload 缺 {payload_needing_after} 个 point")
        if problems:
            raise BackfillError("背填后核对失败：" + "；".join(problems))
        return report
    finally:
        index.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EvoSOP-Agent tenant_id 背填（默认只读核对，不改数据）")
    parser.add_argument("--apply", action="store_true", help="执行背填（需先停止后端）")
    parser.add_argument("--check", action="store_true", help="只读核对（默认行为，显式写出以便留痕）")
    args = parser.parse_args(argv)
    if args.apply and args.check:
        parser.error("--apply 与 --check 不能同时使用")

    settings = get_settings()
    chunks_path = settings.data_dir / "derived" / "chunks.jsonl"
    qdrant_path = settings.qdrant_db_dir
    try:
        report = backfill_tenant(chunks_path, qdrant_path, apply=args.apply)
    except BackfillError as exc:
        print(f"[backfill] ✗ {exc}")
        return 1
    print(report.render())
    ok = report.complete if args.apply else report.aligned
    print(f"[backfill] {'通过 ✓' if ok else '失败 ✗'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
