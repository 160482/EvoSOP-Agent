"""文档切片器：把 raw_docs 数据集切成带上下文与元数据的检索单元。

切片粒度策略：
- SOP   → 条款级（`{doc_id}#3.2`），正文面包屑前缀「《标题》 章节 第X条」保留段落上下文；
- 公告  → 整篇单切片（`{doc_id}#body`），公告本身短小且新旧条款对照必须完整；
- 工单  → 摘要切片（`{doc_id}#summary`）：标题 + 摘要 + 根因 + 处置，不索引噪音对话原文。

v1.1：切片的 ``tenant_id`` 取自文档 frontmatter（SOP / 公告的 YAML 头、工单 JSON 的同名字段），
文档未写时为 ``default``。
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.tokens import count_tokens
from app.retrieval.chunk_store import DEFAULT_TENANT_ID, ChunkRecord

_FM_KEY_RE = re.compile(r"^([a-z_]+):\s*(.+)$", re.MULTILINE)
_SECTION_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)
_CLAUSE_RE = re.compile(r"^###\s+([\d.]+)\s+(.+)$", re.MULTILINE)


def _token_count(text: str) -> int:
    return count_tokens(text)


def _parse_sop_frontmatter(text: str) -> dict[str, str]:
    """解析 SOP Markdown 头部的单值 frontmatter 键（忽略列表型字段）。"""
    block = text.split("---", 2)[1]
    return {k: v.strip().strip('"') for k, v in _FM_KEY_RE.findall(block) if v.strip()}


def _tenant_of(source: dict) -> str:
    """文档元数据里的 tenant_id；缺失或空白时取 default。"""
    return (source.get("tenant_id") or "").strip() or DEFAULT_TENANT_ID


def _chunk_sop(path: Path) -> list[ChunkRecord]:
    raw = path.read_text(encoding="utf-8")
    fm = _parse_sop_frontmatter(raw)
    body = raw.split("---", 2)[2].strip()
    tenant_id = _tenant_of(fm)

    chunks: list[ChunkRecord] = []
    # 按行扫描：## 段落标题切换章节，### 条款行直接成片，其余行累积为章节级切片
    lines = body.splitlines()
    section = ""
    section_ordinal = 0
    section_buf: list[str] = []
    clause_no_re = re.compile(r"^###\s+([\d.]+)\s+(.+)$")

    def flush_section() -> None:
        nonlocal section_ordinal
        text = "\n".join(section_buf).strip()
        if text:
            section_ordinal += 1
            chunks.append(_mk_record(
                doc_id=fm["doc_id"], doc_type="sop", title=fm["title"],
                category=fm["category"], effective_date=fm["effective_date"],
                chunk_sub=f"sec:{section_ordinal}", clause_no=None, section=section or "总则",
                text=f"《{fm['title']}》 {section or '总则'}\n{text}",
                tenant_id=tenant_id,
            ))

    for line in lines:
        heading = _SECTION_RE.match(line.strip())
        if heading:
            flush_section()
            section_buf = []
            section = heading.group(1).strip()
            continue
        m = clause_no_re.match(line.strip())
        if m:
            flush_section()
            section_buf = []
            no, clause_text = m.group(1), m.group(2).strip()
            chunks.append(_mk_record(
                doc_id=fm["doc_id"], doc_type="sop", title=fm["title"],
                category=fm["category"], effective_date=fm["effective_date"],
                chunk_sub=no, clause_no=no, section=section,
                text=f"《{fm['title']}》{section} 第{no}条：{clause_text}",
                tenant_id=tenant_id,
            ))
            continue
        section_buf.append(line)
    flush_section()
    return chunks


def _mk_record(doc_id: str, doc_type: str, title: str, category: str,
               effective_date: str, chunk_sub: str, text: str, *,
               clause_no: str | None = None, section: str | None = None,
               meta: dict | None = None, tenant_id: str = DEFAULT_TENANT_ID) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"{doc_id}#{chunk_sub}", doc_id=doc_id, doc_type=doc_type,
        tenant_id=tenant_id, title=title, category=category, effective_date=effective_date,
        text=text, token_count=_token_count(text), clause_no=clause_no,
        section=section, meta=meta or {},
    )


def _chunk_notice(path: Path) -> list[ChunkRecord]:
    raw = path.read_text(encoding="utf-8")
    fm = _parse_sop_frontmatter(raw)
    body = raw.split("---", 2)[2].strip()
    supersedes = re.findall(r'"([a-z_0-9]+)#([\d.]+)"', raw)
    return [_mk_record(
        doc_id=fm["doc_id"], doc_type="notice", title=fm["title"],
        category="业务变更公告", effective_date=fm["effective_date"],
        chunk_sub="body", text=body, tenant_id=_tenant_of(fm),
        meta={"supersedes": [f"{s}#{c}" for s, c in supersedes]},
    )]


def _chunk_ticket(path: Path) -> list[ChunkRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    res = data["resolution"]
    text = (
        f"《{data['title']}》（{data['category']}工单，{data['created_at']}，{data['channel']}）\n"
        f"摘要：{data['summary']}\n"
        f"根因：{res['root_cause']}\n"
        f"处置：{res['action']}"
    )
    return [_mk_record(
        doc_id=data["doc_id"], doc_type="ticket", title=data["title"],
        category=data["category"], effective_date=data["created_at"][:10],
        chunk_sub="summary", text=text, tenant_id=_tenant_of(data),
        meta={
            "resolved": res["resolved"],
            "related_docs": res["related_docs"],
            "merchant_id": data["merchant_id"],
        },
    )]


async def chunk_dataset(data_dir: Path | None = None) -> list[ChunkRecord]:
    """读取 raw_docs 数据集并生成全部切片（文件 IO 走线程池，保持异步优先）。"""
    settings: Settings = get_settings()
    data_dir = data_dir or settings.raw_docs_dir
    sop_dir, notice_dir, ticket_dir = data_dir / "sop", data_dir / "notices", data_dir / "tickets"

    def _collect() -> list[ChunkRecord]:
        chunks: list[ChunkRecord] = []
        for path in sorted(sop_dir.glob("*.md")):
            chunks.extend(_chunk_sop(path))
        for path in sorted(notice_dir.glob("*.md")):
            chunks.extend(_chunk_notice(path))
        for path in sorted(ticket_dir.glob("*.json")):
            chunks.extend(_chunk_ticket(path))
        return chunks

    chunks = await asyncio.to_thread(_collect)
    if not chunks:
        raise RuntimeError(
            f"未从 {data_dir} 切出任何文档：请先运行 python evals/generate_dataset.py 生成数据集"
        )
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise RuntimeError(f"chunk_id 重复：{dup[:5]}")
    return chunks
