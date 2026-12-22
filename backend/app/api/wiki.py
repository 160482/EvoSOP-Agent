"""GET /api/wiki —— 全局目录与词条预览（透明调试工作台数据源）。

v1.1 增量（只增不改）：响应带 ``domains``（域列表与词条数）与 ``redlines``，词条带 ``domain_id`` /
``tenant_id``；新增 ``GET /api/wiki/domains/{domain_id}`` 返回域子索引。

另含 ``GET /api/chunks/{chunk_id}``（新增）：引用角标 [Doc:chunk_id]
的原文回溯接口，供前端点击角标弹出检索切片原文高亮。
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api.schemas import (
    WikiDomainIndexResponse,
    WikiDomainSummary,
    WikiEntryPreview,
    WikiEntryResponse,
    WikiIndexResponse,
)
from app.core.config import get_settings
from app.core.tokens import count_tokens
from app.ingestion.wiki_store import WikiStore
from app.retrieval.chunk_store import DEFAULT_TENANT_ID, ChunkRecord, load_chunks

router = APIRouter(prefix="/api/wiki", tags=["wiki"])


@lru_cache
def _cached_store() -> WikiStore:
    settings = get_settings()
    return WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)


def get_store() -> WikiStore:
    return _cached_store()


@router.get("")
async def wiki_index() -> WikiIndexResponse:
    """全局精简目录（根索引原文）+ 域列表 + 全局红线 + 词条预览列表。"""
    store = get_store()
    try:
        index_md = store.read_index()
    except FileNotFoundError:
        index_md = "（知识库为空，请先上传文档触发编译）"
    topics = store.list_topics()
    entries = [
        WikiEntryPreview(
            topic_id=e.topic_id, title=e.title, category=e.category,
            last_updated=e.last_updated, active_sources=e.active_sources,
            case_count=len(e.cases), revision_count=len(e.revisions),
            domain_id=e.domain_id, tenant_id=e.tenant_id,
        )
        for e in topics
    ]
    domains: list[WikiDomainSummary] = []
    redlines: list[str] = []
    try:
        registry = store.registry()
    except FileNotFoundError:
        registry = None  # 知识库未初始化：无域可列
    if registry is not None:
        counts = Counter(e.domain_id for e in topics)
        domains = [
            WikiDomainSummary(
                domain_id=d.domain_id, name=d.name, scope=d.scope, sort_order=d.sort_order,
                entry_count=counts.get(d.domain_id, 0),
            )
            for d in registry.ordered
        ]
        redlines = list(registry.redlines)
    return WikiIndexResponse(index_md=index_md, entries=entries, domains=domains, redlines=redlines)


@router.get("/domains/{domain_id}")
async def wiki_domain_index(domain_id: str) -> WikiDomainIndexResponse:
    """域子索引（v1.1）：根索引把问题路由到域之后，前端点开域查看其词条目录。"""
    store = get_store()
    try:
        spec = store.registry().get(domain_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="分层目录未启用：未找到域注册表 domains/_registry.json（v1.0 平铺库请先运行迁移）",
        ) from None
    if spec is None:
        raise HTTPException(status_code=404, detail=f"业务域不存在：{domain_id}")
    try:
        index_md = store.read_domain_index(domain_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return WikiDomainIndexResponse(
        domain_id=spec.domain_id, name=spec.name, scope=spec.scope, sort_order=spec.sort_order,
        entry_count=len(store.topic_ids_of_domain(domain_id)),
        index_md=index_md, index_tokens=count_tokens(index_md),
    )


@router.get("/{topic_id}")
async def wiki_entry(topic_id: str) -> WikiEntryResponse:
    """完整词条预览（Markdown 原文 + 解析后的三固定章节）。"""
    store = get_store()
    if not store.exists(topic_id):
        raise HTTPException(status_code=404, detail=f"Wiki 词条不存在：{topic_id}")
    entry = store.read(topic_id)
    return WikiEntryResponse(
        markdown=store.entry_path(topic_id).read_text(encoding="utf-8"),
        topic_id=entry.topic_id, title=entry.title, category=entry.category,
        last_updated=entry.last_updated, active_sources=entry.active_sources,
        current_rules=entry.current_rules, cases=entry.cases,
        revisions=entry.revisions,
        history_versions=len(store.history_versions(topic_id)),
        domain_id=entry.domain_id, tenant_id=entry.tenant_id or DEFAULT_TENANT_ID,
    )


# ---------------------------------------------------------------------------
# 引用角标原文回溯：[Doc:chunk_id] -> 检索切片原文
# ---------------------------------------------------------------------------


class ChunkResponse(BaseModel):
    """单个检索切片原文（引用角标弹层）。"""

    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    category: str
    effective_date: str
    clause_no: str | None = None
    text: str
    token_count: int = Field(ge=0)


@lru_cache
def _cached_chunks() -> dict[str, ChunkRecord]:
    """切片语料的进程内索引（小语料，一次性加载）。"""
    settings = get_settings()
    return {c.chunk_id: c for c in load_chunks(settings.data_dir / "derived" / "chunks.jsonl")}


def _find_chunk(chunk_id: str) -> ChunkRecord:
    record = _cached_chunks().get(chunk_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"检索切片不存在：{chunk_id}")
    return record


# 独立路由（不带 /api/wiki 前缀）：挂载在 app 级
chunks_router = APIRouter(prefix="/api/chunks", tags=["chunks"])


@chunks_router.get("/{chunk_id}")
async def chunk_detail(chunk_id: str) -> ChunkResponse:
    """[Doc:chunk_id] 引用角标的原文回溯（前端弹层高亮用）。"""
    record = _find_chunk(chunk_id)
    return ChunkResponse(
        chunk_id=record.chunk_id, doc_id=record.doc_id, doc_type=record.doc_type,
        title=record.title, category=record.category,
        effective_date=record.effective_date, clause_no=record.clause_no,
        text=record.text, token_count=record.token_count,
    )
