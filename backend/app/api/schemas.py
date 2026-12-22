"""API 请求/响应模型。

v1.1 增量（只增不改）：``ChatRequest.tenant_id``（字段入库、隔离预留，MVP 只接受 default）、
``/api/wiki`` 的 ``domains`` / ``redlines``、词条的 ``domain_id`` / ``tenant_id``、域子索引响应。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.retrieval.chunk_store import DEFAULT_TENANT_ID


class HistoryItem(BaseModel):
    """多轮会话历史项（前端会话回放）。"""

    role: Literal["user", "assistant", "tool"]
    content: str
    name: str | None = None  # tool 消息的工具名
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    """POST /api/chat/stream 请求体。"""

    question: str = Field(min_length=1)
    history: list[HistoryItem] = Field(default_factory=list)
    tenant_id: str = Field(
        default=DEFAULT_TENANT_ID,
        description="租户标识（v1.1 字段入库、隔离预留）；MVP 只接受 default，否则 422",
    )

    @field_validator("tenant_id")
    @classmethod
    def _only_default_tenant(cls, value: str) -> str:
        if value != DEFAULT_TENANT_ID:
            raise ValueError(f"暂不支持的 tenant_id：{value!r}（当前只接受 {DEFAULT_TENANT_ID!r}）")
        return value


class WikiDomainSummary(BaseModel):
    """域摘要（v1.1）：根索引的一行，含该域词条数。"""

    domain_id: str
    name: str
    scope: str = ""
    sort_order: int = 0
    entry_count: int = 0


class WikiDomainIndexResponse(BaseModel):
    """GET /api/wiki/domains/{domain_id} 响应：域信息 + 子索引 Markdown 原文。"""

    domain_id: str
    name: str
    scope: str = ""
    sort_order: int = 0
    entry_count: int = 0
    index_md: str
    index_tokens: int = 0


class WikiEntryPreview(BaseModel):
    """词条目录预览（不含正文）。"""

    topic_id: str
    title: str
    category: str
    last_updated: str
    active_sources: list[str] = Field(default_factory=list)
    case_count: int = 0
    revision_count: int = 0
    domain_id: str = ""  # v1.1：所属业务域
    tenant_id: str = DEFAULT_TENANT_ID  # v1.1


class WikiIndexResponse(BaseModel):
    """GET /api/wiki 响应：全局目录 + 域列表 + 全局红线 + 词条预览列表。"""

    index_md: str
    entries: list[WikiEntryPreview] = Field(default_factory=list)
    domains: list[WikiDomainSummary] = Field(default_factory=list)  # v1.1：按 sort_order 排序
    redlines: list[str] = Field(default_factory=list)  # v1.1：全局红线


class WikiEntryResponse(BaseModel):
    """GET /api/wiki/{topic_id} 响应：完整词条（Markdown + 解析元数据）。"""

    markdown: str
    topic_id: str
    title: str
    category: str
    last_updated: str
    active_sources: list[str] = Field(default_factory=list)
    current_rules: str
    cases: list[str] = Field(default_factory=list)
    revisions: list[str] = Field(default_factory=list)
    history_versions: int = 0
    domain_id: str = ""  # v1.1：所属业务域
    tenant_id: str = DEFAULT_TENANT_ID  # v1.1


class UploadResult(BaseModel):
    """POST /api/docs/upload 响应：落盘 + Wiki 编译 + 检索重建摘要。"""

    doc_id: str
    doc_type: str
    saved_path: str
    compile_action: str  # create | update | supersede | failed
    domain_id: str = ""  # v1.1：词条所属业务域（编译失败时为空）
    folded_revisions: list[str] = Field(default_factory=list)
    index_tokens: int = 0
    reindex: dict | None = None  # 检索索引重建摘要（chunks/points/provider 等）
