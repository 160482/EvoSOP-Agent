"""Agent 工具原语：read_wiki / search_rag。

双引擎工具契约（技术方案 §2 Tool Execution 节点）：

- ``read_wiki(topic_id)``  ：读取 Wiki 词条 -> 温上下文素材（WarmWikiItem）。
  正文 = 当前生效规则 + 实战判例；``修订历史（已废止条款留档）`` 不进入推理上下文；
- ``search_rag(query)``    ：混合检索（Dense + BM25 -> RRF -> Rerank）-> 冷上下文素材
  （RetrievalHit 列表，chunk_id 与引用角标 [Doc:...] 契约对齐）。

每个工具返回 ``(payload, observation)``：payload 进入对应上下文层，observation 作为
ToolMessage 写入对话记忆层（受 ``cap_tool_obs`` 上限约束，后续轮次由观测掩码折叠）。
"""

from __future__ import annotations

import time
from functools import lru_cache

from app.context_engine.assembler import WarmWikiItem
from app.core.config import Settings, get_settings
from app.core.observability import observe
from app.core.tokens import count_tokens
from app.ingestion.wiki_store import WikiEntry, WikiStore
from app.retrieval import hybrid as _hybrid
from app.retrieval.hybrid_types import RetrievalHit

# 检索观测中每条切片正文保留的字符数（切片全量已进入冷层，历史只需可溯源摘要）
_HIT_TEXT_CHARS = 240


def get_wiki_store() -> WikiStore:
    """按全局配置构建 WikiStore（进程内单例）。"""
    return _build_wiki_store()


@lru_cache
def _build_wiki_store() -> WikiStore:
    settings = get_settings()
    return WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)


def render_wiki_text(entry: WikiEntry) -> str:
    """词条 -> 温上下文正文：当前生效规则 + 实战判例（不含已废止的修订历史）。"""
    parts = [entry.current_rules.strip()]
    if entry.cases:
        parts.append("【实战判例】\n" + "\n".join(f"- {c}" for c in entry.cases))
    return "\n\n".join(p for p in parts if p)


def cap_tool_obs(text: str, cap: int | None = None) -> str:
    """把工具观测截断到 Token 上限内（历史轨迹防线；温/冷层素材不受影响）。

    ``cap`` 缺省取 ``settings.tool_obs_token_cap``，随上下文档位变化
    （16k / 32k 档为 4,000，64k 档为 7,052），防止超长观测一次性撑爆 History 层。
    """
    cap = cap or get_settings().tool_obs_token_cap
    tokens = count_tokens(text)
    if tokens <= cap:
        return text
    cut = text[: max(1, int(len(text) * cap / tokens * 0.9))]
    return f"{cut}\n…（观测过长已截断：原始 {tokens} tokens，上限 {cap}）"


@observe(name="agent.tool.read_wiki")
async def read_wiki(
    topic_id: str, store: WikiStore | None = None
) -> tuple[WarmWikiItem, str]:
    """读取一个 Wiki 词条；返回（温层素材, 历史观测原文）。词条不存在抛 FileNotFoundError。"""
    store = store or get_wiki_store()
    entry = store.read(topic_id)
    text = render_wiki_text(entry)
    item = WarmWikiItem(
        topic_id=entry.topic_id, title=entry.title, text=text, date=entry.last_updated
    )
    obs = (
        f"[read_wiki] topic={topic_id}《{entry.title}》（更新 {entry.last_updated}）：\n{text}"
    )
    return item, cap_tool_obs(obs)


@observe(name="agent.tool.search_rag")
async def search_rag(
    query: str, top_k: int | None = None, settings: Settings | None = None
) -> tuple[list[RetrievalHit], str]:
    """混合检索联合查询；返回（冷层素材列表, 历史观测原文）。"""
    settings = settings or get_settings()
    top_k = top_k or settings.rag_top_k  # RAG Top-K 随上下文档位
    hits = await _hybrid.search_rag(query, top_k=top_k)
    if not hits:
        return hits, f"[search_rag] query={query!r} 未命中任何切片"
    lines = [
        f"{i}. {h.chunk_id}（score={h.score:.4f}｜{h.doc_type}｜{h.effective_date}）"
        f"《{h.title}》：{h.text[:_HIT_TEXT_CHARS]}{'…' if len(h.text) > _HIT_TEXT_CHARS else ''}"
        for i, h in enumerate(hits, start=1)
    ]
    obs = f"[search_rag] query={query!r} 命中 {len(hits)} 条：\n" + "\n".join(lines)
    return hits, cap_tool_obs(obs)
