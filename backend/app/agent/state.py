"""AgentState 与路由计划模型。

LangGraph StateGraph 的全局状态契约（对应 AGENTS.md §3 架构 / 技术方案 §2 排障管道）：

- ``question``          当前用户问题（单轮内不变，由调用方写入初始状态）；
- ``chat_history``      对话记忆层素材：既有轮次消息（调用方传入）+ 本轮工具轨迹
  （ToolMessage，由 Tools 节点追加），使用 ``add_messages`` 归并；
- ``wiki_index``        热上下文目录 Wiki_Index.md 原文（Router 读取，Assembler 复用）；
  v1.1 分层布局下内容即根索引（域路由表 + 全局红线）；
- ``root_index``        v1.1：根索引原文（域路由表 + 全局红线，即 wiki_index）；
- ``domains``           v1.1：本轮预选并加载子索引的域（<= domain_top_k；无域过阈值时为空）；
- ``domain_scores``     v1.1：域预选得分（按名次，仅含过阈值的域）；
- ``domain_indexes_loaded`` v1.1：实际进入路由提示的域子索引所属域；
- ``domain_source``       v1.1：候选域来源（``question`` = 问题词面；``history`` = 追问回退）；
- ``plan``              Router 决策（RouterPlan）；
- ``tool_events``       工具调用轨迹事件（观测上报 / SSE 推送用）；
- ``loaded_wikis``      温层素材（read_wiki 结果，WarmWikiItem）；
- ``rag_chunks``        冷层素材（search_rag 命中，RetrievalHit）；
- ``final_messages``    ContextAssembler 组装后的最终推理消息序列；
- ``context_audit``     Token 审计账单（ContextAuditReport）；
- ``answer``            Generator 产出、带引用角标的最终回复。
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.context_engine.assembler import ContextAuditReport, WarmWikiItem
from app.core.llm import LLMUsage
from app.retrieval.domain_router import DomainScore
from app.retrieval.hybrid_types import RetrievalHit


class GuardReport(BaseModel):
    """引用校验守卫裁决报告（定义于 state 以避免 guard/state 循环依赖）。"""

    verdict: Literal["pass", "retry", "refuse"]
    attempt: int
    citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    max_rerank_score: float | None = None
    reason: str = ""


class GenerationMetrics(BaseModel):
    """生成节点指标（v1.1）：``done`` 事件 ``metrics`` 的来源。

    - ``attempt`` / ``attempts``：本次是第几次生成，以及累计生成次数（守卫重试会再次进入生成节点）；
    - ``ttft_ms``：首个**可见正文** token 的延迟（毫秒），取末次尝试。推理模型会先输出思考内容，
      这个值包含推理耗时，对应用户感知的等待；
    - ``first_token_ms``：首个流式增量的延迟（毫秒，正文或思考内容都算），近似预填充 + 排队延迟，
      是前缀缓存/前缀锁定效果的观测口径；Provider 未产出任何增量或为非流式调用时为 None；
    - ``usage``：末次尝试的 Provider usage（归一化；未返回则为 None）；
    - ``output_tokens``：末次尝试的输出 tokens（usage 优先，否则按 tiktoken 估算）；
    - ``output_tokens_total``：累计输出 tokens（含被守卫否决的尝试）。
    """

    attempt: int
    attempts: int
    ttft_ms: float | None = None
    first_token_ms: float | None = None
    output_tokens: int = 0
    output_tokens_total: int = 0
    usage: LLMUsage | None = None


class RouterPlan(BaseModel):
    """路由决策：三条引擎路径 wiki（宏观规则）/ rag（具体报错）/ both（多跳推理）。

    v1.1 新增 ``domains``（本轮加载子索引的域，<= 2，由确定性预选给出、不采纳模型输出；
    ``wiki_topics`` 必须属于这些域）与 ``fallback``（``no_domain`` = 无业务域过阈值，
    计划被强制为 rag）。无域过阈值时二者为空。
    """

    route: Literal["wiki", "rag", "both"] = "both"
    domains: list[str] = Field(default_factory=list)
    wiki_topics: list[str] = Field(default_factory=list)
    rag_query: str = ""
    reason: str = ""
    adjusted: bool = False  # 代码纠偏（剔除无效/域外 topic / 空查询回退）后置 True
    fallback: Literal["", "no_domain"] = ""


class ToolEvent(BaseModel):
    """一次工具调用的事件记录（CLI / SSE / Langfuse 上报）。"""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    duration_ms: float
    summary: str = ""
    error: str = ""


class AgentState(TypedDict, total=False):
    """排障推理状态机全局状态（各节点返回部分更新 dict 由 LangGraph 归并）。"""

    question: str
    chat_history: Annotated[list[BaseMessage], add_messages]
    wiki_index: str
    # ---- v1.1 分层目录 ----
    root_index: str
    domains: list[str]
    domain_scores: list[DomainScore]
    domain_indexes_loaded: list[str]
    domain_source: str  # v1.1：候选域来源，question = 问题词面；history = 追问回退用最近对话预选
    plan: RouterPlan
    tool_events: list[ToolEvent]
    loaded_wikis: list[WarmWikiItem]
    rag_chunks: list[RetrievalHit]
    final_messages: list[BaseMessage]
    context_audit: ContextAuditReport
    answer: str
    # ---- CitationGuard ----
    guard_report: GuardReport
    guard_verdict: str  # pass | retry | refuse（条件边路由键）
    citation_attempt: int  # 已执行的生成次数（guard 递增）
    guard_feedback: str  # retry 时传给生成器的修正反馈
    # ---- v1.1：生成指标（首 token 延迟、usage、尝试次数） ----
    generation_metrics: GenerationMetrics
