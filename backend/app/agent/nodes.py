"""LangGraph 排障推理状态机节点。

节点流水线（技术方案 §2 排障推理管道，每跳经 @observe 上报 Langfuse Span）：

    router -> tools -> assemble -> generate
      │         │          │           │
      │         │          │           └─ 流式推理生成（token 逐块经 custom stream 推出）
      │         │          └─ ContextAssembler 四层预算治理（审计账单）
      │         └─ read_wiki / search_rag 双引擎执行（轨迹写入对话记忆层）
      └─ 读取热上下文 Wiki_Index.md 决策工具调用路径

Router 产出经 ``sanitize_plan`` 确定性纠偏（LLM 输出不可直接信任：无效或域外 topic 剔除、
空查询回退、无主题可读时降级检索）；路由 LLM 故障时降级为双引擎协同，不阻塞推理。

v1.1：Router 的流程为：读根索引 -> 域预选（确定性、零 LLM）-> 加载至多 2 个域子索引
-> 单次 LLM 决策。LLM 调用数恒为 1；无域过阈值时仍调用一次（负责改写检索词）并强制 route=rag。
域注册表不存在（知识库未初始化）时不加载任何域，等同"无域过阈值"。
"""

from __future__ import annotations

import time
from collections.abc import Mapping

from langchain_core.messages import ToolMessage
from langgraph.config import get_stream_writer

from app.agent.state import AgentState, GenerationMetrics, RouterPlan, ToolEvent
from app.agent.tools import get_wiki_store, read_wiki, search_rag
from app.context_engine.assembler import ContextAssembler
from app.core.config import get_settings
from app.core.llm import LLMClient, LLMError, UsageSink, build_llm_client, to_chat_messages
from app.core.observability import mark, observe
from app.core.tokens import count_tokens
from app.retrieval.domain_router import DomainRouter

# ---------------------------------------------------------------------------
# 系统提示词（热层；须与 Wiki_Index 一起控制在 hot_budget 之内）
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """你是云溯商城运营排障工作台的资深排障专家。回答规范：
1. 仅依据 <wiki_knowledge> 与 <retrieved_evidence> 中的知识作答，严禁依赖外部记忆编造规则；
2. 核心结论必须标注引用角标：Wiki 规则用 [Wiki:topic_id]，检索证据用 [Doc:source_id]
   （source_id 即 <retrieved_evidence source_id="..."> 标签的属性值，原样引用，勿自行改写）；
3. 若知识未覆盖或证据不足以给出确定结论，直接说明知识库未覆盖该问题，并指出缺少哪些信息；
4. 严禁给出证据文本中不存在的日期、版本号、生效顺序或流程关系（如"自某日起生效""A 先于 B 执行"）——
   只有证据原文明确写出的日期/版本/先后关系才能复述；无法确定时明确说明"证据未载明"；
5. 语言使用简体中文，输出结构：结论 → 依据条款 → 建议操作步骤。"""

# ---------------------------------------------------------------------------
# Router 节点
# ---------------------------------------------------------------------------

# 根索引是域路由表（不含词条），词条清单来自已加载的域子索引
ROUTER_SYSTEM_PROMPT = """你是排障工作台的调度路由器。基于 Wiki 根索引（域路由表与全局红线）、已加载的域子索引与用户问题，决定检索路径。

输出一个 JSON 对象：
{"route": "wiki" | "rag" | "both", "wiki_topics": ["topic_id"], "rag_query": "检索词", "reason": "一句话理由"}

判定规则：
- <wiki_index> 是域路由表：每个业务域一行（domain_id｜名称｜一句话范围｜关键词），不含词条；其中的全局红线是跨域硬约束，优先于各域规则；
- <domain_indexes> 是本轮已加载的域子索引（至多 2 个域）：wiki_topics 只能从中挑选，不得输出其中未出现的 topic_id；
- 宏观规则类（问政策/标准/比例/流程定义）：route=wiki，从域子索引挑选 1-3 个最相关的 topic_id；
- 具体报错/操作细节类（问某个报错、某次具体操作怎么办）：route=rag，把问题改写为适合检索的查询词；
- 多跳/复杂问题（既需要现行规则又需要具体场景细节对照）：route=both，同时给出 wiki_topics 与 rag_query；
- 已加载的域子索引中找不到任何相关主题（或未提供域子索引）时，route 必须包含 rag。
只输出 JSON 对象，不要任何其他文本或代码围栏。"""


def get_router_llm() -> LLMClient:
    """路由 LLM（低成本快模型；测试可替换）。"""
    return build_llm_client()


def get_generator_llm() -> LLMClient:
    """生成 LLM（主力推理模型；测试可替换）。"""
    return build_llm_client()


def get_domain_router() -> DomainRouter:
    """域预选器（确定性、零 LLM；测试可替换）。"""
    return DomainRouter(get_settings())


def _history_digest(chat_history: list, max_msgs: int = 4, max_chars: int = 80) -> str:
    """最近几条消息的一行式摘要（路由参考；当前问题单独传入不在此内）。"""
    recent = [str(m.content).strip().replace("\n", " ") for m in chat_history[-max_msgs:]]
    recent = [t[:max_chars] + ("…" if len(t) > max_chars else "") for t in recent if t]
    return " | ".join(recent) if recent else "（无）"


def _history_text(chat_history: list, max_msgs: int = 4, max_chars: int = 200) -> str:
    """追问回退预选用的文本：最近几条非工具消息的原文（各截断），换行拼接；无历史返回空串。"""
    lines = [
        str(m.content).strip()[:max_chars]
        for m in chat_history
        if getattr(m, "type", "") != "tool" and str(m.content).strip()
    ]
    return "\n".join(lines[-max_msgs:])


def sanitize_plan(
    plan: RouterPlan,
    question: str,
    valid_topics: Mapping[str, set[str]],
    domains: list[str] | None = None,
) -> RouterPlan:
    """确定性纠偏路由计划：LLM 输出不可直接信任，结构约束优先。

    ``valid_topics`` 形如 ``{domain_id: {topic_id}}``（本轮已加载子索引的域）：不属于已选域的 topic 一律剔除。
    ``domains`` 是代码预选的结果，不采纳模型输出；缺省取 ``valid_topics`` 的键序（即预选名次）。
    """
    adjusted = plan.adjusted
    selected = list(dict.fromkeys(domains if domains is not None else valid_topics))
    legal = set().union(*valid_topics.values()) if valid_topics else set()

    topics = [t for t in dict.fromkeys(plan.wiki_topics) if t in legal][:3]
    if topics != plan.wiki_topics or plan.domains != selected:
        adjusted = True

    rag_query = plan.rag_query.strip()
    if plan.route in ("rag", "both") and not rag_query:
        rag_query = question
        adjusted = True

    if plan.route == "wiki" and not topics:
        # 目录中没有可读主题：有检索词则退化为 rag，否则降级双引擎兜底
        plan.route = "rag" if rag_query else "both"
        rag_query = rag_query or question
        adjusted = True
    elif plan.route == "both" and not topics:
        plan.route = "rag"
        adjusted = True

    return RouterPlan(
        route=plan.route,
        domains=selected,
        wiki_topics=topics,
        rag_query=rag_query,
        reason=plan.reason,
        adjusted=adjusted,
        fallback=plan.fallback,
    )


@observe(name="agent.router")
async def router_node(state: AgentState) -> dict:
    """路由节点：读取根索引（域路由表），域预选后把至多 2 个域子索引包进 ``<domain_index>``，单次 LLM 决策。

    域注册表不存在（知识库未初始化）时预选为空，等同"无域过阈值"：计划强制为 rag。
    """
    store = get_wiki_store()
    try:
        wiki_index = store.read_index()
    except FileNotFoundError:
        wiki_index = "（Wiki 目录为空，知识库未编译）"
    question = state["question"]
    history = _history_digest(list(state.get("chat_history", [])))

    domain_source = "question"
    scores = get_domain_router().preselect(question, store)
    history_text = _history_text(list(state.get("chat_history", [])))
    if not scores and history_text:
        # 追问回退（v1.1 修订）：问题本身无域过阈值时，用最近对话做一次预选（零 LLM）；
        # 仍无域才走 no_domain
        scores = get_domain_router().preselect(history_text, store)
        domain_source = "history" if scores else "question"

    body = f"<wiki_index>\n{wiki_index}\n</wiki_index>\n\n"
    blocks: list[str] = []
    loaded: list[str] = []
    for item in scores:
        try:
            index_text = store.read_domain_index(item.domain_id)
        except FileNotFoundError:
            continue  # 子索引尚未生成：该域不进入提示，其词条也不可被选中
        blocks.append(
            f'<domain_index domain_id="{item.domain_id}">\n{index_text}\n</domain_index>'
        )
        loaded.append(item.domain_id)
    if blocks:
        body += "<domain_indexes>\n" + "\n".join(blocks) + "\n</domain_indexes>\n\n"
    valid_topics = {domain: store.topic_ids_of_domain(domain) for domain in loaded}

    messages = [
        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": body + f"最近对话：{history}\n用户问题：{question}"},
    ]
    try:
        llm = get_router_llm()
        raw = await llm.chat_json(messages, model=llm.fast_model)
        plan = RouterPlan.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 —— 路由失败降级双引擎，不阻塞推理（不经纠偏）
        plan = RouterPlan(
            route="both",
            rag_query=question,
            reason=f"路由 LLM 不可用，降级双引擎：{exc}",
            adjusted=True,
            domains=list(loaded),
        )
    else:
        plan.domains = list(loaded)
        if not loaded:
            # 无域过阈值：LLM 仍被调用一次（负责改写检索词），计划强制为 rag
            forced = plan.route != "rag" or bool(plan.wiki_topics) or not plan.rag_query.strip()
            plan = RouterPlan(
                route="rag",
                rag_query=plan.rag_query.strip() or question,
                reason=plan.reason or "无业务域过阈值，直接走混合检索",
                adjusted=plan.adjusted or forced,
                fallback="no_domain",
            )
        plan = sanitize_plan(plan, question, valid_topics, domains=loaded)
    # v1.1：域预选结果挂到 span（Langfuse 侧可直接按域筛选/对比路由效果）
    mark(
        domains=list(loaded),
        domain_scores={s.domain_id: round(s.score, 4) for s in scores},
        domain_source=domain_source,
        route=plan.route,
        fallback=plan.fallback,
        adjusted=plan.adjusted,
        wiki_topics=list(plan.wiki_topics),
    )
    return {
        "plan": plan,
        "wiki_index": wiki_index,
        "root_index": wiki_index,
        "domains": list(loaded),
        "domain_scores": scores,
        "domain_indexes_loaded": list(loaded),
        "domain_source": domain_source,
    }


# ---------------------------------------------------------------------------
# Tools 节点
# ---------------------------------------------------------------------------


@observe(name="agent.tools")
async def tools_node(state: AgentState) -> dict:
    """工具执行节点：按计划执行 read_wiki / search_rag，轨迹写入对话记忆层。"""
    plan = state["plan"]
    events: list[ToolEvent] = []
    tool_msgs: list[ToolMessage] = []
    loaded_wikis = []
    rag_chunks = []
    seq = 0

    async def _run(tool: str, args: dict, coro, source_ids_fn=None):
        """执行单个工具：成功返回 payload，失败记录事件并返回 None。"""
        nonlocal seq
        seq += 1
        start = time.perf_counter()
        try:
            payload, obs = await coro
        except Exception as exc:  # noqa: BLE001 —— 单工具失败降级记录，不阻塞其余工具
            events.append(ToolEvent(
                tool=tool, args=args, ok=False,
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                error=str(exc),
            ))
            tool_msgs.append(ToolMessage(
                content=f"[{tool}] 执行失败：{exc}",
                tool_call_id=f"tool_call_{seq}_{tool}",
                name=tool,
            ))
            return None
        source_ids = list(source_ids_fn(payload)) if source_ids_fn else []
        events.append(ToolEvent(
            tool=tool, args=args, ok=True,
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
            summary=f"{tool} 完成（{len(obs)} 字符）",
        ))
        tool_msgs.append(ToolMessage(
            content=obs,
            tool_call_id=f"tool_call_{seq}_{tool}",
            name=tool,
            additional_kwargs={"source_ids": source_ids},
        ))
        return payload

    if plan.route in ("wiki", "both"):
        for topic in plan.wiki_topics:
            item = await _run(
                "read_wiki", {"topic_id": topic}, read_wiki(topic),
                source_ids_fn=lambda it: [it.topic_id],
            )
            if item is not None:
                loaded_wikis.append(item)

    if plan.route in ("rag", "both"):
        hits = await _run(
            "search_rag", {"query": plan.rag_query}, search_rag(plan.rag_query),
            source_ids_fn=lambda hs: [h.chunk_id for h in hs],
        )
        if hits is not None:
            rag_chunks = hits
            if events and events[-1].tool == "search_rag" and events[-1].ok:
                events[-1].args = {"query": plan.rag_query, "hits": len(rag_chunks)}

    return {
        "chat_history": tool_msgs,
        "tool_events": events,
        "loaded_wikis": loaded_wikis,
        "rag_chunks": rag_chunks,
    }


# ---------------------------------------------------------------------------
# Assemble 节点
# ---------------------------------------------------------------------------


@observe(name="agent.assemble")
async def assemble_node(state: AgentState) -> dict:
    """上下文组装节点：ContextAssembler 四层预算治理，输出 final_messages 与审计账单。"""
    settings = get_settings()
    assembler = ContextAssembler(settings)
    final_messages, audit = assembler.assemble(
        system_prompt=SYSTEM_PROMPT,
        wiki_index=state["wiki_index"],
        loaded_wikis=list(state.get("loaded_wikis", [])),
        rag_chunks=list(state.get("rag_chunks", [])),
        chat_history=list(state.get("chat_history", [])),
        current_query=state["question"],
    )
    # v1.1：档位、有效预算与会话前缀占比挂到 span（前缀锁定效果的观测口径）
    mark(
        profile=audit.profile,
        tier_budget=audit.tier_budget,
        effective_budget=audit.effective_budget,
        total_tokens=audit.total_tokens,
        layer_quota_actual=dict(audit.layer_quota_actual),
        static_prefix_tokens=audit.static_prefix_tokens,
        session_prefix_tokens=audit.session_prefix_tokens,
        session_prefix_ratio=audit.session_prefix_ratio,
        mask_pending_tokens=audit.mask_pending_tokens,
        eviction_floor_turn=audit.eviction_floor_turn,
    )
    return {"final_messages": final_messages, "context_audit": audit}


# ---------------------------------------------------------------------------
# Generator 节点
# ---------------------------------------------------------------------------


def _safe_stream_writer():
    """custom stream 写手：非流式上下文（ainvoke/单测）返回 None，节点自动跳过推送。"""
    try:
        return get_stream_writer()
    except Exception:  # noqa: BLE001 —— Runnable 上下文之外
        return None


@observe(name="agent.generate")
async def generate_node(state: AgentState) -> dict:
    """流式推理生成节点：逐块产出回复（custom stream），累计为最终答案。

    CitationGuard 触发修正重试（citation_attempt >= 1）时，把守卫反馈作为
    追加的 user 轮注入本次请求，要求模型仅依据当次上下文重写引用。
    """
    llm = get_generator_llm()
    writer = _safe_stream_writer()
    attempt = state.get("citation_attempt", 0)
    wire_messages = to_chat_messages(list(state["final_messages"]))
    if attempt > 0 and state.get("guard_feedback"):
        wire_messages.append({"role": "user", "content": state["guard_feedback"]})
    parts: list[str] = []
    sink = UsageSink()
    started = time.perf_counter()
    first_token_at: float | None = None
    async for tok in llm.chat_stream(wire_messages, usage=sink):
        if first_token_at is None:
            first_token_at = time.perf_counter()
        parts.append(tok)
        if writer is not None:
            writer({"type": "token", "content": tok})
    answer = "".join(parts).strip()
    if not answer:
        raise LLMError("生成器返回空回复（Provider 可能被 max_tokens 截断）")
    # 指标取末次尝试；累计生成次数与输出 tokens（含被守卫否决的尝试）
    previous = state.get("generation_metrics")
    output_tokens = sink.usage.completion_tokens if sink.usage is not None else count_tokens(answer)
    metrics = GenerationMetrics(
        attempt=attempt + 1,
        attempts=attempt + 1,
        ttft_ms=round((first_token_at - started) * 1000, 2) if first_token_at is not None else None,
        first_token_ms=sink.first_token_ms,
        output_tokens=output_tokens,
        output_tokens_total=(previous.output_tokens_total if previous is not None else 0) + output_tokens,
        usage=sink.usage,
    )
    mark(
        attempt=metrics.attempt,
        first_token_ms=metrics.first_token_ms,
        ttft_ms=metrics.ttft_ms,
        output_tokens=metrics.output_tokens,
        output_tokens_total=metrics.output_tokens_total,
        prompt_tokens=metrics.usage.prompt_tokens if metrics.usage is not None else None,
        cached_tokens=metrics.usage.cached_tokens if metrics.usage is not None else None,
        reasoning_tokens=metrics.usage.reasoning_tokens if metrics.usage is not None else None,
    )
    return {"answer": answer, "generation_metrics": metrics}
