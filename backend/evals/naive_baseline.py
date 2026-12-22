"""纯 Naive RAG 基线（消融对照组之一）。

与 EvoSOP 的差异刻意保持最小、公平：
- 相同语料库与同一检索引擎（hybrid.search_rag，同样的 Dense+BM25+RRF+Rerank 链路，
  检索召回能力与 EvoSOP 完全一致）；
- 差异仅在"治理层"：无 Router 路由（问题原文单发检索）、无 Wiki 温层、无四层预算
  组装（检索切片与完整对话历史原样拼接）、无观测掩码、无 Citation Guard、
  不要求引用角标、证据切片取 Top-5。

该基线复现规格 §1.1 描述的三大缺陷：新旧规则冲突盲区（冲突条款同时进 Prompt）、
上下文腐化（历史与观测无治理地全量进 Prompt）、无引用守卫。
"""

from __future__ import annotations

import time

from langchain_core.messages import BaseMessage, HumanMessage

from app.context_engine.assembler import ContextAuditReport, LayerBreakdown
from app.core.llm import build_llm_client
from app.core.tokens import count_tokens

from evals.golden_schema import GoldenCase
from evals.sample_runner import _history_material

NAIVE_SYSTEM_PROMPT = """你是云溯商城的运营排障助手。请仅依据下方「检索片段」与「对话历史」回答用户问题。
若片段与历史不足以给出确定结论，请明确说明无法确定，不要编造规则、数值或流程。
输出结构：结论 → 依据 → 建议操作。"""

NAIVE_TOP_K = 5


def _render_history(history: list[BaseMessage]) -> str:
    """Naive 基线不做任何治理：对话历史（含历史工具输出原文）全量拼接。"""
    lines = []
    for m in history:
        if isinstance(m, HumanMessage):
            lines.append(f"商家：{m.content}")
        elif m.type == "tool":
            lines.append(f"[历史工具输出]\n{m.content}")
        else:
            lines.append(f"客服/助手：{m.content}")
    return "\n".join(lines)


def build_naive_messages(case: GoldenCase, history: list[BaseMessage], hits) -> list[dict[str, str]]:
    """组装单发 Prompt：system（含检索片段）+ 全量对话历史 + 当前问题。"""
    evidence = "\n\n".join(
        f"[{h.chunk_id}]（{h.doc_type}｜{h.effective_date}）\n{h.text}" for h in hits
    )
    messages: list[dict[str, str]] = [{
        "role": "system",
        "content": f"{NAIVE_SYSTEM_PROMPT}\n\n<retrieved_chunks>\n{evidence}\n</retrieved_chunks>",
    }]
    if history:
        messages.append({"role": "user", "content": f"（对话历史）\n{_render_history(history)}"})
        messages.append({"role": "assistant", "content": "好的，我已了解上述对话背景，请继续。"})
    messages.append({"role": "user", "content": case.question})
    return messages


async def run_naive(case: GoldenCase, history: list[BaseMessage]) -> "SampleRun":
    """纯 Naive RAG 单发运行：检索 Top-5 → 拼 Prompt → 一次性生成。"""
    from app.retrieval import hybrid as _hybrid
    from evals.evaluator import SampleRun

    start = time.perf_counter()
    try:
        hits = await _hybrid.search_rag(case.question, top_k=NAIVE_TOP_K)
        messages = build_naive_messages(case, history, hits)
        llm = build_llm_client()
        answer = (await llm.chat(messages)).strip()
    except Exception as exc:  # noqa: BLE001 —— 运行异常不阻断评估，降级记录
        return SampleRun(
            question=case.question,
            run_error=f"{type(exc).__name__}: {exc}",
            duration_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    input_tokens = sum(count_tokens(m["content"]) for m in messages)
    audit = ContextAuditReport(
        total_tokens=input_tokens,
        budget=max(input_tokens, 1),  # Naive 无预算治理：不判超预算，仅记账
        saved_by_masking=0,
        masked_tool_obs=0,
        layer_breakdown=LayerBreakdown(history=count_tokens(_render_history(history))),
        layer_quota_actual={},
    )
    return SampleRun(
        question=case.question,
        answer=answer,
        rag_chunks=list(hits),
        context_audit=audit,
        history_input_tokens=count_tokens(_render_history(history)),
        history_material=_history_material(history),
        duration_ms=round((time.perf_counter() - start) * 1000, 1),
    )
