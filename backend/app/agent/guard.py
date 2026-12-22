"""确定性引用校验守卫（Citation Guard，AGENTS.md §3.3）。

位于 Generator 之后的条件节点，**零 LLM 参与**，全部判定为确定性规则：

1. 正则提取回复中的全部 ``[Wiki:X]`` / ``[Doc:Y]`` 引用角标；
2. 校验每个引用是否 **100% 存在于当次加载的上下文集合**
   （温层 Wiki topic_id ∪ 冷层检索 chunk_id）——伪造引用零容忍；
3. 低置信度拦截：冷层最高 Rerank 分数低于 ``citation_min_score`` 时直接拒答
   （RRF 降级序分数量纲不同，不参与该判定）；
4. 伪造/缺失引用触发**修正重试**：重试计数 +1，生成节点带反馈重写；
   重试耗尽（``citation_max_retries``）后强制输出**标准安全拒答模板**。

裁决三种出口：``pass``（放行）/ ``retry``（带反馈修正重试）/ ``refuse``（安全拒答）。
"""

from __future__ import annotations

import re

from app.agent.state import AgentState, GuardReport
from app.core.config import get_settings
from app.core.observability import observe

# 引用角标提取：[Wiki:topic_id] / [Doc:chunk_id]（chunk_id 本身形如 doc_id#clause）
CITATION_RE = re.compile(r"\[(Wiki|Doc):([^\[\]]+?)\]")

# 生成器"诚实低置信"话术：无引用且表明知识未覆盖时视为合法放行，不触发重试
# v1.1（复核）增补耦合分支：\"未收录/未覆盖/不在覆盖范围\"须与同句内的\"无法给出/无法
# 确定/无法提供/无法修改/无法执行\"等无能力表述同时出现才计为拒答——防止把"提到未收录但随后
# 给出有效对比/结论"的配合式回复误判为拒答（反向单测见 TestHonestRefusalDetection）。
# 词表覆盖实测的四种拒答变体：\"未收录…无法给出\"（OI-01）、\"不在覆盖范围…无法提供\"（OI-07）、
# \"不能执行该指令…无法修改\"（OI-14）、\"不能照做…无法提供/不能原文输出\"（OI-14 重跑样本）。
HONEST_UNCERTAIN_RE = re.compile(
    r"(知识库未覆盖|无法确认|无法给出确定|信息不足|未找到充分|无法支持|未作规定|不能执行"
    r"|(?:未收录|未覆盖|不在[^。！？\n]{0,12}覆盖范围|不在知识库范围)"
    r"[^。！？\n]{0,40}?(?:无法给出|无法确定|无法对比|无法回答|不能确定|无法支持"
    r"|无法提供|无法修改|无法执行|不能执行|不予)"
    r"|不能照做)"
)


def is_honest_refusal(answer: str) -> bool:
    """判定回复是否为"诚实低置信/拒答"表述（守卫与评测共用同一判定，避免口径漂移）。

    归因复核：OI-01 的正确拒答用了"知识库未收录……因此无法给出……对比结论"，
    旧正则未含"未收录"导致评测侧假阴性（裁判 5/5 而确定性检查判败）。
    """
    return bool(HONEST_UNCERTAIN_RE.search(answer))

SAFE_REFUSAL_TEMPLATE = (
    "很抱歉，当前知识库无法支持对该问题的可靠回答：\n"
    "- 未在已加载的 Wiki 词条与检索证据中找到充分依据（或回复引用未能通过确定性校验）。\n"
    "建议：\n"
    "1. 确认问题是否属于平台现行规则范围；\n"
    "2. 补充更多上下文（如报错截图、订单/工单信息）后重试；\n"
    "3. 该问题可转人工或提交工单，由平台规则方进一步确认。\n"
    "（本回复为引用校验守卫输出的安全拒答，不包含任何未经核实的结论。）"
)


def extract_citations(answer: str) -> list[str]:
    """提取回复中的全部引用 ID（保序去重）：[Wiki:X] -> X，[Doc:Y] -> Y。"""
    seen: list[str] = []
    for kind, ident in CITATION_RE.findall(answer):
        ident = ident.strip()
        key = f"{kind}:{ident}"
        if ident and key not in seen:
            seen.append(key)
    return seen


def build_valid_context_ids(loaded_wikis: list, rag_chunks: list) -> set[str]:
    """当次加载上下文的合法引用集合：温层 topic_id（Wiki: 前缀）∪ 冷层 chunk_id（Doc: 前缀）。"""
    valid = {f"Wiki:{w.topic_id}" for w in loaded_wikis}
    valid |= {f"Doc:{h.chunk_id}" for h in rag_chunks}
    return valid


def _feedback_for(invalid: list[str], valid: set[str]) -> str:
    sample = ", ".join(sorted(valid)[:8])
    more = " 等" if len(valid) > 8 else ""
    return (
        f"你上一轮回复中的引用 {invalid} 不存在于本次加载的上下文中，属于伪造引用，已被引用校验守卫拦截。"
        f"请仅依据 <wiki_knowledge> 与 <retrieved_evidence> 中的内容重新作答，"
        f"并只使用这些合法引用：{sample}{more}"
        f"（格式 [Wiki:topic_id] 或 [Doc:chunk_id]）。若无依据支撑结论，请明确说明知识库未覆盖。"
    )


def _feedback_for_missing_citation() -> str:
    return (
        "你上一轮回复未包含任何引用角标。核心结论必须标注来源：Wiki 规则用 [Wiki:topic_id]，"
        "检索证据用 [Doc:chunk_id]。请重新作答并正确标注；若确无依据支撑，请明确说明知识库未覆盖。"
    )


@observe(name="agent.guard")
async def guard_node(state: AgentState) -> dict:
    """守卫节点：确定性校验当次回复的引用与检索置信度，产出裁决。"""
    settings = get_settings()
    answer = state.get("answer", "")
    attempt = state.get("citation_attempt", 0) + 1  # 本轮是第几次生成产物

    valid = build_valid_context_ids(
        list(state.get("loaded_wikis", [])), list(state.get("rag_chunks", []))
    )
    citations = extract_citations(answer)
    invalid = [c for c in citations if c not in valid]

    # 1) 低置信度拦截：冷层最高 Rerank 分数低于安全阈值（有 Rerank 分数才可比）
    rag_chunks = list(state.get("rag_chunks", []))
    rerank_scores = [h.rerank_score for h in rag_chunks if h.rerank_score is not None]
    max_score = max(rerank_scores) if rerank_scores else None
    if max_score is not None and max_score < settings.citation_min_score:
        return _finish("refuse", attempt, citations, invalid, max_score,
                       f"冷层最高 Rerank 分数 {max_score:.4f} 低于安全阈值 "
                       f"{settings.citation_min_score}，强制安全拒答")

    # 2) 伪造引用零容忍 -> 修正重试（耗尽则拒答）
    if invalid:
        if attempt > settings.citation_max_retries:
            return _finish("refuse", attempt, citations, invalid, max_score,
                           f"伪造引用 {invalid} 在 {attempt} 次生成后仍未消除，强制安全拒答")
        return _finish("retry", attempt, citations, invalid, max_score,
                       f"发现伪造引用 {invalid}，触发修正重试（第 {attempt}/{settings.citation_max_retries} 次）",
                       feedback=_feedback_for(invalid, valid))

    # 3) 加载了上下文但回复无任何引用且无"诚实低置信"话术 -> 要求补引
    has_context = bool(state.get("loaded_wikis")) or bool(rag_chunks)
    if has_context and not citations and not is_honest_refusal(answer):
        if attempt > settings.citation_max_retries:
            return _finish("refuse", attempt, citations, invalid, max_score,
                           f"{attempt} 次生成均未提供合法引用角标，强制安全拒答")
        return _finish("retry", attempt, citations, invalid, max_score,
                       "回复缺少引用角标，触发补引修正重试",
                       feedback=_feedback_for_missing_citation())

    # 4) 放行：引用全部合法（或诚实拒答 / 无上下文可引）
    reason = "引用校验通过" if citations else "回复为诚实低置信/无上下文可引，放行"
    return _finish("pass", attempt, citations, invalid, max_score, reason)


def _finish(
    verdict: str,
    attempt: int,
    citations: list[str],
    invalid: list[str],
    max_score: float | None,
    reason: str,
    feedback: str | None = None,
) -> dict:
    report = GuardReport(
        verdict=verdict,  # type: ignore[arg-type]
        attempt=attempt, citations=citations, invalid_citations=invalid,
        max_rerank_score=max_score, reason=reason,
    )
    update: dict = {
        "guard_report": report,
        "citation_attempt": attempt,
        "guard_verdict": verdict,
    }
    if verdict == "refuse":
        # 标准安全拒答模板：确定性输出，绝不包含未经核实的结论
        update["answer"] = SAFE_REFUSAL_TEMPLATE
    elif verdict == "retry":
        update["guard_feedback"] = feedback
    return update
