"""四层上下文预算分配器与 XML 沙盒组装器测试。

- 超长边界：强行注入 30,000+ tokens 的检索切片与历史 -> 总输出严格 <= 16,384；
- XML 标签闭合完整（开闭数量一致）；
- 审计账单精确记录每层占用与截断条目；
- 动态腾挪、Hot 锁定、掩码节省统计、当前问题永不丢弃。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.context_engine.assembler import (
    ContextAssembler,
    ContextBudgetError,
    WarmWikiItem,
)
from app.context_engine.masking import count_messages_tokens
from app.retrieval.hybrid_types import RetrievalHit

BUDGET = 16384


def _big_text(target_tokens: int, seed: int = 0) -> str:
    """生成指定 token 规模的中文文本（约 1 字符/token）。"""
    unit = (
        f"[切片{seed}] 延迟发货赔付规则相关内容：买家申请路径、平台代扣流程、"
        "申诉凭证要求、历史案例对照、超时时长分级、不可抗力报备与免责衔接条款若干。"
    )
    text = ""
    while count_tokens_estimate(text) < target_tokens:
        text += unit
    return text


def count_tokens_estimate(text: str) -> int:
    from app.core.tokens import count_tokens
    return count_tokens(text)


def _hit(i: int, tokens: int, score: float | None = None) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=f"sop_demo_{i:02d}#3.{i % 9 + 1}", doc_id=f"sop_demo_{i:02d}",
        doc_type="sop", title=f"演示条款 {i}", category="物流履约",
        effective_date="2026-03-01", text=_big_text(tokens, i), token_count=tokens,
        score=score if score is not None else 0.99 - i * 0.01, rrf_score=0.05,
    )


def _long_history(turns: int = 10, tokens_each: int = 900,
                  last_two_tokens: int | None = None) -> list:
    """构造多轮历史；last_two_tokens 用于把最近 2 轮（掩码保护区）工具结果放大。"""
    history: list = []
    for t in range(1, turns + 1):
        history.append(HumanMessage(content=f"第 {t} 轮排查：延迟发货赔付申诉被驳回，帮我看看原因。"))
        tool_tokens = last_two_tokens if (last_two_tokens and t > turns - 2) else tokens_each
        history.append(ToolMessage(content=_big_text(tool_tokens, 100 + t), tool_call_id=f"call_{t}", name="search_rag"))
        history.append(AIMessage(content=f"第 {t} 轮结论：赔付比例按现行分级标准执行。"))
    return history


class TestDoDOverload:
    def test_30k_injection_keeps_within_budget(self):
        """强行塞入 30,000+ tokens 的检索切片与历史记录。"""
        rag_chunks = [_hit(i, 2000) for i in range(15)]  # ≈ 30k tokens
        history = _long_history(turns=10, tokens_each=900)  # ≈ 9k+ tokens
        wikis = [WarmWikiItem(topic_id="sop_logistics_delay", title="延迟发货规则",
                              text=_big_text(300), date="2026-11-01")]

        assembler = ContextAssembler()
        messages, audit = assembler.assemble(
            system_prompt="你是云溯商城排障助手，回答必须带引用角标。",
            wiki_index="# Wiki_Index（共 1 词条）\n- sop_logistics_delay｜延迟发货规则",
            loaded_wikis=wikis,
            rag_chunks=rag_chunks,
            chat_history=history,
            current_query="买家超时 100 小时未发货，赔付比例是多少？",
        )

        total = count_messages_tokens(messages)
        assert total <= BUDGET, f"总 Token {total} 超出硬上限 {BUDGET}"
        assert audit.total_tokens == total
        assert audit.total_tokens <= audit.budget

    def test_xml_tags_balanced(self):
        rag_chunks = [_hit(i, 2000) for i in range(15)]
        history = _long_history()
        messages, _ = ContextAssembler().assemble(
            system_prompt="排障助手。",
            wiki_index="# Wiki_Index\n- sop_x｜演示",
            loaded_wikis=[WarmWikiItem(topic_id="sop_x", title="T", text=_big_text(400), date="2026-11-01")],
            rag_chunks=rag_chunks, chat_history=history,
            current_query="赔付比例？",
        )
        full = "\n".join(str(m.content) for m in messages)
        assert full.count("<wiki_knowledge>") == full.count("</wiki_knowledge>") == 1
        assert full.count("<retrieved_evidence") == full.count("</retrieved_evidence>")
        assert full.count("<wiki_index>") == full.count("</wiki_index>") == 1
        # 内容中的沙盒标签必须被中和，不得出现未闭合逃逸
        assert "＜retrieved_evidence" not in full or full.count("<retrieved_evidence") == full.count("</retrieved_evidence>")

    def test_audit_bill_precise(self):
        rag_chunks = [_hit(i, 2000) for i in range(15)]
        # 最近 2 轮工具结果放大到 5000 tokens（掩码保护区），迫使 History 层截断
        history = _long_history(turns=10, tokens_each=900, last_two_tokens=5000)
        messages, audit = ContextAssembler().assemble(
            system_prompt="排障助手。", wiki_index="# Wiki_Index\n- x｜y",
            loaded_wikis=[], rag_chunks=rag_chunks, chat_history=history,
            current_query="赔付比例是多少？",
        )
        bd = audit.layer_breakdown
        assert bd.hot > 0 and bd.cold > 0 and bd.history > 0
        assert bd.total == audit.total_tokens
        # 超载场景必须产生截断条目（cold 与 history 都应有）
        cold_drops = [t for t in audit.truncated_items if t.layer == "cold"]
        history_drops = [t for t in audit.truncated_items if t.layer == "history"]
        assert cold_drops and history_drops
        assert all(t.dropped_tokens > 0 for t in audit.truncated_items)
        assert audit.saved_by_masking > 0, "冗长工具轨迹应触发观测掩码并计入节省"
        assert audit.masked_tool_obs > 0

    def test_current_query_always_present_and_last(self):
        rag_chunks = [_hit(i, 2000) for i in range(15)]
        history = _long_history()
        messages, _ = ContextAssembler().assemble(
            system_prompt="排障助手。", wiki_index="# Wiki_Index\n- x｜y",
            loaded_wikis=[], rag_chunks=rag_chunks, chat_history=history,
            current_query="买家超时 100 小时未发货，赔付比例是多少？",
        )
        assert str(messages[-1].content) == "买家超时 100 小时未发货，赔付比例是多少？"
        assert messages[-1].type == "human"


class TestDynamicTransferAndLocking:
    def test_small_inputs_no_truncation_and_transfer(self):
        """素材很小时：零截断，Warm 剩余让渡给 Cold，全部内容完整保留。"""
        rag_chunks = [_hit(i, 300, score=0.9 - i * 0.01) for i in range(6)]
        wikis = [WarmWikiItem(topic_id=f"wiki_{i}", title=f"W{i}", text=_big_text(120), date="2026-11-01") for i in range(2)]
        messages, audit = ContextAssembler().assemble(
            system_prompt="排障助手。", wiki_index="# Wiki_Index\n- x｜y",
            loaded_wikis=wikis, rag_chunks=rag_chunks,
            chat_history=_long_history(turns=3, tokens_each=120),
            current_query="赔付比例？",
        )
        assert audit.truncated_items == []
        full = "\n".join(str(m.content) for m in messages)
        for h in rag_chunks:
            assert h.chunk_id in full, f"零截断场景下 {h.chunk_id} 不应丢失"
        assert audit.total_tokens <= BUDGET

    def test_hot_locked_but_over_limit_raises(self):
        assembler = ContextAssembler()
        with pytest.raises(ContextBudgetError):
            assembler.assemble(
                system_prompt=_big_text(2000),  # System 超过 Hot 锁定上限
                wiki_index=_big_text(2000),
                loaded_wikis=[], rag_chunks=[], chat_history=[],
                current_query="问题",
            )

    def test_cold_score_order_keeps_highest_scores(self):
        """Cold 按得分降序装配：保留的切片必须是得分前缀；发生截断时被丢的是低分项。"""
        rag_chunks = [_hit(i, 2200, score=0.99 - i * 0.1) for i in range(6)]
        messages, audit = ContextAssembler().assemble(
            system_prompt="排障助手。", wiki_index="# Wiki_Index\n- x｜y",
            loaded_wikis=[], rag_chunks=rag_chunks, chat_history=[],
            current_query="赔付比例？",
        )
        cold_content = next(m for m in messages if "<retrieved_evidence" in str(m.content))
        text = str(cold_content.content)
        assert "sop_demo_00" in text and "sop_demo_01" in text, "应保留得分最高的切片"
        kept_ids = [i for i in range(6) if f"sop_demo_{i:02d}" in text]
        assert kept_ids == sorted(kept_ids), "保留集合应为得分降序前缀"
        if audit.truncated_items:
            dropped_ids = [t.item_id for t in audit.truncated_items if t.layer == "cold"]
            assert all(i >= max(kept_ids) for i in
                       [int(d.split("_")[-1].split("#")[0]) for d in dropped_ids]), (
                f"被截断的应是最得分最低项：kept={kept_ids} dropped={dropped_ids}"
            )
        assert audit.total_tokens <= BUDGET

    def test_history_newest_kept_oldest_dropped(self):
        # Cold 层用大切片占满配额（避免空闲配额腾挪给 History），
        # 且最近 2 轮（掩码保护区）工具结果放大，迫使 History 按时间倒序截断
        rag_chunks = [_hit(i, 2000) for i in range(15)]
        history = _long_history(turns=10, tokens_each=900, last_two_tokens=5000)
        messages, audit = ContextAssembler().assemble(
            system_prompt="排障助手。", wiki_index="# Wiki_Index\n- x｜y",
            loaded_wikis=[], rag_chunks=rag_chunks, chat_history=history,
            current_query="赔付比例？",
        )
        kept = [m for m in messages if m.type in {"human", "ai", "tool"}]
        assert kept, "应保留部分历史"
        # 最新轮（第 8 轮）的内容必须在
        assert any("第 10 轮" in str(m.content) for m in kept)
        # 最早轮（第 1 轮）应被时间倒序截断丢弃
        assert not any("第 1 轮" in str(m.content) for m in kept)
        assert any(t.layer == "history" for t in audit.truncated_items)
