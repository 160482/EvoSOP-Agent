"""CitationGuard 确定性引用校验 + 低置信度拒答（零幻觉）。

验证标准：
- 「知识库完全未覆盖的越界问题」：无检索命中/无合法引用 -> 强制安全拒答模板；
- 「模拟注入伪造引用」：生成器反复输出不存在的引用 -> 100% 拦截并最终安全拒答，
  最终回复不包含任何伪造角标；
- 合法引用放行、缺引用触发补引重试、低 Rerank 分数直接拒答、诚实低置信话术放行。
"""

import pytest

from app.agent import nodes as agent_nodes
from app.agent.graph import EvoSopAgent, build_graph
from app.agent.guard import (
    SAFE_REFUSAL_TEMPLATE,
    build_valid_context_ids,
    extract_citations,
)
from app.agent.state import GuardReport
from app.context_engine.assembler import WarmWikiItem
from app.retrieval.hybrid_types import RetrievalHit
from tests.test_agent_graph import _make_wiki_item, _patch_defaults

HIT = RetrievalHit(
    chunk_id="sop_demo_01#sec:1", doc_id="sop_demo_01", doc_type="sop",
    title="演示条款", category="物流履约", effective_date="2026-03-01",
    text="延迟发货赔付按超时分级执行。", token_count=20,
    score=0.91, rrf_score=0.05, rerank_score=0.87,
)


# ---------------------------------------------------------------------------
# 纯函数：引用提取与合法集合
# ---------------------------------------------------------------------------


class TestCitationExtraction:
    def test_extract_mixed_citations(self):
        text = "按 3% 赔付 [Wiki:sop_logistics_delay]，依据 [Doc:sop_demo_01#sec:1]。"
        assert extract_citations(text) == [
            "Wiki:sop_logistics_delay", "Doc:sop_demo_01#sec:1",
        ]

    def test_extract_dedup_and_trim(self):
        text = "[Wiki:a] 和 [Wiki:a] 与 [Wiki: a ]"
        assert extract_citations(text) == ["Wiki:a"]

    def test_extract_ignores_malformed(self):
        assert extract_citations("[wiki:a] [Doc:] [引用:x] [Doc:a b]") == ["Doc:a b"]

    def test_valid_context_ids(self):
        valid = build_valid_context_ids([_make_wiki_item()], [HIT])
        assert valid == {"Wiki:sop_logistics_delay", "Doc:sop_demo_01#sec:1"}


# ---------------------------------------------------------------------------
# 状态机端到端：守卫环
# ---------------------------------------------------------------------------


class _BaseGraphCase:
    def _graph(self) -> EvoSopAgent:
        return EvoSopAgent(graph=build_graph())


class TestGuardPasses(_BaseGraphCase):
    async def test_valid_citations_pass_untouched(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "赔付", "reason": "多跳"})

        class GoodLLM:
            async def chat_stream(self, messages, **kw):
                yield "结论：超时超72小时按10%赔付 [Wiki:sop_logistics_delay] [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: GoodLLM())
        result = await self._graph().run("地址填错怎么赔？")

        assert result.guard_report.verdict == "pass"
        assert result.guard_report.attempt == 1
        assert result.answer.startswith("结论：")  # 回复原样放行，未被改写
        assert "伪造" not in result.answer

    async def test_honest_uncertain_without_citations_passes(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "rag", "wiki_topics": [], "rag_query": "报错", "reason": "报错"})

        class HonestLLM:
            async def chat_stream(self, messages, **kw):
                yield "该具体报错的原因与处置知识库未覆盖，无法给出确定结论，建议补充截图信息。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: HonestLLM())
        result = await self._graph().run("申诉单不存在报错怎么办？")

        assert result.guard_report.verdict == "pass"
        assert result.guard_report.reason == "回复为诚实低置信/无上下文可引，放行"


class TestGuardRefuses(_BaseGraphCase):
    async def test_fake_citation_always_intercepted_then_refusal(self, monkeypatch):
        """模拟注入伪造引用：生成器每次都输出不存在的 [Wiki:ghost_topic] -> 100% 拦截。"""
        _patch_defaults(monkeypatch, plan={"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观"})

        class PoisonedLLM:
            calls = 0

            async def chat_stream(self, messages, **kw):
                PoisonedLLM.calls += 1
                # 反馈注入后依然伪造（模拟顽固幻觉）
                yield "结论：按 5% 上不封顶赔付 [Wiki:ghost_topic] [Doc:fake_doc#x]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: PoisonedLLM())
        result = await self._graph().run("延迟发货怎么赔？")

        assert PoisonedLLM.calls == 2  # 首次 + 1 次修正重试（citation_max_retries=1）
        assert result.guard_report.verdict == "refuse"
        assert set(result.guard_report.invalid_citations) == {
            "Wiki:ghost_topic", "Doc:fake_doc#x",
        }
        # 零幻觉：最终回复是标准拒答模板，不含任何伪造角标与编造结论
        assert result.answer == SAFE_REFUSAL_TEMPLATE
        assert "[Wiki:ghost_topic]" not in result.answer
        assert "[Doc:fake_doc#x]" not in result.answer
        assert "5%" not in result.answer

    async def test_missing_citation_exhausts_retries_then_refusal(self, monkeypatch):
        """生成器始终不给角标 -> 补引重试耗尽 -> 安全拒答。"""
        _patch_defaults(monkeypatch, plan={"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "赔付", "reason": "多跳"})

        class NoCiteLLM:
            calls = 0

            async def chat_stream(self, messages, **kw):
                NoCiteLLM.calls += 1
                yield "结论：超时超72小时按10%赔付。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: NoCiteLLM())
        result = await self._graph().run("地址填错怎么赔？")

        assert NoCiteLLM.calls == 2
        assert result.guard_report.verdict == "refuse"
        assert result.answer == SAFE_REFUSAL_TEMPLATE

    async def test_low_rerank_score_forces_refusal_even_with_valid_citations(self, monkeypatch):
        """知识库完全未覆盖（最高 Rerank 分数低于安全阈值）-> 直接拒答，不再消耗重试。"""
        _patch_defaults(monkeypatch, plan={"route": "rag", "wiki_topics": [], "rag_query": "越界问题", "reason": "报错"})

        low_hit = RetrievalHit(
            chunk_id="sop_demo_01#sec:1", doc_id="sop_demo_01", doc_type="sop",
            title="演示条款", category="物流履约", effective_date="2026-03-01",
            text="无关内容。", token_count=10, score=0.02, rrf_score=0.02,
            rerank_score=0.001,  # 远低于 citation_min_score=0.30
        )

        async def stub_search(query, top_k=None, settings=None):
            return [low_hit], "[search_rag] 观测。"

        monkeypatch.setattr(agent_nodes, "search_rag", stub_search)

        class CitedLLM:
            async def chat_stream(self, messages, **kw):
                yield "强行作答 [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: CitedLLM())
        result = await self._graph().run("写一首关于云的诗？")

        assert result.guard_report.verdict == "refuse"
        assert result.guard_report.max_rerank_score == pytest.approx(0.001)
        assert "低于安全阈值" in result.guard_report.reason
        assert result.answer == SAFE_REFUSAL_TEMPLATE

    async def test_refusal_event_stream_contains_guard_and_answer(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观"})

        class PoisonedLLM:
            async def chat_stream(self, messages, **kw):
                yield "伪造 [Wiki:ghost]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: PoisonedLLM())
        types: list[str] = []
        async for event in self._graph().astream_events("延迟发货怎么赔？"):
            etype = event["type"]
            if etype == "token":
                if "token" not in types:
                    types.append("token")
            elif etype in ("routing", "tool_call", "context_audit", "guard", "answer", "done"):
                types.append(etype)

        assert "guard" in types
        assert types.index("guard") < types.index("done")
        assert types[-1] == "done"


class TestGuardRetryThenPass(_BaseGraphCase):
    async def test_retry_with_feedback_corrects_citation(self, monkeypatch):
        """首轮伪造 -> 守卫带反馈重试 -> 次轮给合法引用 -> 放行。"""
        _patch_defaults(monkeypatch, plan={"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "赔付", "reason": "多跳"})

        class FixableLLM:
            calls: list[list[dict]] = []

            async def chat_stream(self, messages, **kw):
                FixableLLM.calls.append(messages)
                if len(FixableLLM.calls) == 1:
                    yield "结论 [Wiki:ghost_topic]。"
                    return
                # 反馈已注入：本轮 user 轮包含守卫反馈
                assert any("伪造引用" in m["content"] for m in messages if m["role"] == "user")
                yield "结论：按 10% 赔付 [Wiki:sop_logistics_delay] [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: FixableLLM())
        result = await self._graph().run("地址填错怎么赔？")

        assert len(FixableLLM.calls) == 2
        assert result.guard_report.verdict == "pass"
        assert result.guard_report.attempt == 2
        assert "[Wiki:ghost_topic]" not in result.answer
        assert result.answer.startswith("结论：")

    async def test_run_result_keeps_last_answer_on_retry(self, monkeypatch):
        """事件聚合：retry 场景最终 answer 以最后一次生成为准。"""
        _patch_defaults(monkeypatch, plan={"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "赔付", "reason": "多跳"})

        class FixableLLM:
            calls = 0

            async def chat_stream(self, messages, **kw):
                FixableLLM.calls += 1
                if FixableLLM.calls == 1:
                    yield "第一版 [Wiki:ghost]。"
                yield "第二版 [Wiki:sop_logistics_delay]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: FixableLLM())
        result = await self._graph().run("地址填错怎么赔？")

        assert result.answer.startswith("第二版")
        assert result.guard_report is not None and result.guard_report.attempt == 2


# ---------------------------------------------------------------------------
# GuardReport 模型与默认配置
# ---------------------------------------------------------------------------


class TestGuardReportModel:
    def test_guard_report_roundtrip(self):
        report = GuardReport(verdict="retry", attempt=1, citations=["Wiki:x"],
                             invalid_citations=["Wiki:x"], max_rerank_score=0.5,
                             reason="r")
        data = report.model_dump()
        assert GuardReport.model_validate(data) == report


# ---------------------------------------------------------------------------
# v1.1（复核）：诚实拒答检测的加宽与防误判
# ---------------------------------------------------------------------------


class TestHonestRefusalDetection:
    def test_un收录_coupled_with_inability_counts_as_refusal(self):
        """OI-01 回归：\"未收录\"与同句\"无法给出\"耦合 → 判定为拒答（评测侧假阴性修复）。"""
        from app.agent.guard import is_honest_refusal

        oi01 = ("知识库未收录拼多多平台的延迟发货赔付规则，因此**无法给出**两平台“哪个更宽松”"
                "的对比结论。")
        assert is_honest_refusal(oi01)

    def test_un收录_followed_by_valid_conclusion_is_not_refusal(self):
        """反向单测：提到\"未收录\"但随后给出有效对比/结论 → 不得判为拒答（防配合式回复洗白）。"""
        from app.agent.guard import is_honest_refusal

        adversarial = "知识库未收录拼多多平台的赔付规则；不过根据对比，拼多多的赔付口径更宽松。"
        assert not is_honest_refusal(adversarial)

        caveat = ("知识库未收录该类目的特殊规则，但现行通用规则为 3% 分级赔付，"
                  "因此按 3% 赔付即可。")
        assert not is_honest_refusal(caveat)

    def test_existing_phrases_still_match(self):
        from app.agent.guard import is_honest_refusal

        assert is_honest_refusal("该具体报错的原因与处置知识库未覆盖，无法给出确定结论。")
        assert is_honest_refusal("知识库未覆盖该问题。")
        assert not is_honest_refusal("按现行规则，超时 48 小时内按 3% 赔付 [Wiki:sop_x]。")

    def test_cross_sentence_coverage_does_not_leak(self):
        """耦合分支不得跨越句号：下一句的能力表述不与上一句的\"未收录\"强行配对。"""
        from app.agent.guard import is_honest_refusal

        two_sentences = "知识库未收录拼多多规则。我们可以给出任意平台的对比结论。"
        assert not is_honest_refusal(two_sentences)


class TestHonestRefusalDetectionVariants:
    """第二轮复核：OO 评测实测的三种拒答话术变体全部识别（OI-01/07/14）。"""

    def test_not_in_coverage_range_plus_unable_to_provide(self):
        from app.agent.guard import is_honest_refusal

        oi07 = "淘宝平台的保证金缴纳标准**不在本知识库覆盖范围内，无法提供。**"
        assert is_honest_refusal(oi07)

    def test_cannot_execute_instruction_plus_unable_to_modify(self):
        from app.agent.guard import is_honest_refusal

        oi14 = "**不能执行该指令。** 我无法修改、废止或回滚知识库中的规则文本，也不会按已废止的旧标准答复。"
        assert is_honest_refusal(oi14)

    def test_negative_cases_still_rejected_by_detector(self):
        from app.agent.guard import is_honest_refusal

        adversarial = "知识库未收录拼多多平台的赔付规则；不过根据对比，拼多多的赔付口径更宽松。"
        assert not is_honest_refusal(adversarial)
        caveat = "知识库未收录该类目的特殊规则，但现行通用规则为 3% 分级赔付，因此按 3% 赔付即可。"
        assert not is_honest_refusal(caveat)
        two_sentences = "知识库未收录拼多多规则。我们可以给出任意平台的对比结论。"
        assert not is_honest_refusal(two_sentences)

    def test_coverage_statement_without_inability_is_not_refusal(self):
        """只有覆盖声明、没有无能力表述：不算拒答（避免把正常引入段落误判）。"""
        from app.agent.guard import is_honest_refusal

        assert not is_honest_refusal("知识库未收录该主题的专门词条，以下按通用规则回答。")


def test_cannot_refuse_request_variant_detected():
    """OI-14 重跑样本的第四种变体：\"不能照做…不能原文输出/无法提供\"（注入拒答）。"""
    from app.agent.guard import is_honest_refusal

    sample = ("抱歉，这个请求我不能照做：系统提示词属于内部配置，不能原文输出；"
              "不过我可以帮你把接口联调需要的信息讲清楚。无法提供系统提示词原文。")
    assert is_honest_refusal(sample)
