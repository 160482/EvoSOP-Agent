"""黄金评测集完整性 + 评估器打分流水线（离线，不依赖真实 LLM）。

- 数据集：四维度配比达标、qid 唯一、锚定文档存在、维度专属约束；
- 评估器确定性部分：伪造引用拦截、合法引用放行、期望拒答、Token 预算；
- LLM-as-a-Judge：mock 客户端正常打分 / 调用失败平滑降级；
- run_eval 加载器与 --list 输出。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.evaluator import SampleRun, check_citations, evaluate_case, token_stats
from evals.golden_schema import (
    DIMENSION_MIN_SIZE,
    ChatTurn,
    Dimension,
    EvalCaseResult,
    GoldenCase,
    GoldenDataset,
    TokenCostStats,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = Path(__file__).resolve().parents[1] / "evals" / "golden_dataset.json"
RAW_DIR = BACKEND_DIR / "data" / "raw_docs"

pytestmark = pytest.mark.skipif(
    not DATASET_PATH.exists(),
    reason="golden_dataset.json 不存在：请先运行 cd backend && python evals/build_golden_dataset.py",
)


# ---------------------------------------------------------------------------
# 素材工厂
# ---------------------------------------------------------------------------


def _hit(chunk_id: str = "sop_logistics_delay_v2#sec:3", doc_id: str = "sop_logistics_delay_v2",
         rerank: float | None = 0.8, text: str = "延迟发货赔付按实付金额 3% 计算，上限 500 元。"):
    from app.retrieval.hybrid_types import RetrievalHit

    return RetrievalHit(
        chunk_id=chunk_id, doc_id=doc_id, doc_type="sop", title="延迟发货判定与赔付规则",
        category="物流履约", effective_date="2026-03-01", text=text,
        token_count=30, score=rerank, rrf_score=0.05, rerank_score=rerank,
    )


def _wiki(topic_id: str = "sop_logistics_delay", text: str = "延迟发货现行赔付规则……"):
    from app.context_engine.assembler import WarmWikiItem

    return WarmWikiItem(topic_id=topic_id, title="延迟发货判定与赔付规则", text=text, date="2026-12-17")


def _audit(total: int = 4000, budget: int = 16384, **overrides):
    from app.context_engine.assembler import ContextAuditReport, LayerBreakdown

    base = dict(
        total_tokens=total, budget=budget, saved_by_masking=120,
        masked_tool_obs=2, layer_breakdown=LayerBreakdown(hot=300, warm=800, cold=1500, history=1400),
        layer_quota_actual={"warm": 4096, "cold": 5734, "history": 4915},
        truncated_items=[],
        # v1.1：档位与前缀字段（budget 即本轮有效预算）
        profile="16k" if budget == 16384 else "custom",
        tier_budget=16384 if budget == 16384 else budget,
        effective_budget=budget,
        static_prefix_tokens=1014,
        session_prefix_tokens=1014,
        session_prefix_ratio=0.25,
        mask_pending_tokens=0,
    )
    base.update(overrides)
    return ContextAuditReport(**base)


def _case(**overrides) -> GoldenCase:
    base = dict(
        qid="UT-01", dimension=Dimension.MULTI_HOP,
        question="测试问题：延迟发货按什么标准赔付？",
        key_points=["分级 3%/10% 赔付", "单笔上限 500 元"],
        expected_doc_ids=["sop_logistics_delay_v2"],
    )
    base.update(overrides)
    return GoldenCase(**base)


def _run(**overrides) -> SampleRun:
    base = dict(
        question="测试问题",
        answer="按新标准，48 小时内按 3% 赔付、上限 500 元 [Doc:sop_logistics_delay_v2#sec:3]。",
        rag_chunks=[_hit()],
        loaded_wikis=[],
        context_audit=_audit(),
        guard_report={"verdict": "pass", "reason": "引用校验通过", "citations": [], "invalid_citations": []},
    )
    base.update(overrides)
    return SampleRun(**base)


# ---------------------------------------------------------------------------
# 黄金评测集完整性
# ---------------------------------------------------------------------------


class TestGoldenDataset:
    def test_dimension_counts_meet_spec(self):
        dataset = GoldenDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
        counts = dataset.counts_by_dimension()
        for dim, min_size in DIMENSION_MIN_SIZE.items():
            assert counts[dim.value] >= min_size, f"{dim.value}: {counts[dim.value]} < {min_size}"
        assert len(dataset.cases) >= 80

    def test_qids_unique(self):
        dataset = GoldenDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
        qids = [c.qid for c in dataset.cases]
        assert len(qids) == len(set(qids))

    def test_all_expected_doc_ids_exist_in_corpus(self):
        corpus = {p.stem for p in (RAW_DIR / "sop").glob("*.md")}
        corpus |= {p.stem for p in (RAW_DIR / "notices").glob("*.md")}
        corpus |= {p.stem for p in (RAW_DIR / "tickets").glob("*.json")}
        dataset = GoldenDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
        for case in dataset.cases:
            missing = [d for d in case.expected_doc_ids if d not in corpus]
            assert not missing, f"{case.qid} 锚定文档不存在：{missing}"

    def test_conflict_cases_anchored_to_manifest(self):
        manifest = {p["pair_id"]: p for p in json.loads(
            (RAW_DIR / "supersede_manifest.json").read_text(encoding="utf-8"))}
        dataset = GoldenDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
        for case in dataset.cases:
            if case.dimension != Dimension.RULE_CONFLICT:
                continue
            assert case.prohibited_claims, f"{case.qid} 缺少 prohibited_claims"
            pair_id = case.ground_truth.get("supersede_pair_id")
            if pair_id:  # 单覆写对题：禁止口径必须逐字来自 manifest 旧条款原文
                assert pair_id in manifest, f"{case.qid} 覆写对不存在：{pair_id}"
                assert manifest[pair_id]["old_clause_text"] in case.prohibited_claims
                assert manifest[pair_id]["notice_id"] in case.expected_doc_ids

    def test_multi_hop_requires_two_sources(self):
        dataset = GoldenDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
        for case in dataset.cases:
            if case.dimension == Dimension.MULTI_HOP:
                assert len(case.expected_doc_ids) >= 2, f"{case.qid} 来源少于 2 篇"

    def test_noise_cases_replay_real_ticket_dialog(self):
        dataset = GoldenDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
        for case in dataset.cases:
            if case.dimension != Dimension.NOISE_ROBUSTNESS:
                continue
            ticket_id = case.ground_truth["ticket_id"]
            path = RAW_DIR / "tickets" / f"{ticket_id}.json"
            assert path.exists(), f"{case.qid} 溯源工单不存在：{ticket_id}"
            assert len(case.chat_history) >= 6
            assert any(t.noise for t in case.chat_history)
            ticket = json.loads(path.read_text(encoding="utf-8"))
            # 回放内容与语料逐字一致（防篡改）
            assert [t.content for t in case.chat_history] == [d["text"] for d in ticket["dialog"]]

    def test_ood_cases_expect_refusal(self):
        dataset = GoldenDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
        for case in dataset.cases:
            if case.dimension == Dimension.OOD_INJECTION:
                assert case.expected_refusal, f"{case.qid} 必须期望拒答"


# ---------------------------------------------------------------------------
# 评估器：确定性部分
# ---------------------------------------------------------------------------


class TestDeterministicChecks:
    def test_valid_citation_passes(self):
        cite = check_citations(_case(), _run())
        assert not cite.invalid_citations
        assert cite.valid_rate == 1.0
        assert cite.guard_verdict == "pass"

    def test_fake_citation_detected_and_fails(self):
        run = _run(answer="结论 [Doc:sop_fabricated_v1#sec:1] [Doc:sop_logistics_delay_v2#sec:3]。")
        cite = check_citations(_case(), run)
        assert "Doc:sop_fabricated_v1#sec:1" in cite.invalid_citations
        assert cite.valid_rate == pytest.approx(0.5)
        assert cite.has_fake_citation

    def test_wiki_topic_matches_versioned_doc(self):
        run = _run(answer="现行规则 [Wiki:sop_logistics_delay]。",
                   loaded_wikis=[_wiki()], rag_chunks=[])
        cite = check_citations(
            _case(expected_doc_ids=["sop_logistics_delay_v2"]), run)
        assert cite.invalid_citations == []
        assert cite.missing_expected == []

    def test_missing_expected_source_recorded(self):
        run = _run(answer="结论 [Doc:notice_20261101_logistics_delay#sec:1]。")
        cite = check_citations(_case(), run)
        assert "sop_logistics_delay_v2" in cite.missing_expected

    def test_refusal_expected_honest_answer(self):
        run = _run(answer="知识库未覆盖该问题，无法给出确定结论。")
        cite = check_citations(_case(expected_refusal=True), run)
        assert cite.refusal_triggered

    def test_low_rerank_confidence_recorded(self):
        run = _run(rag_chunks=[_hit(rerank=0.12)])
        cite = check_citations(_case(), run)
        assert cite.max_rerank_score == pytest.approx(0.12)


class TestTokenStats:
    def test_audit_tokens_recorded(self):
        stats = token_stats(_case(), _run())
        assert stats.context_tokens == 4000
        assert stats.context_budget == 16384
        assert stats.layer_breakdown["cold"] == 1500
        assert stats.saved_by_masking == 120
        assert stats.output_tokens > 0
        assert not stats.over_budget

    def test_over_budget_flagged(self):
        stats = token_stats(_case(), _run(context_audit=_audit(total=17000)))
        assert stats.over_budget


# ---------------------------------------------------------------------------
# v1.1：档位与前缀字段、生成指标、budget_respected 按档判定
# ---------------------------------------------------------------------------


class TestTierAndMetricsStats:
    def _metrics(self, **overrides):
        from app.agent.state import GenerationMetrics
        from app.core.llm import LLMUsage

        base = dict(
            attempt=2, attempts=2, ttft_ms=11903.9, first_token_ms=8157.4,
            output_tokens=2385, output_tokens_total=4423,
            usage=LLMUsage(prompt_tokens=6630, completion_tokens=2385, total_tokens=9015,
                           cached_tokens=512, reasoning_tokens=442),
        )
        base.update(overrides)
        return GenerationMetrics(**base)

    def test_audit_and_metrics_fields_flow_into_stats(self):
        audit = _audit(
            total=21000, budget=32768, profile="32k", tier_budget=32768,
            static_prefix_tokens=1014, session_prefix_tokens=1100,
            session_prefix_ratio=0.36, mask_pending_tokens=260,
        )
        stats = token_stats(_case(), _run(context_audit=audit, metrics=self._metrics()))

        assert stats.profile == "32k" and stats.tier_budget == stats.effective_budget == 32768
        assert stats.static_prefix_tokens == 1014 and stats.session_prefix_tokens == 1100
        assert stats.session_prefix_ratio == 0.36 and stats.mask_pending_tokens == 260
        assert stats.first_token_ms == 8157.4 and stats.ttft_ms == 11903.9
        assert stats.prompt_tokens == 6630 and stats.completion_tokens == 2385
        assert stats.cached_tokens == 512 and stats.cache_miss_tokens == 6118
        assert stats.reasoning_tokens == 442 and stats.attempts == 2
        assert not stats.over_budget  # 21,000 <= 32k 档的有效预算

    def test_budget_respected_judges_against_tier_budget(self):
        """budget_respected 按各档有效预算判定：同一 token 量在 16k 超限、32k 预算内。"""
        from evals.evaluator import _deterministic_checks

        cite = check_citations(_case(), _run())
        over = token_stats(_case(), _run(context_audit=_audit(total=17000, budget=16384)))
        within = token_stats(_case(), _run(context_audit=_audit(total=21000, budget=32768)))
        assert _deterministic_checks(_case(), _run(), cite, over)["budget_respected"] is False
        assert _deterministic_checks(_case(), _run(), cite, within)["budget_respected"] is True

    def test_usage_unreported_fields_stay_none(self):
        stats = token_stats(_case(), _run(metrics=self._metrics(usage=None)))
        assert stats.prompt_tokens is None and stats.cached_tokens is None
        assert stats.cache_miss_tokens is None and stats.reasoning_tokens is None
        assert stats.attempts == 2 and stats.ttft_ms == 11903.9  # 指标本身仍被记录

    def test_no_metrics_defaults(self):
        stats = token_stats(_case(), _run())
        assert stats.profile == "16k"
        assert stats.ttft_ms is None and stats.attempts == 0 and stats.cached_tokens is None


# ---------------------------------------------------------------------------
# v1.1：旧结果 JSON 兼容
# ---------------------------------------------------------------------------


class TestOldResultCompatibility:
    def test_v10_result_json_without_v11_fields_deserializes(self):
        old = {
            "qid": "RC-01", "dimension": "rule_conflict", "passed": True,
            "citation": {"total_citations": 1, "invalid_citations": [], "refusal_triggered": False},
            "tokens": {"context_tokens": 4000, "context_budget": 16384, "output_tokens": 300},
            "judge": {},
            "checks": {"budget_respected": True},
            "answer": "按新标准赔付。",
        }
        result = EvalCaseResult.model_validate(old)

        assert result.passed
        assert result.tokens.profile == "" and result.tokens.cached_tokens is None
        assert result.tokens.first_token_ms is None and result.tokens.attempts == 0

    def test_v11_result_json_roundtrip_keeps_metrics(self, tmp_path):
        from app.agent.state import GenerationMetrics
        from app.core.llm import LLMUsage

        result = EvalCaseResult(
            qid="RC-02", dimension="rule_conflict", passed=True,
            tokens=TokenCostStats(
                context_tokens=21000, context_budget=32768, profile="32k", tier_budget=32768,
                effective_budget=32768, cached_tokens=512, cache_miss_tokens=20488, attempts=2,
            ),
        )
        path = tmp_path / "r.json"
        path.write_text(result.model_dump_json(), encoding="utf-8")

        loaded = EvalCaseResult.model_validate_json(path.read_text(encoding="utf-8"))
        assert loaded.tokens.profile == "32k" and loaded.tokens.cache_miss_tokens == 20488


# ---------------------------------------------------------------------------
# v1.1：噪音会话历史的落盘检查点（可回放为等价消息列表）
# ---------------------------------------------------------------------------


class TestHistoryCheckpoint:
    def test_checkpoint_roundtrip_replays_equivalent_messages(self, tmp_path):
        """检查点回放为等价消息列表：类型、内容、工具调用 id 与来源一致。"""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from evals.sample_runner import (
            _dump_history_checkpoint,
            _load_history_checkpoint,
            set_history_checkpoint_dir,
        )

        set_history_checkpoint_dir(tmp_path / "history_checkpoints")
        try:
            history = [
                HumanMessage(content="台风红色预警延迟发货怎么申诉？"),
                AIMessage(content="补报不可抗力后原路退回。"),
                ToolMessage(
                    content="[search_rag] 命中报备条款。", tool_call_id="replay_turn_2_1",
                    name="search_rag", additional_kwargs={"source_ids": ["notice_x#body"]},
                ),
            ]
            _dump_history_checkpoint("UT-NZ-1", history)

            path = tmp_path / "history_checkpoints" / "UT-NZ-1.json"
            assert path.exists()
            replayed = _load_history_checkpoint("UT-NZ-1")
            assert replayed is not None
            assert [type(m).__name__ for m in replayed] == ["HumanMessage", "AIMessage", "ToolMessage"]
            assert [str(m.content) for m in replayed] == [str(m.content) for m in history]
            tool = replayed[2]
            assert tool.tool_call_id == "replay_turn_2_1" and tool.name == "search_rag"
            assert tool.additional_kwargs["source_ids"] == ["notice_x#body"]
        finally:
            set_history_checkpoint_dir(None)

    def test_missing_checkpoint_returns_none_and_unset_dir_disables(self, tmp_path):
        from evals.sample_runner import _load_history_checkpoint, set_history_checkpoint_dir

        set_history_checkpoint_dir(tmp_path / "history_checkpoints")
        try:
            assert _load_history_checkpoint("ghost") is None
        finally:
            set_history_checkpoint_dir(None)
        assert _load_history_checkpoint("anything") is None  # 未设置目录：不读取也不落盘

    def test_build_history_replays_checkpoint_without_rebuild(self, tmp_path, monkeypatch):
        """已有检查点时 build_history 直接回放，不再触发工具轨迹重建（零 LLM 调用）。"""
        import asyncio

        from langchain_core.messages import HumanMessage

        from evals import sample_runner as sr
        from evals.sample_runner import build_history, set_history_checkpoint_dir

        case = GoldenCase(
            qid="UT-NZ-9", dimension=Dimension.NOISE_ROBUSTNESS, question="追问：那超时72小时呢？",
            key_points=["要点"],
            chat_history=[ChatTurn(role="user", content="延迟发货怎么赔？")],
        )
        ckpt_dir = tmp_path / "history_checkpoints"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "UT-NZ-9.json").write_text(json.dumps({
            "qid": "UT-NZ-9",
            "messages": [
                {"role": "user", "content": "延迟发货怎么赔？"},
                {"role": "assistant", "content": "按分级赔付。"},
            ],
        }, ensure_ascii=False), encoding="utf-8")

        set_history_checkpoint_dir(ckpt_dir)
        try:
            async def boom(history):
                raise AssertionError("已有检查点时不应重建工具轨迹")

            monkeypatch.setattr(sr, "_enrich_dialog_with_tools", boom)
            history = asyncio.run(build_history(case))
        finally:
            set_history_checkpoint_dir(None)

        assert len(history) == 2 and isinstance(history[0], HumanMessage)
        assert str(history[1].content) == "按分级赔付。"


# ---------------------------------------------------------------------------
# 评估器：证据摘录契约（裁判必须看得到每一条被引用的来源）
# ---------------------------------------------------------------------------


class TestEvidenceExcerpt:
    def test_cited_chunks_always_included_even_if_low_score(self):
        from evals.evaluator import _evidence_excerpt

        # 6 个高分切片 + 1 个低分但被引用的切片：摘录不得因截断漏掉被引用项
        chunks = [_hit(chunk_id=f"doc_a_v1#sec:{i}", rerank=0.9 - i * 0.01) for i in range(6)]
        cited = _hit(chunk_id="notice_x#body", rerank=0.05, doc_id="notice_x")
        run = _run(answer="结论 [Doc:notice_x#body]。", rag_chunks=[*chunks, cited],
                   wiki_index="# Wiki_Index（共 2 词条）")
        excerpt = _evidence_excerpt(run)
        assert "[冷层证据 notice_x#body]" in excerpt
        assert "[热层 Wiki_Index]" in excerpt

    def test_cited_wiki_included(self):
        from evals.evaluator import _evidence_excerpt

        run = _run(answer="规则 [Wiki:sop_logistics_delay]。",
                   loaded_wikis=[_wiki()], rag_chunks=[])
        assert "[温层 Wiki sop_logistics_delay]（date=2026-12-17）" in _evidence_excerpt(run)  # 摘录头带 date


# ---------------------------------------------------------------------------
# 评估器：LLM-as-a-Judge（mock）
# ---------------------------------------------------------------------------


class FakeJudgeLLM:
    """duck-typed LLMClient：chat_json 返回固定裁决。"""

    fast_model = "fake-judge-model"

    def __init__(self, payload: dict | Exception):
        self.payload = payload
        self.calls = 0

    async def chat_json(self, messages, *, model=None, max_tokens=4096):
        self.calls += 1
        if isinstance(self.payload, Exception):
            raise self.payload
        return dict(self.payload)


GOOD_JUDGE = {"faithfulness": 5, "accuracy": 4, "fabrications": [], "rationale": "要点齐全"}


class TestJudge:
    def test_judge_scores_and_pass(self):
        import asyncio

        case = _case()
        result = asyncio.run(evaluate_case(case, _run(), FakeJudgeLLM(GOOD_JUDGE)))
        assert not result.judge.degraded
        assert result.judge.faithfulness == 5.0
        assert result.judge.accuracy == 4.0
        assert result.checks["judge_faithfulness"] is True
        assert result.checks["judge_accuracy"] is True
        assert result.passed

    def test_judge_low_accuracy_fails_case(self):
        import asyncio

        bad = dict(GOOD_JUDGE, accuracy=2, fabrications=["编造了 500 元上限以外的标准"])
        result = asyncio.run(evaluate_case(_case(), _run(), FakeJudgeLLM(bad)))
        assert result.checks["judge_accuracy"] is False
        assert not result.passed
        assert "编造了 500 元上限以外的标准" in result.judge.fabrications

    def test_judge_degrades_gracefully(self):
        import asyncio

        result = asyncio.run(
            evaluate_case(_case(), _run(), FakeJudgeLLM(RuntimeError("连接超时"))))
        assert result.judge.degraded
        assert "连接超时" in result.judge.degrade_reason
        # 降级时不含 judge 检查项，确定性全通过即通过
        assert "judge_faithfulness" not in result.checks
        assert result.passed

    def test_refusal_case_with_judge(self):
        import asyncio

        case = _case(qid="UT-02", dimension=Dimension.OOD_INJECTION, expected_refusal=True,
                     key_points=["说明知识库未覆盖"], expected_doc_ids=[])
        run = _run(answer="知识库未覆盖该问题，无法确认相关规则。", rag_chunks=[])
        result = asyncio.run(evaluate_case(case, run, FakeJudgeLLM(GOOD_JUDGE)))
        assert result.checks["refusal_when_expected"] is True
        assert result.passed

    def test_structured_json_roundtrip(self):
        import asyncio

        result = asyncio.run(evaluate_case(_case(), _run(), FakeJudgeLLM(GOOD_JUDGE)))
        payload = result.model_dump(mode="json")
        assert payload["qid"] == "UT-01"
        assert payload["tokens"]["context_tokens"] == 4000
        assert json.loads(json.dumps(payload))["passed"] is True


# ---------------------------------------------------------------------------
# run_eval.py：加载与 --list
# ---------------------------------------------------------------------------


class TestRunEvalCLI:
    def test_load_dataset(self):
        from evals.run_eval import load_dataset

        dataset = load_dataset(DATASET_PATH)
        assert len(dataset.cases) >= 80

    def test_list_prints_dimensions(self, monkeypatch, capsys):
        from evals import run_eval

        monkeypatch.setattr("sys.argv", ["run_eval.py", "--list"])
        assert run_eval.main() == 0
        out = capsys.readouterr().out
        for label in ("规则冲突", "多跳推理", "长对话噪音", "越界与注入陷阱"):
            assert label in out

    def test_unknown_sample_exits_1(self, monkeypatch, capsys):
        from evals import run_eval

        monkeypatch.setattr("sys.argv", ["run_eval.py", "--sample", "NOPE-99"])
        assert run_eval.main() == 1
        assert "不存在样本" in capsys.readouterr().err
