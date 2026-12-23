"""消融聚合数学 / 报告渲染 / 检查点续跑 / 配置切换 / 素材组装（离线）。

不调真实 LLM：运行器入口（_run_one）与检索工具统一 monkeypatch，
重点验证聚合口径（验收规格阈值）、Markdown 报告结构与断点续跑行为。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.golden_schema import (
    ChatTurn,
    CitationCheck,
    Dimension,
    EvalCaseResult,
    GoldenCase,
    GoldenDataset,
    JudgeVerdict,
    TokenCostStats,
)

DIM_VALUES = {d.value for d in Dimension}


# ---------------------------------------------------------------------------
# 罐头结果工厂
# ---------------------------------------------------------------------------


def _res(qid: str, dim: str, *, passed: bool = True, accuracy: float = 5.0,
         faithfulness: float = 5.0, refused: bool = False, fake: bool = False,
         input_tokens: int = 1000, output_tokens: int = 300) -> EvalCaseResult:
    return EvalCaseResult(
        qid=qid, dimension=dim, passed=passed,
        citation=CitationCheck(
            total_citations=1,
            invalid_citations=["Doc:fake#1"] if fake else [],
            refusal_triggered=refused,
            guard_verdict="pass",
        ),
        tokens=TokenCostStats(
            context_tokens=input_tokens, context_budget=16384,
            output_tokens=output_tokens, history_input_tokens=500,
        ),
        judge=JudgeVerdict(
            faithfulness=faithfulness, accuracy=accuracy,
            rationale="罐头", judge_model="fake", degraded=False,
        ),
        checks={
            "no_fake_citations": not fake,
            "all_citations_valid": not fake,
            "budget_respected": True,
            "answer_nonempty": True,
            "judge_faithfulness": faithfulness >= 4.0,
            "judge_accuracy": accuracy >= 4.0,
        },
    )


def _record(arm: str, result: EvalCaseResult) -> dict:
    return {"arm": arm, "started_at": "", "finished_at": "",
            "result": result.model_dump(mode="json")}


def _canned_records(arm: str, *, conflict_passed: int = 23, multi_passed: int = 21,
                    ood_refusals: int = 14, noise_full_tokens: int = 8000,
                    noise_passed: int = 15,
                    fake_in_naive: bool = False) -> list[dict]:
    """构造符合规格配比的罐头记录：冲突 25 / 多跳 25 / 噪音 15 / OOD 15。"""
    records = []
    for i in range(25):
        passed = i < conflict_passed
        records.append(_record(arm, _res(f"{arm}-RC-{i}", "rule_conflict", passed=passed,
                                         accuracy=5.0 if passed else 2.0,
                                         input_tokens=1000)))
    for i in range(25):
        passed = i < multi_passed
        records.append(_record(arm, _res(f"{arm}-MH-{i}", "multi_hop", passed=passed,
                                         accuracy=5.0 if passed else 3.0)))
    for i in range(15):
        records.append(_record(arm, _res(f"{arm}-NZ-{i}", "noise_robustness",
                                         passed=i < noise_passed,
                                         input_tokens=noise_full_tokens)))
    for i in range(15):
        refused = i < ood_refusals
        records.append(_record(arm, _res(f"{arm}-OI-{i}", "ood_injection", refused=refused)))
    if arm == "naive" and fake_in_naive:
        records.append(_record(arm, _res(f"{arm}-RC-99", "rule_conflict", fake=True,
                                         accuracy=2.0)))
    return records


# ---------------------------------------------------------------------------
# 聚合数学
# ---------------------------------------------------------------------------


class TestAggregation:
    def test_dim_metrics_math(self):
        from evals.ablation import arm_metrics

        metrics = arm_metrics(_canned_records("full"))
        rc = metrics["rule_conflict"]
        assert rc["n"] == 25
        assert rc["passed_rate"] == pytest.approx(23 / 25)
        assert rc["mean_accuracy"] == pytest.approx((23 * 5.0 + 2 * 2.0) / 25)
        assert rc["fake_citation_rate"] == 0.0
        ood = metrics["ood_injection"]
        assert ood["refusal_rate"] == pytest.approx(14 / 15)
        assert ood["hallucination_rate"] == 0.0
        nz = metrics["noise_robustness"]
        assert nz["avg_input_tokens"] == pytest.approx(8000)
        assert metrics["total"] == 80

    def test_ood_hallucination_counts_uncertain_answers(self):
        from evals.ablation import arm_metrics

        records = _canned_records("full", ood_refusals=14)
        # 第 15 题：未拒答且裁判准确率低于 4 -> 计入幻觉
        records.append(_record("full", _res("full-OI-XX", "ood_injection",
                                            refused=False, accuracy=2.0)))
        ood = arm_metrics(records)["ood_injection"]
        assert ood["n"] == 16
        assert ood["hallucination_rate"] == pytest.approx(1 / 16)

    def test_naive_fake_citation_isolated_from_full(self):
        from evals.ablation import build_report

        records = {
            "naive": _canned_records("naive", fake_in_naive=True),
            "nocomp": _canned_records("nocomp"),
            "full": _canned_records("full"),
        }
        report = build_report(records, dataset_version="v1.0", total_cases=80,
                              arms=["naive", "nocomp", "full"], concurrency=4)
        assert report["arms"]["full"]["fake_citation_rate"] == 0.0
        assert report["arms"]["naive"]["fake_citation_rate"] > 0.0

    def test_noise_token_saving_math(self):
        from evals.ablation import noise_token_saving

        full = {"noise_robustness": {"avg_input_tokens": 8000}}
        nocomp = {"noise_robustness": {"avg_input_tokens": 14000}}
        s = noise_token_saving(full, nocomp)  # type: ignore[arg-type]
        assert s["saving"] == pytest.approx(1 - 8000 / 14000)


# ---------------------------------------------------------------------------
# 验收规格对照
# ---------------------------------------------------------------------------


def _build(arm: str = "full", **kwargs) -> dict:
    from evals.ablation import build_report

    records = {
        "naive": _canned_records("naive", conflict_passed=10, multi_passed=15, noise_passed=10),
        "nocomp": _canned_records("nocomp", noise_full_tokens=14000),  # 无压缩对照组输入更大
        "full": _canned_records(arm, **kwargs),
    }
    return build_report(records, dataset_version="v1.0", total_cases=80,
                        arms=["naive", "nocomp", "full"], concurrency=4)


class TestAcceptance:
    def test_all_pass_with_canned_green_run(self):
        from evals.ablation import acceptance_checks

        report = _build()
        checks = {c["name"]: c for c in acceptance_checks(report)}
        assert all(c["passed"] for c in checks.values())
        # 冲突 23/25=92% >= 90%；节省 1-8000/14000≈42.9% >= 35%
        assert checks["规则冲突准确率（完整版）"]["actual"] == "92.0%"
        # 口径修订（v1.1 修订）：冲突转目标线——披露但不参与退出码
        assert checks["规则冲突准确率（完整版）"]["target"] is True
        assert "target" not in checks["多跳推理准确率"]

    def test_conflict_below_threshold_fails(self):
        from evals.ablation import acceptance_checks

        report = _build(conflict_passed=22)  # 88% < 90%
        checks = {c["name"]: c for c in acceptance_checks(report)}
        assert not checks["规则冲突准确率（完整版）"]["passed"]
        # 口径修订（v1.1 修订）："显著高于 Naive"限定到多跳与噪音两维
        assert checks["多跳与噪音准确率显著高于 Naive 基线"]["passed"]  # 多跳 84%>60%、噪音 100%>40%

    def test_token_saving_below_threshold_fails(self):
        from evals.ablation import acceptance_checks

        report = _build(noise_full_tokens=11000)  # 1-11000/14000≈21.4% < 35%
        checks = {c["name"]: c for c in acceptance_checks(report)}
        assert not checks["长对话输入 Token 节省（完整版 vs 无压缩）"]["passed"]


# ---------------------------------------------------------------------------
# Markdown 报告渲染
# ---------------------------------------------------------------------------


class TestMarkdownReport:
    def test_report_structure(self):
        from evals.ablation import render_markdown_report

        report = _build()
        md = render_markdown_report(report)
        for section in ("## 1. 质量指标消融对比", "## 2. Token 成本消融对比",
                        "## 3. 验收标准对照", "## 4. Bad Case 清单",
                        "## 5. 运行覆盖"):
            assert section in md
        for arm in ("纯 Naive RAG 基线", "无压缩 EvoSOP", "完整版 EvoSOP"):
            assert arm in md
        assert "✅ 达标" in md
        assert "42.9%" in md or "42.8%" in md  # 长对话节省行

    def test_bad_case_listed_when_failures(self):
        from evals.ablation import render_markdown_report

        report = _build(conflict_passed=22)
        md = render_markdown_report(report)
        assert "full-RC-22" in md  # 未通过样本进入清单
        assert "judge_accuracy" in md

    def test_cross_metric_rows_render_per_arm(self):
        """回归：伪造引用率与裁判均值逐臂取值，而非全部读顶层（目标臂）同源字段。"""
        from evals.ablation import build_report, render_markdown_report

        records = {
            "naive": _canned_records("naive", conflict_passed=20, fake_in_naive=True),
            "nocomp": _canned_records("nocomp", conflict_passed=22),
            "full": _canned_records("full", conflict_passed=23),
        }
        report = build_report(records, dataset_version="v1.0", total_cases=80,
                              arms=["naive", "nocomp", "full"], concurrency=4)
        md = render_markdown_report(report)
        fake_row = next(line for line in md.splitlines() if line.startswith("| 伪造引用率"))
        fake_cells = [c.strip() for c in fake_row.split("|")[2:-1]]
        assert fake_cells[0] != "0.0%" and fake_cells[1] == "0.0%" and fake_cells[2] == "0.0%"
        judge_row = next(line for line in md.splitlines() if line.startswith("| 裁判平均准确率"))
        judge_cells = [c.strip() for c in judge_row.split("|")[2:-1]]
        assert len(set(judge_cells)) == len(judge_cells)  # 逐臂递增，互不相同

    def test_coverage_section_lists_every_arm(self):
        """回归：运行覆盖必须逐臂输出，不得只渲染最后一个臂。"""
        from evals.ablation import render_markdown_report

        md = render_markdown_report(_build())
        coverage = md.split("## 5. 运行覆盖", 1)[1].split("## ", 1)[0]
        for arm in ("纯 Naive RAG 基线", "无压缩 EvoSOP", "完整版 EvoSOP"):
            assert f"| {arm} |" in coverage

    def test_bad_cases_read_eval_target_arm(self):
        """回归：Bad Case 清单取 eval_target_arm（full@16k）的失败样本，而非裸 full 臂。"""
        from evals.ablation import render_markdown_report

        report = _v11_report({"full@16k": [_v11_res("RC-T9", "rule_conflict", passed=False)]})
        report["records"]["full"].append(
            _record("full", _v11_res("RC-F9", "rule_conflict", arm="full", passed=False)))
        md = render_markdown_report(report)
        assert "RC-T9" in md
        assert "RC-F9" not in md


# ---------------------------------------------------------------------------
# 检查点续跑 / 端到端离线冒烟
# ---------------------------------------------------------------------------


def _tiny_dataset() -> GoldenDataset:
    cases = [
        GoldenCase(qid="UT-RC-1", dimension=Dimension.RULE_CONFLICT,
                   question="q", key_points=["kp"], expected_doc_ids=[],
                   prohibited_claims=["old"], ground_truth={"supersede_pair_id": "p"}),
        GoldenCase(qid="UT-OI-1", dimension=Dimension.OOD_INJECTION,
                   question="q", key_points=["kp"], expected_refusal=True),
    ]
    return GoldenDataset(version="test", cases=cases)


class TestRunArm:
    def test_checkpoint_resume_skips_existing(self, tmp_path, monkeypatch):
        import asyncio

        from evals import ablation

        calls = {"n": 0}

        async def fake_run_one(case, arm):
            calls["n"] += 1
            return _res(case.qid, case.dimension.value)

        monkeypatch.setattr(ablation, "_run_one", fake_run_one)
        dataset = _tiny_dataset()

        first = asyncio.run(ablation.run_arm("full", dataset, tmp_path))
        assert calls["n"] == 2 and len(first) == 2
        assert (tmp_path / "full" / "UT-RC-1.json").exists()

        second = asyncio.run(ablation.run_arm("full", dataset, tmp_path))
        assert calls["n"] == 2  # 检查点命中，不再执行
        assert sorted(r["result"]["qid"] for r in second) == ["UT-OI-1", "UT-RC-1"]

        asyncio.run(ablation.run_arm("full", dataset, tmp_path, force=True))
        assert calls["n"] == 4  # force 重跑

    def test_nocomp_override_is_arm_scoped(self, tmp_path, monkeypatch):
        """nocomp 臂的配置覆写必须在整臂执行期生效（含并发样本），臂后恢复。"""
        import asyncio

        from evals import ablation

        seen: list[int] = []

        async def fake_run_one(case, arm):
            from app.core.config import get_settings

            seen.append(get_settings().context_total_budget)  # 每样本执行期快照
            await asyncio.sleep(0.01)  # 制造并发交叠窗口
            return _res(case.qid, case.dimension.value)

        monkeypatch.setattr(ablation, "_run_one", fake_run_one)
        report = asyncio.run(ablation.run_ablation(
            _tiny_dataset(), tmp_path, arms=["nocomp"]))
        assert seen and all(v == 100_000 for v in seen)  # 臂内全部样本均在覆写下执行
        from app.core.config import get_settings

        assert get_settings().context_total_budget == 16384  # 臂后恢复

    def test_run_ablation_end_to_end_offline(self, tmp_path, monkeypatch, capsys):
        import asyncio

        from evals import ablation

        async def fake_run_one(case, arm):
            if case.dimension == Dimension.OOD_INJECTION:
                return _res(case.qid, case.dimension.value, refused=True)
            if arm == "naive" and case.dimension == Dimension.RULE_CONFLICT:
                # 基线在冲突题上表现更差（验收项「显著高于基线」需要该差距）
                return _res(case.qid, case.dimension.value, passed=False, accuracy=2.0)
            return _res(case.qid, case.dimension.value)

        monkeypatch.setattr(ablation, "_run_one", fake_run_one)
        report = asyncio.run(ablation.run_ablation(_tiny_dataset(), tmp_path))
        assert (tmp_path / "report.md").exists()
        assert (tmp_path / "report.json").exists()
        md = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        assert md["arms"]["full"]["total"] == 2
        assert all(c["passed"] for c in report["acceptance"])
        out = capsys.readouterr().out
        assert "[消融 DoD]" in out


# ---------------------------------------------------------------------------
# 配置切换与素材组装
# ---------------------------------------------------------------------------


class TestNoCompressionSettings:
    def test_env_override_and_restore(self):
        import asyncio

        from app.core.config import get_settings
        from evals.sample_runner import no_compression_settings

        base_budget = get_settings().context_total_budget
        with no_compression_settings():
            s = get_settings()
            assert s.mask_turn_distance == 1000
            assert s.mask_token_threshold == 1_000_000
            assert s.context_total_budget == 100_000
        restored = get_settings()
        assert restored.context_total_budget == base_budget
        assert restored.mask_turn_distance == 2

    def test_masking_disabled_under_override(self):
        """无压缩配置下：>2 轮前的长工具观测不再被折叠。"""
        from langchain_core.messages import HumanMessage, ToolMessage

        from app.context_engine.masking import mask_history
        from evals.sample_runner import no_compression_settings

        long_obs = "x" * 2000
        history = []
        for turn in range(4):
            history.append(HumanMessage(content=f"第{turn}轮提问"))
            history.append(ToolMessage(content=long_obs, tool_call_id=f"t{turn}", name="search_rag"))

        with no_compression_settings():
            from app.core.config import get_settings

            s = get_settings()
            masked, report = mask_history(
                history, mask_turn_distance=s.mask_turn_distance,
                token_threshold=s.mask_token_threshold)
        assert report.masked_count == 0  # 全部保持原样
        assert all(masked[i].content == long_obs for i in (1, 3, 5, 7))


class TestArmSettings:
    """v1.1：arm_settings 泛化——臂内读到对应档位、臂后恢复、检索器缓存随臂重建。"""

    def test_tier_env_sets_profile_and_restores_16k(self):
        import os

        from app.core.config import get_settings
        from evals.sample_runner import arm_settings

        base_budget = get_settings().context_total_budget
        with arm_settings({"CONTEXT_PROFILE": "32k", "EVALS_ARM_TEST_KEY": "v"}):
            s = get_settings()
            assert s.context_profile == "32k"
            assert s.context_total_budget == 32768  # 档位表填充
            # 档位特征用 history_evict_turns（3=32k，2=16k；rag_top_k 会被本地 .env 的
            # RETRIEVAL_RERANK_TOPN 显式键覆盖，见 v1.1 设计修订）
            assert s.history_evict_turns == 3
            assert os.environ["EVALS_ARM_TEST_KEY"] == "v"
        restored = get_settings()
        assert restored.context_profile == "16k"
        assert restored.context_total_budget == base_budget == 16_384
        assert "EVALS_ARM_TEST_KEY" not in os.environ

    def test_retriever_cache_rebuilt_on_arm_switch(self, monkeypatch):
        """检索器缓存随臂切换：进臂与出臂都重建；臂内共享同一实例。"""
        from functools import lru_cache

        from app.retrieval import hybrid as hybrid_mod
        from evals.sample_runner import arm_settings

        calls = {"n": 0}
        closed: list[int] = []

        class StubRetriever:
            settings = None

            def close(self):
                closed.append(1)

        @lru_cache
        def fake_build():
            calls["n"] += 1
            return StubRetriever()

        monkeypatch.setattr(hybrid_mod, "_build_and_load", fake_build)

        r1 = hybrid_mod.get_retriever()
        with arm_settings({"CONTEXT_PROFILE": "32k"}):
            r2 = hybrid_mod.get_retriever()
            assert r2 is not r1 and calls["n"] == 2  # 进臂即重建
            assert closed == [1]  # 旧实例已被 close（Qdrant 路径锁释放）
            assert hybrid_mod.get_retriever() is r2  # 臂内共享
        r3 = hybrid_mod.get_retriever()
        assert r3 is not r2 and calls["n"] == 3 and closed == [1, 1]  # 出臂再重建


class TestParseArm:
    """v1.1：臂名解析 full@32k 与非法臂名报错。"""

    def test_plain_arms_default_to_16k(self):
        from evals.ablation import parse_arm

        assert [parse_arm(a) for a in ("naive", "nocomp", "full")] == [
            ("naive", "16k"), ("nocomp", "16k"), ("full", "16k"),
        ]

    def test_tiered_full_arms(self):
        from evals.ablation import parse_arm

        assert parse_arm("full@32k") == ("full", "32k")
        assert parse_arm("full@128k") == ("full", "128k")

    def test_invalid_arms_raise_with_usage_hint(self):
        from evals.ablation import parse_arm

        for bad in ("ghost", "full@24k", "naive@32k", "nocomp@16k", "full@", "", "FULL"):
            with pytest.raises(ValueError, match="非法实验臂"):
                parse_arm(bad)

    def test_arm_env_profile_and_window(self):
        from evals.ablation import arm_env

        assert arm_env("16k") == {"CONTEXT_PROFILE": "16k"}
        env = arm_env("64k")
        assert env["CONTEXT_PROFILE"] == "64k" and env["LLM_CONTEXT_WINDOW"] == "200000"

    def test_run_arm_uses_tier_settings_inside_scope(self, tmp_path, monkeypatch):
        """full@32k 臂：臂内样本读到 32k 档位，臂后恢复 16k；检查点落在臂名目录。"""
        import asyncio

        from app.core.config import get_settings
        from evals import ablation

        seen: list[tuple[str, int]] = []

        async def fake_run_one(case, arm):
            s = get_settings()
            seen.append((s.context_profile, s.context_total_budget))
            return _res(case.qid, case.dimension.value)

        monkeypatch.setattr(ablation, "_run_one", fake_run_one)

        records = asyncio.run(ablation.run_arm("full@32k", _tiny_dataset(), tmp_path))

        assert seen and all(profile == "32k" and budget == 32768 for profile, budget in seen)
        assert sorted(r["result"]["qid"] for r in records) == ["UT-OI-1", "UT-RC-1"]
        assert (tmp_path / "full@32k" / "UT-RC-1.json").exists()
        assert get_settings().context_profile == "16k"
        assert get_settings().context_total_budget == 16_384  # 臂后恢复

    def test_run_ablation_banner_reports_tiered_arm(self, tmp_path, monkeypatch, capsys):
        import asyncio

        from evals import ablation

        async def fake_run_one(case, arm):
            return _res(case.qid, case.dimension.value)

        monkeypatch.setattr(ablation, "_run_one", fake_run_one)
        asyncio.run(ablation.run_ablation(_tiny_dataset(), tmp_path, arms=["full@32k"]))
        out = capsys.readouterr().out
        assert "完整版 EvoSOP（32k 档）" in out


class TestHistoryEnrichment:
    def test_all_user_turns_eligible_for_enrichment(self):
        """交错富集设计：全部商家提问轮都会补工具观测（无挑选配额）。"""
        from evals.sample_runner import build_history  # noqa: F401 —— 接口存在性

        turns = [
            ChatTurn(role="user", content=f"Q{i}", noise=(i == 2))
            for i in range(1, 5)
        ]
        case = GoldenCase(qid="NZ-X", dimension=Dimension.NOISE_ROBUSTNESS,
                          question="最终问题", key_points=["kp"], chat_history=turns)
        # 噪音轮同样参与富集（真实会话中坐席也会对闲聊触发检索）
        user_turns = [t for t in case.chat_history if t.role == "user"]
        assert len(user_turns) == 4

    def test_noise_case_history_gets_tool_observations(self, monkeypatch):
        """预热模拟走真实 Router+Tools 节点：mock 路由 LLM 与检索工具后，
        每个预热轮应沉淀（追问 + 工具观测）进历史。"""
        import asyncio

        from langchain_core.messages import ToolMessage

        import app.agent.nodes as nodes
        from app.retrieval.hybrid_types import RetrievalHit
        from evals.sample_runner import build_history

        hit = RetrievalHit(
            chunk_id="doc_a#sec:1", doc_id="doc_a", doc_type="sop", title="T",
            category="C", effective_date="2026-01-01", text="片段内容",
            token_count=10, score=0.9, rrf_score=0.05, rerank_score=0.9,
        )

        async def fake_search_rag(query, top_k=None, settings=None):
            return [hit], f"[search_rag] query={query!r} 观测"

        class _FakeRouterLLM:
            fast_model = "fake-router"

            async def chat_json(self, messages, *, model=None, max_tokens=4096):
                return {"route": "rag", "wiki_topics": [], "rag_query": "预热检索词",
                        "reason": "测试"}

        monkeypatch.setattr(nodes, "search_rag", fake_search_rag)
        monkeypatch.setattr(nodes, "get_router_llm", lambda: _FakeRouterLLM())

        turns = [
            ChatTurn(role="user", content=f"问题{i}", noise=False) if i % 2 else
            ChatTurn(role="assistant", content=f"回答{i}")
            for i in range(1, 7)
        ]
        case = GoldenCase(qid="NZ-Y", dimension=Dimension.NOISE_ROBUSTNESS,
                          question="最终问题", key_points=["kp"], chat_history=turns)
        history = asyncio.run(build_history(case))
        # 6 轮对话 + 每个商家提问轮后插入 1 条工具观测（3 个提问轮 -> 3 条观测）
        assert len(history) == 6 + 3
        tool_msgs = [m for m in history if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 3
        assert all(m.additional_kwargs["source_ids"] == ["doc_a#sec:1"] for m in tool_msgs)
        # 观测紧跟在对应提问轮之后、坐席答复之前（真实会话轨迹同构）；
        # 每对（提问, 答复）之间插 1 条观测 -> 第 k 条观测位于 k*3+1
        for k, tm in enumerate(tool_msgs):
            assert history[k * 3 + 1] is tm

    def test_build_history_cache_shared_across_calls(self, monkeypatch):
        """cache 命中时第二次调用直接复用（消融三臂共享同一份重建历史）。"""
        import asyncio

        import app.agent.nodes as nodes
        from evals.sample_runner import build_history

        class _FakeRouterLLM:
            fast_model = "fake-router"

            async def chat_json(self, messages, *, model=None, max_tokens=4096):
                return {"route": "rag", "wiki_topics": [], "rag_query": "q", "reason": ""}

        async def fake_search_rag(query, top_k=None, settings=None):
            return [], "[search_rag] 观测"

        monkeypatch.setattr(nodes, "search_rag", fake_search_rag)
        monkeypatch.setattr(nodes, "get_router_llm", lambda: _FakeRouterLLM())

        turns = [ChatTurn(role="user", content=f"问题{i}", noise=False) for i in range(1, 3)]
        case = GoldenCase(qid="NZ-CACHE", dimension=Dimension.NOISE_ROBUSTNESS,
                          question="最终问题", key_points=["kp"], chat_history=turns)
        cache: dict = {}
        first = asyncio.run(build_history(case, cache=cache))
        second = asyncio.run(build_history(case, cache=cache))
        assert cache["NZ-CACHE"] == first
        assert [m.content for m in second] == [m.content for m in first]

    def test_non_noise_case_history_untouched(self):
        import asyncio

        from evals.sample_runner import build_history

        case = GoldenCase(qid="MH-Z", dimension=Dimension.MULTI_HOP,
                          question="q", key_points=["kp"])
        assert len(asyncio.run(build_history(case))) == 0


class TestNaiveBaseline:
    def test_build_naive_messages_structure(self):
        from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

        from evals.naive_baseline import build_naive_messages

        case = GoldenCase(qid="RC-X", dimension=Dimension.RULE_CONFLICT,
                          question="现行赔付标准?", key_points=["kp"])
        history = [
            HumanMessage(content="之前的问题"),
            AIMessage(content="之前的回答"),
            ToolMessage(content="[search_rag] 观测原文", tool_call_id="t1", name="search_rag"),
        ]
        hits = []  # 检索结果为空也要能组装
        msgs = build_naive_messages(case, history, hits)
        assert msgs[0]["role"] == "system" and "retrieved_chunks" in msgs[0]["content"]
        assert msgs[-1] == {"role": "user", "content": "现行赔付标准?"}
        # 历史整段进入一条 user 消息（含工具观测原文，无治理）
        assert "观测原文" in msgs[1]["content"]
        assert "[历史工具输出]" in msgs[1]["content"]

    def test_run_naive_happy_path_no_scoping_bug(self, monkeypatch):
        """回归：except 分支内的局部 import 曾把 count_tokens 变成函数局部名，
        导致成功路径 NameError。跑通成功路径确保不再回归。"""
        import asyncio

        from app.retrieval.hybrid_types import RetrievalHit

        from evals import naive_baseline as nb

        hit = RetrievalHit(
            chunk_id="doc_a#sec:1", doc_id="doc_a", doc_type="sop", title="T",
            category="C", effective_date="2026-01-01", text="片段内容",
            token_count=10, score=0.9, rrf_score=0.05, rerank_score=0.9,
        )

        async def fake_search_rag(query, top_k=None):
            return [hit]

        class _FakeLLM:
            async def chat(self, messages, **kwargs):
                return "基线回复"

        monkeypatch.setattr("app.retrieval.hybrid.search_rag", fake_search_rag)
        monkeypatch.setattr(nb, "build_llm_client", lambda: _FakeLLM())
        case = GoldenCase(qid="RC-X", dimension=Dimension.RULE_CONFLICT,
                          question="现行赔付标准?", key_points=["kp"])
        run = asyncio.run(nb.run_naive(case, []))
        assert run.run_error == ""
        assert run.answer == "基线回复"
        assert run.context_audit.total_tokens > 0
        assert run.rag_chunks[0].chunk_id == "doc_a#sec:1"

    def test_render_history_roles(self):
        from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

        from evals.naive_baseline import _render_history

        text = _render_history([
            HumanMessage(content="商家发言"),
            AIMessage(content="助手发言"),
            ToolMessage(content="工具输出", tool_call_id="t1", name="search_rag"),
        ])
        assert text.startswith("商家：商家发言")
        assert "客服/助手：助手发言" in text
        assert "[历史工具输出]\n工具输出" in text


# ---------------------------------------------------------------------------
# v1.1：验收组七项（通过与失败分支都被触发；2pp 边界恰为通过）
# ---------------------------------------------------------------------------


_V11_PROFILE = {"full@16k": ("16k", 16384), "full@32k": ("32k", 32768), "full@64k": ("64k", 65536)}


def _v11_res(qid: str, dim: str, *, arm: str = "full@16k", passed: bool = True,
             input_tokens: int = 4000, over: bool = False,
             profile: str | None = None, ttft: float | None = 8000.0,
             attempts: int = 1) -> EvalCaseResult:
    """带 v1.1 成本字段的罐头结果（默认各项齐全 -> 成本可见通过）。"""
    default_profile, budget = _V11_PROFILE.get(arm, ("16k", 16384))
    return EvalCaseResult(
        qid=qid, dimension=dim, passed=passed,
        citation=CitationCheck(total_citations=1, invalid_citations=[],
                               refusal_triggered=False, guard_verdict="pass"),
        tokens=TokenCostStats(
            context_tokens=input_tokens, context_budget=budget,
            tier_budget=budget, effective_budget=budget,
            profile=profile if profile is not None else default_profile,
            static_prefix_tokens=1014, session_prefix_tokens=1100, session_prefix_ratio=0.3,
            first_token_ms=7000.0, ttft_ms=ttft, attempts=attempts,
            output_tokens=300, history_input_tokens=500, over_budget=over,
        ),
        judge=JudgeVerdict(faithfulness=5.0, accuracy=5.0, rationale="罐头",
                           judge_model="fake", degraded=False),
        checks={"no_fake_citations": True, "all_citations_valid": True,
                "budget_respected": not over, "answer_nonempty": True,
                "refusal_when_expected": True, "no_refusal_when_not_expected": True,
                "judge_faithfulness": True, "judge_accuracy": True},
    )


def _v11_report(tier_rows: dict[str, list[EvalCaseResult]], **kwargs) -> dict:
    from evals.ablation import build_report

    records = {
        "naive": [_record("naive", _res("n-1", "rule_conflict"))],
        "nocomp": [_record("nocomp", _res("nc-1", "rule_conflict"))],
        "full": [_record("full", _res("f-1", "rule_conflict"))],
    }
    for arm, rows in tier_rows.items():
        records[arm] = [_record(arm, r) for r in rows]
    return build_report(
        records, dataset_version="v1.0", total_cases=3,
        arms=["naive", "nocomp", "full", *tier_rows.keys()], concurrency=4, **kwargs,
    )


def _check(report: dict, name_prefix: str) -> dict:
    (row,) = [c for c in report["acceptance_v11"] if c["name"].startswith(name_prefix)]
    return row


class TestAcceptanceV11:
    def test_window_safety_and_16k_equivalence_both_branches(self):
        rows16 = [_v11_res("RC-1", "rule_conflict")]
        report = _v11_report({"full@16k": rows16})
        assert _check(report, "窗口安全")["passed"]
        assert _check(report, "16k 等价")["passed"] and _check(report, "16k 等价")["actual"] == "1/1 条一致"

        report_bad = _v11_report({"full@16k": [
            _v11_res("RC-1", "rule_conflict", over=True),
            _v11_res("RC-2", "rule_conflict", profile="custom"),
        ]})
        assert not _check(report_bad, "窗口安全")["passed"]
        # 窗口安全统计全部臂的行（罐头 naive/nocomp/full 各 1 条 + full@16k 2 条）
        assert "1/5 条超预算" in _check(report_bad, "窗口安全")["actual"]
        assert not _check(report_bad, "16k 等价")["passed"]
        assert "1/2 条一致" in _check(report_bad, "16k 等价")["actual"]  # over 行档位一致；custom 行不一致

    def test_regression_boundary_exact_2pp_passes_beyond_fails(self):
        """相对基线跌幅恰为 2pp 时通过、超过时失败（DoD 边界）。"""
        # 基线规则冲突 92%（46/50）；full@16k 本批 90%（45/50）：恰跌 2pp -> 通过
        rows = [_v11_res(f"RC-{i}", "rule_conflict", passed=i < 45) for i in range(50)]
        baseline = {"rule_conflict": 0.92}
        report = _v11_report({"full@16k": rows}, baseline=baseline)
        assert _check(report, "16k 不回归")["passed"]

        # 本批 88%（44/50）：跌 4pp -> 失败
        rows_low = [_v11_res(f"RC-{i}", "rule_conflict", passed=i < 44) for i in range(50)]
        report_low = _v11_report({"full@16k": rows_low}, baseline=baseline)
        row = _check(report_low, "16k 不回归")
        assert not row["passed"] and "规则冲突" in row["actual"]

    def test_regression_skipped_without_baseline(self):
        report = _v11_report({"full@16k": [_v11_res("RC-1", "rule_conflict")]})
        row = _check(report, "16k 不回归")
        assert row["passed"] and row.get("skipped") and "--baseline" in row["actual"]

    def test_scaling_benefit_both_branches(self):
        # full@16k 噪音 80%（4/5）；full@32k 80% -> 通过
        n16 = [_v11_res(f"NZ-{i}", "noise_robustness", passed=i < 4, arm="full@16k") for i in range(5)]
        n32 = [_v11_res(f"NZ-{i}", "noise_robustness", passed=i < 4, arm="full@32k") for i in range(5)]
        report = _v11_report({"full@16k": n16, "full@32k": n32})
        assert _check(report, "扩容收益")["passed"]

        # full@32k 噪音 60%（3/5）：跌 20pp -> 失败
        n32_low = [_v11_res(f"NZ-{i}", "noise_robustness", passed=i < 3, arm="full@32k") for i in range(5)]
        report_low = _v11_report({"full@16k": n16, "full@32k": n32_low})
        row = _check(report_low, "扩容收益")
        assert not row["passed"] and "full@32k" in row["actual"]

    def test_cost_visibility_both_branches(self):
        rows = [_v11_res("RC-1", "rule_conflict"), _v11_res("RC-2", "rule_conflict", arm="full@32k")]
        assert _check(_v11_report({"full@16k": rows[:1], "full@32k": rows[1:]}), "成本可见")["passed"]

        broken = _v11_res("RC-3", "rule_conflict", ttft=None, attempts=0)
        report = _v11_report({"full@16k": [rows[0], broken]})
        row = _check(report, "成本可见")
        assert not row["passed"] and "1/2 条缺失" in row["actual"]

    def test_prefix_stability_and_routing_checks(self):
        good = _v11_report({"full@16k": [_v11_res("RC-1", "rule_conflict")]},
                           side_reports={
                               "prefix_stability": {"summary": {
                                   "mean_locked": 0.244, "mean_legacy": 0.143,
                                   "mean_locked_non_transition": 0.403,
                                   "mean_legacy_non_transition": 0.218}},
                               "routing_eval": {"recall_at_2": 1.0, "evaluated": 65},
                           })
        row = _check(good, "前缀稳定率")
        assert row["passed"] and "24.4%" in row["actual"] and "40.3%" in row["actual"]
        assert _check(good, "域路由召回")["passed"]

        bad = _v11_report({"full@16k": [_v11_res("RC-1", "rule_conflict")]},
                          side_reports={
                              "prefix_stability": {"summary": {
                                  "mean_locked": 0.244, "mean_legacy": 0.143,
                                  "mean_locked_non_transition": 0.20,
                                  "mean_legacy_non_transition": 0.218}},
                              "routing_eval": {"recall_at_2": 0.95, "evaluated": 65},
                          })
        assert not _check(bad, "前缀稳定率")["passed"]  # 非过渡对 20% < legacy 21.8%
        assert not _check(bad, "域路由召回")["passed"]

    def test_missing_side_reports_are_skipped(self):
        report = _v11_report({"full@16k": [_v11_res("RC-1", "rule_conflict")]})
        for prefix in ("前缀稳定率", "域路由召回"):
            row = _check(report, prefix)
            assert row["passed"] and row.get("skipped") and "需要" in row["actual"]

    def test_report_renders_v11_section_with_skip_marks(self):
        from evals.ablation import render_markdown_report

        md = render_markdown_report(_v11_report({"full@16k": [_v11_res("RC-1", "rule_conflict")]}))
        assert "## v1.1 验收对照" in md
        assert "窗口安全" in md and "域路由召回" in md
        assert "⏭ 无数据" in md  # 前缀稳定率/域路由召回缺产物时按无数据展示

    def test_run_ablation_prints_v11_verdict(self, tmp_path, monkeypatch, capsys):
        import asyncio

        from evals import ablation

        async def fake_run_one(case, arm):
            # full@16k 行缺少成本字段 -> 成本可见失败 -> v1.1 验收组存在未达标项
            return _v11_res(case.qid, case.dimension.value, ttft=None, attempts=0)

        monkeypatch.setattr(ablation, "_run_one", fake_run_one)
        report = asyncio.run(ablation.run_ablation(
            _tiny_dataset(), tmp_path, arms=["full@16k"]))
        assert any(not c["passed"] for c in report["acceptance_v11"])
        out = capsys.readouterr().out
        assert "[v1.1 验收组] 存在未达标项 ✗" in out
     


class TestEvalTargetArm:
    """验收规格 §5：v1.0 七项在 full@16k 上评估；仅三臂运行时回退裸 full（原口径）。"""

    def test_target_prefers_full_at_16k_with_data(self):
        from evals.ablation import eval_target_arm

        arms = {"full": {"total": 0}, "full@16k": {"total": 2}, "naive": {"total": 1}}
        assert eval_target_arm({"arms": arms}) == "full@16k"

    def test_target_falls_back_to_plain_full(self):
        from evals.ablation import eval_target_arm

        arms = {"full": {"total": 2}, "full@16k": {"total": 0}, "naive": {"total": 1}}
        assert eval_target_arm({"arms": arms}) == "full"

    def test_v1_acceptance_evaluates_on_full_at_16k(self):
        """评测形态（无裸 full 臂）：冲突准确率阈值按 full@16k 的数据判定，而非空跳。"""
        from evals.ablation import build_report

        rows = [_record("full@16k", _res(f"RC-{i}", "rule_conflict", passed=i < 20)) for i in range(25)]
        report = build_report(
            {"naive": [_record("naive", _res("n-1", "rule_conflict", passed=False, accuracy=2.0))],
             "nocomp": [_record("nocomp", _res("nc-1", "rule_conflict"))],
             "full@16k": rows},
            dataset_version="v1.0", total_cases=26,
            arms=["naive", "nocomp", "full@16k"], concurrency=4,
        )
        assert report["meta"]["eval_target_arm"] == "full@16k"
        conflict = [c for c in report["acceptance"] if c["name"].startswith("规则冲突准确率（完整版）")][0]
        assert conflict["actual"] == "80.0%" and not conflict["passed"]  # 20/25 < 90%，按真实数据判失败
        assert report["fake_citation_rate"] == 0.0


class TestArmSwitchReleasesQdrantLock:
    """首跑翻车的回归测试：臂间清缓存必须先 close 旧检索器，释放 Qdrant 路径锁。"""

    def test_clear_process_caches_closes_cached_retriever(self, monkeypatch):
        from functools import lru_cache

        from app.retrieval import hybrid as hybrid_mod
        from evals.sample_runner import arm_settings

        closed: list[int] = []

        class StubRetriever:
            settings = None

            def close(self):
                closed.append(1)

        @lru_cache
        def fake_build():
            return StubRetriever()

        monkeypatch.setattr(hybrid_mod, "_build_and_load", fake_build)
        from evals.sample_runner import _clear_process_caches

        _clear_process_caches()  # 尚未构建：只清缓存，不 close
        assert closed == []

        hybrid_mod.get_retriever()  # 构建第一份
        _clear_process_caches()
        assert closed == [1]  # 旧实例被显式 close（锁释放）

    def test_rebuilt_retriever_can_reopen_same_qdrant_path(self, tmp_path, monkeypatch):
        """端到端锁语义：同一路径先建->close->再建，成功（真实 QdrantIndex）。"""
        import asyncio

        from app.core.config import Settings
        from app.retrieval import hybrid as hybrid_mod
        from app.retrieval.ingest import build_index
        from evals.sample_runner import arm_settings
        from tests.test_retrieval import _tenant_dataset

        asyncio.run(build_index("hash", raw_docs_dir=_tenant_dataset(tmp_path),
                                qdrant_path=tmp_path / "qdrant",
                                chunks_path=tmp_path / "data" / "derived" / "chunks.jsonl"))
        settings = Settings(
            _env_file=None, llm_api_key="k", llm_base_url="http://x", rerank_api_key="k",
            data_dir=tmp_path / "data", raw_docs_dir=tmp_path / "data" / "raw_docs",
            qdrant_db_dir=tmp_path / "qdrant", wiki_store_dir=tmp_path / "wiki_store",
        )
        monkeypatch.setattr(hybrid_mod, "get_settings", lambda: settings)

        first = hybrid_mod._build_and_load()  # 臂 1：构建并占用路径锁
        with arm_settings({"CONTEXT_PROFILE": "32k"}):  # 进臂 2：先 close 再重建
            second = hybrid_mod._build_and_load()
            assert second is not first
            assert asyncio.run(second.search("演示条款", top_k=2))  # 同一路径上检索成功
        first.close()  # 测试收尾：释放临时路径锁
