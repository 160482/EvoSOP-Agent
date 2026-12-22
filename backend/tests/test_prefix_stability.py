"""v1.1：前缀稳定率评测——罐头夹具数值与手算一致；缺检查点时给出提示而非报错。

全部离线：不调 LLM、不调检索 API；组装器使用真实 ContextAssembler（现行掩码/淘汰/预算治理）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.core.config import Settings
from app.core.tokens import count_tokens
from app.ingestion.wiki_store import DomainRegistry, DomainSpec
from tests.conftest import REGISTRY_FILE

# 短观测（< 300 tokens）：掩码永不触发，历史不淘汰——手算断言只依赖布局契约
OBS_A = "[search_rag] query='延迟发货赔付' 命中 1 条：\n1. sop_x_v1#3.2（score=0.9000｜sop｜2026-03-01）《演示切片》：超时 48 小时内按 3% 赔付。"
OBS_B = "[search_rag] query='提现失败' 命中 1 条：\n1. sop_y_v1#2.3（score=0.8500｜sop｜2026-03-01）《演示切片》：提现失败自动重试 3 次。"


def _settings(tmp_path: Path) -> Settings:
    """受控 Settings：临时注册表库（logistics 单域 + 已构建根索引）。"""
    store_dir = tmp_path / "wiki_store"
    DomainRegistry(
        domains=[DomainSpec(domain_id="logistics", name="物流履约", scope="发货时效", sort_order=1)],
        redlines=["已废止条款不得作为现行规则依据"],
    ).save(store_dir / "domains" / REGISTRY_FILE)
    from app.ingestion.wiki_store import WikiStore

    store = WikiStore(store_dir)
    store.build_root_index()
    return Settings(
        _env_file=None,  # 隔离本地 .env（预算/检索键）
        llm_api_key="k", llm_base_url="http://x", rerank_api_key="k",
        wiki_store_dir=store_dir, data_dir=tmp_path / "data",
        raw_docs_dir=tmp_path / "data" / "raw_docs", qdrant_db_dir=tmp_path / "data" / "qdrant",
    )


def _checkpoint(qid: str, question: str) -> dict:
    """罐头检查点：两轮工单问答（各带一次真实形态的 search_rag 观测）+ 最终追问。"""
    from evals.sample_runner import _message_to_record

    messages = [
        HumanMessage(content="延迟发货怎么赔付？"),
        ToolMessage(content=OBS_A, tool_call_id="replay_turn_1_1", name="search_rag",
                    additional_kwargs={"source_ids": ["sop_x_v1#3.2"]}),
        AIMessage(content="超时 48 小时内按实付金额 3% 赔付。"),
        HumanMessage(content="那提现失败重试几次？"),
        ToolMessage(content=OBS_B, tool_call_id="replay_turn_2_1", name="search_rag",
                    additional_kwargs={"source_ids": ["sop_y_v1#2.3"]}),
        AIMessage(content="提现失败自动重试 3 次。"),
    ]
    return {"qid": qid, "question": question, "messages": [_message_to_record(m) for m in messages]}


class TestCannedCheckpointHandComputed:
    def test_pair_metrics_match_hand_derivation(self, tmp_path):
        """罐头夹具：轮次切分、布局拆解与三个指标逐项与手算一致。"""
        from evals.prefix_stability import build_case_series, evaluate_case
        from app.context_engine.prefix_metrics import serialize_prompt

        prompts = build_case_series(_checkpoint("UT-NZ-1", "那发票多久能开出来？"), settings=_settings(tmp_path))
        case = evaluate_case("UT-NZ-1", prompts)

        # 手算 0：两轮对话 + 1 个最终追问 = 3 轮 = 2 个相邻对
        assert case.turns == 3 and len(case.pairs) == 2
        # 手算 1：观测远小于 300 tokens 且会话仅 3 轮 -> 掩码永不触发，过渡 tokens 全为 0
        assert all(p.mask_transition_tokens == 0 for p in case.pairs)
        assert case.mask_transition_total == 0

        # 手算 2：turn1 锁定序列 = [热层, L2 冷层, 问题]；turn2 = [热层, 历史(问题+观测+答复), L2, 问题]。
        # 热层之后立刻分叉（SystemMessage 的冷层 vs HumanMessage 的历史首条）：逐字节公共前缀
        # 止于热层块末，只再共享下一帧角色标记的 "<|" 头 1-2 tokens。
        hot_tokens = count_tokens(serialize_prompt([prompts[0].locked[0]]))
        assert hot_tokens <= case.pairs[0].lcp_tokens <= hot_tokens + 2
        assert case.pairs[0].stability == pytest.approx(
            case.pairs[0].lcp_tokens / case.pairs[0].prev_tokens)

        # 手算 3（锁定布局机制）：legacy 布局的动态区紧随热层，两轮的冷层系统消息共享
        # 注入免责声明前缀 -> legacy 的 LCP 越过热层（锁定布局则被历史区隔开）。
        assert case.pairs[0].legacy_lcp_tokens > case.pairs[0].lcp_tokens

        # 手算 4：第 2 对的上一轮（turn2）提示包含 turn1 全部消息 -> prev_tokens 单调增大
        assert case.pairs[1].prev_tokens > case.pairs[0].prev_tokens
        # 聚合口径
        assert case.mean_locked == pytest.approx(
            sum(p.stability for p in case.pairs) / len(case.pairs))
        assert case.mean_locked_from_turn6 is None  # 不足 7 轮

    def test_l2_reconstructed_from_tool_observations(self, tmp_path):
        """每轮 L2 动态区由该轮真实工具观测还原：read_wiki -> 温层，search_rag -> 冷层。"""
        from evals.prefix_stability import _l2_from_turn, build_case_series

        from langchain_core.messages import HumanMessage, ToolMessage

        warm, cold = _l2_from_turn([
            HumanMessage(content="问"),
            ToolMessage(content="[read_wiki] topic=sop_demo《标题》：正文若干。",
                        tool_call_id="t1", name="read_wiki"),
            ToolMessage(content=OBS_B, tool_call_id="t2", name="search_rag"),
        ])
        assert len(warm) == 1 and warm[0].topic_id == "sop_demo"
        assert len(cold) == 1 and cold[0].chunk_id == "sop_y_v1#2.3"

        prompts = build_case_series(_checkpoint("UT-NZ-2", "追问"), settings=_settings(tmp_path))
        # turn1 的锁定序列含冷层沙盒（该轮的 search_rag 观测），不含温层
        assert any("<retrieved_evidence" in str(m.content) for m in prompts[0].locked[1:])
        assert not any("<wiki_knowledge>" in str(m.content) for m in prompts[0].locked[1:])


class TestMissingCheckpoints:
    def test_run_gives_hint_and_exit_1_without_traceback(self, tmp_path, capsys, monkeypatch):
        """DoD：缺检查点时给出提示而非报错（封闭 RESULTS_ROOT，防止回退找到真实产物）。"""
        from evals import prefix_stability as ps

        monkeypatch.setattr(ps, "RESULTS_ROOT", tmp_path / "empty_root")
        assert ps.run(tmp_path) == 1
        out = capsys.readouterr().out
        assert "未找到噪音会话历史检查点" in out
        assert "run_eval.py --ablation" in out

    def test_find_checkpoints_dir_picks_newest_tag(self, tmp_path, monkeypatch):
        from evals import prefix_stability as ps

        monkeypatch.setattr(ps, "RESULTS_ROOT", tmp_path)
        old = tmp_path / "old" / "history_checkpoints"
        new = tmp_path / "new" / "history_checkpoints"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        (tmp_path / "old").stat  # 触碰 mtime 顺序
        import os

        os.utime(tmp_path / "old", (1, 1))
        os.utime(tmp_path / "new", (2, 2))

        assert ps.find_checkpoints_dir(tmp_path / "nope") == new
        assert ps.find_checkpoints_dir(tmp_path / "new") == new  # 显式目录优先


class TestEndToEndReport:
    def test_run_writes_json_and_md_reports(self, tmp_path, capsys):
        """两个罐头检查点 -> 报告落盘、聚合口径正确、逐对明细进 MD。"""
        from evals.prefix_stability import run

        ckpt = tmp_path / "results" / "tagX" / "history_checkpoints"
        ckpt.mkdir(parents=True)
        for qid, question in (("UT-NZ-a", "追问 A"), ("UT-NZ-b", "追问 B")):
            (ckpt / f"{qid}.json").write_text(
                json.dumps(_checkpoint(qid, question), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        assert run(tmp_path / "results" / "tagX") == 0
        out = capsys.readouterr().out
        assert "检查点 2 个｜相邻对 4 对" in out

        report = json.loads((tmp_path / "results" / "tagX" / "prefix_stability.json").read_text(encoding="utf-8"))
        assert report["summary"]["checkpoints"] == 2
        assert report["summary"]["pairs"] == 4
        md = (tmp_path / "results" / "tagX" / "prefix_stability.md").read_text(encoding="utf-8")
        assert "# 前缀稳定率评测" in md and "UT-NZ-a" in md and "逐对明细" in md
