"""v1.1：域路由召回评测——gold 域映射、recall@K、快照对比与 --strict。

真实库断言（DoD：recall@2 >= 98%）+ 合成数据上的误过滤触发退出码 1，全部离线。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.core.config import Settings
from app.ingestion.wiki_compiler import topic_id_of_doc
from app.ingestion.wiki_store import WikiStore
from evals.golden_schema import Dimension, GoldenCase, GoldenDataset
from tests.conftest import make_entry, make_registry_store

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BACKEND_DIR / "evals" / "golden_dataset.json"


def _eval_settings(tmp_path: Path) -> Settings:
    """受控 Settings：临时注册表库 + 空 raw_docs（合成数据用）。"""
    return Settings(
        _env_file=None,
        llm_api_key="k", llm_base_url="http://x", rerank_api_key="k",
        wiki_store_dir=tmp_path / "wiki_store", data_dir=tmp_path / "data",
        raw_docs_dir=tmp_path / "data" / "raw_docs", qdrant_db_dir=tmp_path / "data" / "qdrant",
    )


def _seed_store_with_topic(tmp_path: Path) -> None:
    store = make_registry_store(tmp_path / "wiki_store")
    store.create(make_entry("sop_logistics_delay", domain_id="logistics"))
    for domain in store.domains():
        store.build_domain_index(domain)


class TestGoldDomainMapping:
    def test_sop_version_suffix_notice_supersedes_and_tickets(self, tmp_path):
        """SOP 去版本后缀归域；公告经 supersedes 引用的 SOP 归域；工单 id 跳过。"""
        from evals.domain_routing_eval import gold_domains, notice_topics, topic_domain_map

        store = make_registry_store(tmp_path / "wiki_store")
        store.create(make_entry("sop_logistics_delay", domain_id="logistics"))
        store.create(make_entry("sop_payment_withdraw", domain_id="payment"))
        topic_domain = topic_domain_map(store)

        raw = tmp_path / "data" / "raw_docs"
        (raw / "notices").mkdir(parents=True)
        (raw / "notices" / "notice_20261101_logistics_delay.md").write_text(
            "---\ndoc_id: notice_20261101_logistics_delay\ndoc_type: notice\n"
            "title: 延迟发货赔付标准调整\neffective_date: 2026-11-01\nsupersedes:\n"
            "  - \"sop_logistics_delay_v2#3.2\"\n---\n\n# 调整公告\n",
            encoding="utf-8",
        )
        notices = notice_topics(raw)

        assert topic_id_of_doc("sop_logistics_delay_v2") == "sop_logistics_delay"
        assert notices["notice_20261101_logistics_delay"] == {"sop_logistics_delay"}

        case = GoldenCase(
            qid="UT-1", dimension=Dimension.RULE_CONFLICT, question="问",
            key_points=["要点"],
            expected_doc_ids=[
                "sop_logistics_delay_v2#3.2", "notice_20261101_logistics_delay", "TK-20261102-101",
            ],
        )
        assert gold_domains(case, topic_domain, notices) == {"logistics"}

    def test_duplicate_topic_across_domains_is_rejected(self, tmp_path):
        """同一主题出现在两个域属于存储损坏：映射构建显式报错。"""
        from evals.domain_routing_eval import topic_domain_map

        store = make_registry_store(tmp_path / "wiki_store")
        store.create(make_entry("sop_logistics_delay", domain_id="logistics"))
        orphan = store.domains_dir / "payment"
        orphan.mkdir(parents=True, exist_ok=True)
        (orphan / "sop_logistics_delay.md").write_text(
            (store.domains_dir / "logistics" / "sop_logistics_delay.md").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="同时存在于"):
            topic_domain_map(store)


class TestRealLibraryGate:
    def test_real_library_recall_at_2_meets_gate(self):
        """DoD：真实库 + 真实黄金集上 recall@2 >= 98%（确定性预选，离线）。"""
        from evals.domain_routing_eval import evaluate_dataset

        settings = get_settings()
        store = WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)
        dataset = GoldenDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
        report = evaluate_dataset(dataset, store, settings.raw_docs_dir)

        assert report["evaluated"] == 65 and report["excluded_no_gold"] == 15  # OOD 无锚点
        assert report["recall_at_2"] >= 0.98
        assert set(report["sub_index_sha256"]) == set(store.domains())
        assert report["registry_version"] >= 1


class TestStrictMode:
    def _dataset_with_miss(self, tmp_path: Path, *, n_easy: int = 48) -> Path:
        """n_easy 条必命中 + 1 条必未命中（recall@2 = n/(n+1) < 98% 门槛）。"""
        cases = [GoldenCase(
            qid=f"UT-{i:02d}", dimension=Dimension.MULTI_HOP,
            question="延迟发货赔付比例是多少？", key_points=["要点"],
            expected_doc_ids=["sop_logistics_delay_v2"],
        ) for i in range(n_easy)]
        cases.append(GoldenCase(
            qid="UT-MISS", dimension=Dimension.MULTI_HOP,
            question="火星探测器着陆缓冲方案", key_points=["要点"],
            expected_doc_ids=["sop_logistics_delay_v2"],  # gold 是 logistics，但词面零命中
        ))
        path = tmp_path / "dataset.json"
        path.write_text(
            json.dumps(GoldenDataset(version="synthetic", cases=cases).model_dump(), ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    def test_synthetic_misfilter_triggers_exit_1(self, tmp_path, monkeypatch, capsys):
        """DoD：合成数据上误过滤（gold 域未被预选）-> --strict 退出码 1。"""
        import evals.domain_routing_eval as dre

        _seed_store_with_topic(tmp_path)
        monkeypatch.setattr(dre, "get_settings", lambda: _eval_settings(tmp_path))

        dataset = self._dataset_with_miss(tmp_path)
        results = tmp_path / "results"
        assert dre.main(["--dataset", str(dataset), "--results", str(results), "--strict"]) == 1
        out = capsys.readouterr().out
        assert "低于门槛" in out

        snapshot = json.loads((results / "domain_routing_snapshot.json").read_text(encoding="utf-8"))
        assert snapshot["recall_at_2"] == pytest.approx(48 / 49)
        assert snapshot["dataset_version"] == "synthetic"
        assert snapshot["registry_version"] == 1
        assert snapshot["stopwords_fingerprint"]  # 停用词表哈希入快照
        assert set(snapshot["sub_index_sha256"]) == {"logistics", "payment", "open_platform"}

    def test_zero_new_failures_relative_to_snapshot(self, tmp_path, monkeypatch, capsys):
        """门槛达标但出现"上次命中、本次未命中"的样本 -> strict 仍退出码 1。"""
        import evals.domain_routing_eval as dre

        _seed_store_with_topic(tmp_path)
        monkeypatch.setattr(dre, "get_settings", lambda: _eval_settings(tmp_path))

        dataset = self._dataset_with_miss(tmp_path)
        results = tmp_path / "results"
        results.mkdir(parents=True)
        # 既有快照：50 条全部命中（含本次会失手的 UT-MISS）
        rows = [{"qid": f"UT-{i:02d}", "dimension": "multi_hop", "gold": ["logistics"],
                 "pred": ["logistics"], "scores": {}, "hit_at_1": True, "hit_at_2": True,
                 "hit_at_3": True} for i in range(49)]
        rows.append({"qid": "UT-MISS", "dimension": "multi_hop", "gold": ["logistics"],
                     "pred": ["logistics"], "scores": {}, "hit_at_1": True, "hit_at_2": True,
                     "hit_at_3": True})
        (results / "domain_routing_snapshot.json").write_text(json.dumps({
            "dataset_version": "synthetic", "registry_version": 1,
            "stopwords_fingerprint": "x", "sub_index_sha256": {}, "evaluated": 50,
            "excluded_no_gold": 0, "recall_at_1": 1.0, "recall_at_2": 1.0, "recall_at_3": 1.0,
            "rows": rows,
        }, ensure_ascii=False), encoding="utf-8")

        assert dre.main(["--dataset", str(dataset), "--results", str(results), "--strict"]) == 1
        out = capsys.readouterr().out
        assert "新增失败：UT-MISS" in out

    def test_strict_passes_when_gate_met_and_no_regressions(self, tmp_path, monkeypatch, capsys):
        import evals.domain_routing_eval as dre

        _seed_store_with_topic(tmp_path)
        monkeypatch.setattr(dre, "get_settings", lambda: _eval_settings(tmp_path))

        cases = [GoldenCase(
            qid=f"UT-{i:02d}", dimension=Dimension.MULTI_HOP,
            question="延迟发货赔付比例是多少？", key_points=["要点"],
            expected_doc_ids=["sop_logistics_delay_v2"],
        ) for i in range(50)]
        path = tmp_path / "dataset_ok.json"
        path.write_text(json.dumps(
            GoldenDataset(version="synthetic", cases=cases).model_dump(), ensure_ascii=False),
            encoding="utf-8",
        )

        assert dre.main(["--dataset", str(path), "--results", str(tmp_path / "r2"), "--strict"]) == 0
        assert "strict 通过 ✓" in capsys.readouterr().out
