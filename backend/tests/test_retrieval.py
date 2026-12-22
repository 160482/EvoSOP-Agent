"""混合检索引擎单元测试。

- 特定报错关键词查询精准召回对应条款切片（附 doc_id 与得分）；
- 语义改写问题召回目标 SOP（hash 嵌入的词面重叠 + BM25 双引擎融合）；
- 单引擎故障退化、Rerank API 失败回退 RRF 序。
使用本地确定性 hash 嵌入 + Noop 重排，保证离线可复现。

v1.1 另覆盖 ``tenant_id``：切片从文档元数据取值（缺省 default）、记录往返保留，
以及在临时索引上背填——point 数与向量不变、payload 含 tenant_id、三量不相等时拒绝写入。
"""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from qdrant_client import models

from app.core.config import Settings, get_settings
from app.retrieval import backfill
from app.retrieval.backfill import BackfillError, backfill_tenant
from app.retrieval.chunk_store import ChunkRecord, load_chunks, save_chunks
from app.retrieval.chunker import chunk_dataset
from app.retrieval.embeddings import CharNgramHashEmbedder, OpenAICompatibleEmbedder, tokenize_for_bm25
from app.retrieval.ingest import build_index
from app.retrieval.reranker import SiliconFlowReranker
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_index import COLLECTION, QdrantIndex, _point_id

SETTINGS = get_settings()


@pytest_asyncio.fixture(scope="module")
async def retriever(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("retrieval")
    await build_index(
        "hash",
        qdrant_path=tmp / "qdrant",
        chunks_path=tmp / "chunks.jsonl",
    )
    r = HybridRetriever(
        settings=SETTINGS,
        embedder=CharNgramHashEmbedder(),
        reranker=None,  # NoopReranker
        qdrant_path=tmp / "qdrant",
        chunks_path=tmp / "chunks.jsonl",
    )
    return r.load()


class TestChunker:
    async def test_sop_clause_chunks_exist(self):
        chunks = await chunk_dataset()
        chunk_ids = {c.chunk_id for c in chunks}
        assert "sop_logistics_delay_v2#3.2" in chunk_ids
        assert "sop_payment_withdraw_v1#2.3" in chunk_ids
        assert "notice_20261101_logistics_delay#body" in chunk_ids
        ticket_chunks = [c for c in chunks if c.doc_type == "ticket"]
        assert len(ticket_chunks) == 30 and all(c.chunk_id.endswith("#summary") for c in ticket_chunks)
        assert all(c.token_count > 0 for c in chunks)

    async def test_sop_chunk_keeps_breadcrumb_context(self):
        chunks = await chunk_dataset()
        target = next(c for c in chunks if c.chunk_id == "sop_logistics_delay_v2#3.2")
        assert "《延迟发货判定与赔付规则》" in target.text
        assert "5% 支付违约赔付" in target.text


class TestKeywordRecall:
    async def test_429_rate_limit_query_hits_gateway_clause(self, retriever):
        """特定报错关键词：429/限流 → 网关限流相关条款切片（SOP 或对应公告）。"""
        hits = await retriever.search("429 限流 触发后响应会带什么头", top_k=5)
        assert hits, "应返回非空结果"
        top_ids = [h.chunk_id for h in hits]
        gateway_chunks = [cid for cid in top_ids if cid.startswith("sop_api_gateway_v1")]
        assert gateway_chunks, f"top-5 未召回网关限流条款：top_ids={top_ids}"
        assert any(cid in top_ids for cid in ("sop_api_gateway_v1#4.1", "notice_20261201_apigateway#body")), (
            f"429 响应契约条款未被召回：top_ids={top_ids}"
        )
        top = hits[0]
        assert top.doc_id and top.score > 0
        assert top.doc_type in {"sop", "notice", "ticket"}

    async def test_withdraw_retry_query_hits_withdraw_clause(self, retriever):
        """特定报错关键词：提现失败/重试次数 → 提现规则条款切片。"""
        hits = await retriever.search("提现失败自动重试几次 多久到账", top_k=5)
        top_ids = [h.chunk_id for h in hits]
        assert "sop_payment_withdraw_v1#2.3" in top_ids or "notice_20261110_withdraw#body" in top_ids, (
            f"top_ids={top_ids}"
        )


class TestSemanticParaphraseRecall:
    async def test_paraphrased_parcel_lost_query_hits_lost_sop(self, retriever):
        """语义改写问题：口语化包裹丢失咨询 → 包裹丢失理赔规则。"""
        query = "买家说快递好多天没动静了 还能申请丢件赔付吗"
        hits = await retriever.search(query, top_k=5)
        hit_ids = {h.chunk_id for h in hits}
        assert any(cid.startswith("sop_logistics_lost_v1") for cid in hit_ids), (
            f"语义改写未召回包裹丢失规则：{hit_ids}"
        )
        hit = next(h for h in hits if h.doc_id == "sop_logistics_lost_v1")
        assert hit.doc_id == "sop_logistics_lost_v1" and hit.score > 0


class TestDegradation:
    async def test_dense_failure_falls_back_to_bm25(self, retriever, monkeypatch):
        async def broken_embed(texts):
            raise RuntimeError("embedding api down")

        monkeypatch.setattr(retriever.embedder, "embed", broken_embed)
        hits = await retriever.search("保证金 类目 分级", top_k=5)
        assert hits, "Dense 故障时应退化为 BM25 仍返回结果"
        assert any(h.doc_id in {"sop_compliance_deposit_v1", "notice_20261112_deposit"} for h in hits)

    async def test_rerank_api_failure_keeps_rrf_order(self, retriever):
        failing = SiliconFlowReranker.__new__(SiliconFlowReranker)
        failing.api_key = "bad-key"
        failing.base_url = "http://127.0.0.1:1/v1"  # 不可达端口
        failing.model = "BAAI/bge-reranker-v2-m3"
        failing._client = httpx.AsyncClient(headers={"Authorization": "Bearer x"}, timeout=2.0)

        hits = await retriever.search("七天无理由 起算时间", top_k=5)
        reordered = await failing.rerank("七天无理由 起算时间", hits)
        assert [h.chunk_id for h in reordered] == [h.chunk_id for h in hits], (
            "Rerank 失败时应保持 RRF 融合序"
        )


class TestApiRerankerParsing:
    async def test_siliconflow_response_reorders(self):
        """用 MockTransport 验证 rerank 响应解析与重排序逻辑。"""
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["json"] = request.read()
            return httpx.Response(200, json={"results": [
                {"index": 2, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.30},
                {"index": 1, "relevance_score": 0.10},
            ]})

        transport = httpx.MockTransport(handler)
        reranker = SiliconFlowReranker(SETTINGS, client=httpx.AsyncClient(transport=transport))

        from app.retrieval.hybrid_types import RetrievalHit
        from app.retrieval.chunk_store import ChunkRecord

        def mk(i: int) -> RetrievalHit:
            rec = ChunkRecord(
                chunk_id=f"doc{i}#1", doc_id=f"doc{i}", doc_type="sop", title=f"t{i}",
                category="c", effective_date="2026-01-01", text=f"text-{i}",
                token_count=10,
            )
            return RetrievalHit.from_record(rec, rrf_score=1.0)

        hits = [mk(0), mk(1), mk(2)]
        out = await reranker.rerank("query", hits)
        assert [h.chunk_id for h in out] == ["doc2#1", "doc0#1", "doc1#1"]
        assert out[0].rerank_score == 0.95 and out[0].score == 0.95


class TestTierCandidates:
    """v1.1：Rerank 候选数（RAG Top-K）随上下文档位变化。"""

    @pytest.mark.parametrize("profile,expected", [("16k", 10), ("32k", 12), ("64k", 15)])
    async def test_rerank_candidate_count_follows_tier(self, retriever, monkeypatch, profile, expected):
        from app.core.config import Settings

        seen: dict[str, int] = {}

        class Capture:
            name = "capture"

            async def rerank(self, query, hits):
                seen["n"] = len(hits)
                return hits

        settings = Settings(
            _env_file=None, llm_api_key="k", llm_base_url="http://x", rerank_api_key="k",
            context_profile=profile, llm_context_window=262144,
        )
        monkeypatch.setattr(retriever, "settings", settings)
        monkeypatch.setattr(retriever, "reranker", Capture())

        hits = await retriever.search("延迟发货 赔付比例", top_k=50)

        assert seen["n"] == expected
        assert len(hits) == expected


def test_tokenizer_filters_noise():
    tokens = tokenize_for_bm25("买家说快递好多天没动静了，还能申请赔付吗")
    assert "赔付" in tokens and "申请" in tokens
    assert "的" not in tokens and "吗" not in tokens and "，" not in tokens


# ---------------------------------------------------------------------------
# v1.1：tenant_id 字段入库与背填
# ---------------------------------------------------------------------------

_TENANT_SOP = """---
doc_id: sop_tenant_demo_v1
doc_type: sop
title: 租户演示规则
category: 测试类目
version: v1
effective_date: 2026-12-19
tenant_id: acme
---

# 租户演示规则

## 1. 总则
### 1.1 演示条款：带租户字段的文档，切片应继承 tenant_id。
"""
_TENANT_NOTICE = """---
doc_id: notice_tenant_demo
doc_type: notice
title: 租户演示公告
effective_date: 2026-12-19
tenant_id: acme
---

公告正文。
"""
_TENANT_TICKET = {
    "doc_id": "ticket_tenant_demo", "doc_type": "ticket", "title": "演示工单", "category": "售后",
    "channel": "工单", "created_at": "2026-12-19 10:00:00", "merchant_id": "M1",
    "summary": "演示摘要", "dialog": [],
    "resolution": {"root_cause": "演示根因", "action": "演示处置", "resolved": True, "related_docs": []},
}


def _tenant_dataset(tmp_path: Path) -> Path:
    """三份文档的小数据集：SOP 与公告写明 tenant_id=acme，工单未写（应取 default）。"""
    raw = tmp_path / "raw_docs"
    for sub in ("sop", "notices", "tickets"):
        (raw / sub).mkdir(parents=True)
    (raw / "sop" / "sop_tenant_demo_v1.md").write_text(_TENANT_SOP, encoding="utf-8")
    (raw / "notices" / "notice_tenant_demo.md").write_text(_TENANT_NOTICE, encoding="utf-8")
    (raw / "tickets" / "ticket_tenant_demo.json").write_text(json.dumps(_TENANT_TICKET, ensure_ascii=False), encoding="utf-8")
    return raw


def _legacy_line(record: dict) -> dict:
    """v1.0 写出的 jsonl 行形态：没有 tenant_id。"""
    return {k: v for k, v in record.items() if k != "tenant_id"}


class TestTenantField:
    """DoD：未指定时为 default；切片时从文档 frontmatter 取值；记录往返保留 tenant_id。"""

    async def test_real_dataset_defaults_to_default_tenant(self):
        chunks = await chunk_dataset()
        assert chunks and {c.tenant_id for c in chunks} == {"default"}

    async def test_tenant_taken_from_document_metadata(self, tmp_path):
        chunks = await chunk_dataset(_tenant_dataset(tmp_path))
        tenant_by_id = {c.chunk_id: c.tenant_id for c in chunks}

        assert tenant_by_id["sop_tenant_demo_v1#1.1"] == "acme"  # SOP：YAML frontmatter
        assert all(v == "acme" for cid, v in tenant_by_id.items() if cid.startswith("sop_tenant_demo_v1#"))
        assert tenant_by_id["notice_tenant_demo#body"] == "acme"  # 公告：YAML frontmatter
        assert tenant_by_id["ticket_tenant_demo#summary"] == "default"  # 工单未写 tenant_id

    def test_record_roundtrip_preserves_tenant_and_legacy_line_defaults(self, tmp_path):
        path = tmp_path / "chunks.jsonl"
        save_chunks(path, [ChunkRecord(
            chunk_id="d#1", doc_id="d", doc_type="sop", tenant_id="acme", title="t",
            category="c", effective_date="2026-01-01", text="text", token_count=1,
        )])
        assert load_chunks(path)[0].tenant_id == "acme"

        legacy = _legacy_line(load_chunks(path)[0].model_dump())
        path.write_text(json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8")
        assert "tenant_id" not in legacy
        assert load_chunks(path)[0].tenant_id == "default"


@pytest_asyncio.fixture
async def legacy(tmp_path):
    """模拟 v1.0 状态：jsonl 与 Qdrant payload 都没有 tenant_id。"""
    chunks = await chunk_dataset(_tenant_dataset(tmp_path))
    chunks_path, qdrant_path = tmp_path / "chunks.jsonl", tmp_path / "qdrant"
    legacy_lines = [_legacy_line(c.model_dump()) for c in chunks]
    chunks_path.write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in legacy_lines), encoding="utf-8",
    )
    embedder = CharNgramHashEmbedder()
    vectors = await embedder.embed([c.text for c in chunks])
    index = QdrantIndex(qdrant_path)
    index.ensure_collection(embedder.dim)
    index._client.upsert(COLLECTION, points=[
        models.PointStruct(id=_point_id(c.chunk_id), vector=vec, payload=line)
        for c, vec, line in zip(chunks, vectors, legacy_lines)
    ], wait=True)
    index.close()
    return SimpleNamespace(chunks=chunks, chunks_path=chunks_path, qdrant_path=qdrant_path)


def _points(qdrant_path: Path, *, with_vectors: bool = False):
    index = QdrantIndex(qdrant_path)
    try:
        return index.fetch_points(with_vectors=with_vectors)
    finally:
        index.close()


class TestTenantBackfill:
    """DoD：临时索引上背填后 point 数与向量不变、payload 含 tenant_id。"""

    async def test_check_mode_is_read_only(self, legacy):
        before = legacy.chunks_path.read_bytes()
        n = len(legacy.chunks)

        report = backfill_tenant(legacy.chunks_path, legacy.qdrant_path)  # 默认 apply=False

        assert report.applied is False and report.aligned and report.complete is False
        assert (report.jsonl_lines, report.distinct_chunk_ids, report.qdrant_points) == (n, n, n)
        assert report.dim == 256
        assert report.jsonl_needing_backfill == n and report.payload_needing_backfill == n
        assert legacy.chunks_path.read_bytes() == before
        assert all("tenant_id" not in (p.payload or {}) for p in _points(legacy.qdrant_path))

    async def test_apply_adds_tenant_and_keeps_points_and_vectors(self, legacy):
        n = len(legacy.chunks)
        before = {p.id: p.vector for p in _points(legacy.qdrant_path, with_vectors=True)}

        report = backfill_tenant(legacy.chunks_path, legacy.qdrant_path, apply=True)

        assert report.applied and report.complete
        assert report.jsonl_updated == n and report.payload_updated == n
        after = _points(legacy.qdrant_path, with_vectors=True)
        assert {p.id: p.vector for p in after} == before  # point 数与向量不变
        assert all(p.payload["tenant_id"] == "default" for p in after)
        assert {p.payload["chunk_id"] for p in after} == {c.chunk_id for c in legacy.chunks}  # 其余 payload 字段未被覆盖
        records = [json.loads(line) for line in legacy.chunks_path.read_text(encoding="utf-8").splitlines()]
        assert [r["tenant_id"] for r in records] == ["default"] * n
        assert [(r["chunk_id"], r["text"], r["token_count"]) for r in records] == [
            (c.chunk_id, c.text, c.token_count) for c in legacy.chunks
        ]
        assert [c.tenant_id for c in load_chunks(legacy.chunks_path)] == ["default"] * n
        assert not legacy.chunks_path.with_name("chunks.jsonl.tmp").exists()

        # 幂等：重复执行写入量为 0，文件字节不变
        snapshot = legacy.chunks_path.read_bytes()
        again = backfill_tenant(legacy.chunks_path, legacy.qdrant_path, apply=True)
        assert again.complete and again.jsonl_updated == 0 and again.payload_updated == 0
        assert legacy.chunks_path.read_bytes() == snapshot

    async def test_apply_only_fills_missing_and_keeps_existing_tenant(self, legacy):
        n = len(legacy.chunks)
        first = legacy.chunks[0].chunk_id
        lines = [json.loads(line) for line in legacy.chunks_path.read_text(encoding="utf-8").splitlines()]
        lines[0]["tenant_id"] = "acme"
        legacy.chunks_path.write_text(
            "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8",
        )
        index = QdrantIndex(legacy.qdrant_path)
        try:
            assert index.set_payload({"tenant_id": "acme"}, chunk_ids=[first]) == 1
        finally:
            index.close()

        report = backfill_tenant(legacy.chunks_path, legacy.qdrant_path, apply=True)

        assert report.complete
        assert report.jsonl_updated == n - 1 and report.payload_updated == n - 1
        tenant_by_id = {p.payload["chunk_id"]: p.payload["tenant_id"] for p in _points(legacy.qdrant_path)}
        assert tenant_by_id[first] == "acme"
        assert sum(1 for v in tenant_by_id.values() if v == "default") == n - 1

    async def test_apply_refuses_when_counts_misaligned(self, legacy):
        index = QdrantIndex(legacy.qdrant_path)
        try:
            index._client.delete(
                COLLECTION, points_selector=models.PointIdsList(points=[_point_id(legacy.chunks[0].chunk_id)]), wait=True,
            )
        finally:
            index.close()
        before = legacy.chunks_path.read_bytes()

        with pytest.raises(BackfillError, match="三量不相等"):
            backfill_tenant(legacy.chunks_path, legacy.qdrant_path, apply=True)

        assert legacy.chunks_path.read_bytes() == before  # 拒绝写入，jsonl 未被改动
        remaining = _points(legacy.qdrant_path)
        assert len(remaining) == len(legacy.chunks) - 1
        assert all("tenant_id" not in (p.payload or {}) for p in remaining)  # payload 也未被改动

    async def test_set_payload_targets_only_given_chunk_ids(self, legacy):
        first = legacy.chunks[0].chunk_id
        index = QdrantIndex(legacy.qdrant_path)
        try:
            assert index.set_payload({"tag": "one"}, chunk_ids=[first]) == 1
            assert index.set_payload({"tag": "none"}, chunk_ids=[]) == 0
            assert index.set_payload({"all": True}) == len(legacy.chunks)  # chunk_ids=None：全部 point
        finally:
            index.close()

        tagged = [p.payload["chunk_id"] for p in _points(legacy.qdrant_path) if p.payload.get("tag") == "one"]
        assert tagged == [first]
        assert all(p.payload.get("all") is True for p in _points(legacy.qdrant_path))

    async def test_cli_exit_codes_and_default_is_check(self, legacy, tmp_path, monkeypatch):
        data_dir = tmp_path / "data"
        (data_dir / "derived").mkdir(parents=True)
        chunks_path = data_dir / "derived" / "chunks.jsonl"
        chunks_path.write_bytes(legacy.chunks_path.read_bytes())
        monkeypatch.setattr(backfill, "get_settings", lambda: Settings(
            _env_file=None, llm_api_key="k", llm_base_url="http://x", rerank_api_key="k",
            data_dir=data_dir, qdrant_db_dir=legacy.qdrant_path,
        ))

        assert backfill.main([]) == 0  # 不带参数即只读核对
        assert all("tenant_id" not in json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines())
        assert backfill.main(["--check"]) == 0
        assert backfill.main(["--apply"]) == 0
        assert all(json.loads(line)["tenant_id"] == "default" for line in chunks_path.read_text(encoding="utf-8").splitlines())

        # 追加一条重复 chunk_id 的行 -> 三量不相等：核对与执行都返回 1，且拒绝写入
        with chunks_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_legacy_line(legacy.chunks[0].model_dump()), ensure_ascii=False) + "\n")
        snapshot = chunks_path.read_bytes()
        assert backfill.main(["--check"]) == 1
        assert backfill.main(["--apply"]) == 1
        assert chunks_path.read_bytes() == snapshot

    async def test_missing_chunks_file_is_a_clear_error(self, tmp_path):
        with pytest.raises(BackfillError, match="chunks.jsonl 不存在"):
            backfill_tenant(tmp_path / "nope.jsonl", tmp_path / "qdrant")

    async def test_retriever_close_releases_qdrant_and_is_idempotent(self, tmp_path):
        """进程级单例在退出前显式 close，避免解释器收尾时 QdrantClient.__del__ 告警。"""
        qdrant_path, chunks_path = tmp_path / "qdrant", tmp_path / "chunks.jsonl"
        await build_index("hash", raw_docs_dir=_tenant_dataset(tmp_path), qdrant_path=qdrant_path, chunks_path=chunks_path)
        retriever = HybridRetriever(
            settings=SETTINGS, embedder=CharNgramHashEmbedder(), reranker=None,
            qdrant_path=qdrant_path, chunks_path=chunks_path,
        ).load()
        assert retriever.qdrant.count() > 0
        assert await retriever.search("赔付", top_k=2)

        retriever.close()
        retriever.close()  # 可重复调用

        assert retriever.qdrant.count() == 0  # 句柄已关闭（count 在客户端关闭后安全返回 0）


def test_build_index_releases_retriever_path_lock(tmp_path, monkeypatch):
    """走查发现的生产序列：服务先应答检索（单例占锁）→ 上传+reindex 重开路径 500。

    修复后 build_index 先关闭检索器单例句柄再重建索引，同路径不再锁冲突。
    """
    import asyncio

    from app.retrieval import hybrid as hybrid_mod
    from app.retrieval.ingest import build_index

    qdrant_path, chunks_path = tmp_path / "qdrant", tmp_path / "data" / "derived" / "chunks.jsonl"
    seed = _tenant_dataset(tmp_path / "seed")  # 独立种子目录：raw_docs 不得与后续 ingest 目录重叠
    asyncio.run(build_index("hash", raw_docs_dir=seed,
                            qdrant_path=qdrant_path, chunks_path=chunks_path))
    settings = Settings(
        _env_file=None, llm_api_key="k", llm_base_url="http://x", rerank_api_key="k",
        data_dir=tmp_path / "data", raw_docs_dir=tmp_path / "data" / "raw_docs",
        qdrant_db_dir=qdrant_path, wiki_store_dir=tmp_path / "wiki_store",
    )
    monkeypatch.setattr(hybrid_mod, "get_settings", lambda: settings)

    hybrid_mod._build_and_load.cache_clear()
    retriever = hybrid_mod._build_and_load()  # 服务应答检索：单例占住路径锁
    assert retriever.qdrant.count() > 0

    summary = asyncio.run(build_index(  # 上传+reindex：先关句柄再重建，不应报路径锁冲突
        "hash", raw_docs_dir=seed,
        qdrant_path=qdrant_path, chunks_path=chunks_path))
    assert summary["points"] == summary["chunks"] > 0
    retriever.close()
