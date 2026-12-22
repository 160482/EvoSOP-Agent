"""FastAPI 异步接口与 SSE 流式推送（Mock 注入，离线可复现）。

使用 httpx 异步客户端测试 SSE 接口，
验证能按顺序收到 routing -> tool_call -> context_audit -> token -> done 事件流。

另覆盖：/api/wiki 目录与词条预览、/api/feedback 闭环沉淀、/api/docs/upload
（落盘 + Mock 编译 + hash 重建检索索引）、缺失字段 400 校验。
"""

import json

import httpx
import pytest
import pytest_asyncio

from app.agent import nodes as agent_nodes
from app.core.config import Settings
from app.core.llm import LLMUsage
from app.ingestion.wiki_store import WikiEntry, WikiStore, WIKI_INDEX_TOKEN_LIMIT
from tests.test_agent_graph import _patch_defaults
from tests.test_feedback_worker import MockSelectLLM

RAW_SOP = """---
doc_id: {doc_id}
doc_type: sop
title: {title}
category: 测试类目
version: v1
effective_date: 2026-12-17
---

# {title}

## 1. 规则
### 1.1 新上传的演示规则条款：API 上传链路验证。
"""


# ---------------------------------------------------------------------------
# 应用与客户端
# ---------------------------------------------------------------------------


@pytest.fixture
def app():
    from app.main import app as fastapi_app

    return fastapi_app


@pytest_asyncio.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def tmp_env(tmp_path, monkeypatch):
    """提供隔离的 Settings（tmp 目录）并注入到需要写盘的 API 模块。"""
    settings = Settings(
        llm_api_key="test-key", llm_base_url="http://localhost:9/v1",
        rerank_api_key="test-rerank", embedding_provider="hash",
        data_dir=tmp_path / "data", raw_docs_dir=tmp_path / "data" / "raw_docs",
        wiki_store_dir=tmp_path / "data" / "wiki_store",
        qdrant_db_dir=tmp_path / "data" / "qdrant_db",
    )
    settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
    return settings


# ---------------------------------------------------------------------------
# DoD：SSE 事件顺序（httpx 异步客户端）
# ---------------------------------------------------------------------------


async def _collect_sse(client: httpx.AsyncClient, payload: dict) -> list[dict]:
    events: list[dict] = []
    async with client.stream("POST", "/api/chat/stream", json=payload) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        buf = ""
        async for chunk in resp.aiter_text():
            buf += chunk
            while "\n\n" in buf:
                frame, buf = buf.split("\n\n", 1)
                frame = frame.strip()
                if frame.startswith("data:"):
                    events.append(json.loads(frame[5:].strip()))
    return events


class TestChatStreamSSE:
    async def test_event_order_dod(self, client, monkeypatch):
        """DoD：routing -> tool_call -> context_audit -> token -> done 顺序。"""
        _patch_defaults(monkeypatch, plan={
            "route": "rag", "wiki_topics": [], "rag_query": "申诉报错", "reason": "具体报错",
        })

        # 生成器引用 rag 路由实际加载的冷层切片（守卫校验通过）
        class DocCiteLLM:
            async def chat_stream(self, messages, **kw):
                yield "结论：按现行申诉流程处理。"
                yield "证据 [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: DocCiteLLM())

        events = await _collect_sse(client, {"question": "申诉单不存在报错怎么处理？"})
        types = [e["type"] for e in events]

        assert types[0] == "routing"
        assert types[-1] == "done"
        assert types.index("routing") < types.index("tool_call")
        assert types.index("tool_call") < types.index("context_audit")
        assert types.index("context_audit") < types.index("token")
        assert types.count("token") >= 2, "token 增量应多次推送"
        assert any(e["type"] == "guard" and e["report"]["verdict"] == "pass" for e in events)
        answer = [e["answer"] for e in events if e["type"] == "answer"]
        assert answer and answer[0].startswith("结论：")
        # routing 事件携带路由计划与目录
        assert events[0]["plan"]["route"] == "rag"
        # tool_call 事件携带工具明细
        tool_events = [e["event"] for e in events if e["type"] == "tool_call"]
        assert tool_events and tool_events[0]["tool"] == "search_rag" and tool_events[0]["ok"]

    async def test_routing_event_has_domain_fields(self, client, monkeypatch):
        """v1.1：routing 事件只增不改——新增 domains、domain_indexes_loaded、plan.domains、plan.fallback。

        断言：预选域至多 2 个、plan.domains 与实际加载一致且是预选的子集；no_domain 时强制 rag。
        """
        _patch_defaults(monkeypatch, plan={
            "route": "rag", "wiki_topics": [], "rag_query": "申诉报错", "reason": "具体报错",
        })

        class DocCiteLLM:
            async def chat_stream(self, messages, **kw):
                yield "结论：按现行申诉流程处理。"
                yield "证据 [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: DocCiteLLM())

        events = await _collect_sse(client, {"question": "申诉单不存在报错怎么处理？"})
        routing = events[0]

        assert routing["type"] == "routing"
        assert set(routing["plan"]) >= {"route", "domains", "wiki_topics", "rag_query", "reason", "adjusted", "fallback"}
        assert routing["plan"]["fallback"] in ("", "no_domain")
        assert isinstance(routing["domains"], list) and isinstance(routing["domain_indexes_loaded"], list)
        assert all(set(d) == {"domain_id", "score", "sort_order"} for d in routing["domains"])
        loaded = routing["domain_indexes_loaded"]
        assert len(loaded) <= 2 and set(routing["plan"]["domains"]) == set(loaded)
        assert set(loaded) <= {d["domain_id"] for d in routing["domains"]}
        if routing["plan"]["fallback"] == "no_domain":
            assert routing["plan"]["route"] == "rag" and loaded == []

    async def test_multiturn_history_accepted(self, client, monkeypatch):
        """带多轮历史的请求可正常完成（历史经掩码/预算管线进入组装器）。"""
        _patch_defaults(monkeypatch, plan={
            "route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观",
        })
        payload = {
            "question": "那超时48小时以内按多少赔？",
            "history": [
                {"role": "user", "content": "延迟发货赔付规则是什么？"},
                {"role": "assistant", "content": "按超时时长分级赔付 [Wiki:sop_logistics_delay]。"},
                {"role": "tool", "content": "[read_wiki] 已读取词条。", "name": "read_wiki",
                 "tool_call_id": "hist_1"},
            ],
        }
        events = await _collect_sse(client, payload)
        types = [e["type"] for e in events]
        assert types[0] == "routing" and types[-1] == "done"
        assert any(e["type"] == "answer" for e in events)

    async def test_internal_error_yields_error_event(self, client, monkeypatch):
        """链路异常 -> error 事件收尾，连接不悬挂。"""
        _patch_defaults(monkeypatch, plan={
            "route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观",
        })

        class BoomLLM:
            async def chat_stream(self, messages, **kw):
                raise RuntimeError("生成器爆炸")
                yield ""  # pragma: no cover —— 使本函数成为生成器

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: BoomLLM())
        events = await _collect_sse(client, {"question": "问"})
        types = [e["type"] for e in events]
        assert "error" in types and types[-1] == "done"
        err = [e for e in events if e["type"] == "error"][0]
        assert "生成器爆炸" in err["message"]

    async def test_done_event_carries_metrics(self, client, monkeypatch):
        """v1.1：done 事件附带末次生成尝试的 metrics（只增不改）。"""
        _patch_defaults(monkeypatch, plan={
            "route": "rag", "wiki_topics": [], "rag_query": "申诉报错", "reason": "具体报错",
        })

        class DocCiteLLM:
            async def chat_stream(self, messages, usage=None, **kw):
                usage.usage = LLMUsage(prompt_tokens=1200, completion_tokens=8, total_tokens=1208, cached_tokens=1024)
                yield "结论：按现行申诉流程处理。"
                yield "证据 [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: DocCiteLLM())
        events = await _collect_sse(client, {"question": "申诉单不存在报错怎么处理？"})
        done = events[-1]

        assert done["type"] == "done"
        metrics = done["metrics"]
        assert metrics["attempts"] == 1 and metrics["ttft_ms"] >= 0
        assert metrics["usage"]["prompt_tokens"] == 1200 and metrics["usage"]["cached_tokens"] == 1024
        assert metrics["output_tokens"] == 8

    async def test_error_path_done_has_no_metrics(self, client, monkeypatch):
        """生成失败 -> error 后的 done 不带 metrics，且序列化不报错。"""
        _patch_defaults(monkeypatch, plan={
            "route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观",
        })

        class BoomLLM:
            async def chat_stream(self, messages, **kw):
                raise RuntimeError("生成器爆炸")
                yield ""  # pragma: no cover —— 使本函数成为生成器

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: BoomLLM())
        events = await _collect_sse(client, {"question": "问"})

        assert events[-1] == {"type": "done"}
        assert all("metrics" not in e for e in events)


# ---------------------------------------------------------------------------
# /api/wiki
# ---------------------------------------------------------------------------


class TestWikiApi:
    async def test_index_lists_entries(self, client):
        resp = await client.get("/api/wiki")
        assert resp.status_code == 200
        data = resp.json()
        assert "# Wiki_Index" in data["index_md"]
        topics = [e["topic_id"] for e in data["entries"]]
        assert "sop_logistics_delay" in topics

    async def test_entry_preview(self, client):
        resp = await client.get("/api/wiki/sop_logistics_delay")
        assert resp.status_code == 200
        data = resp.json()
        assert data["topic_id"] == "sop_logistics_delay"
        assert "当前生效规则" in data["markdown"]
        assert any("触发条件" in c for c in data["cases"])  # 沉淀的判例可预览
        assert data["history_versions"] >= 1

    async def test_missing_entry_404(self, client):
        resp = await client.get("/api/wiki/ghost_topic")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /api/feedback
# ---------------------------------------------------------------------------


class TestFeedbackApi:
    async def test_submit_appends_case(self, client, monkeypatch, tmp_env):
        import app.api.feedback as feedback_api

        from tests.conftest import make_registry_store

        store = make_registry_store(tmp_env.wiki_store_dir)
        store.create(WikiEntry(
            topic_id="sop_logistics_delay", title="延迟发货判定与赔付规则",
            category="交易与履约", domain_id="logistics", last_updated="2026-11-01",
            active_sources=["sop_logistics_delay_v2"],
            current_rules="### 3.1 延迟发货赔付按超时分级执行。",
        ))
        store.index_path.write_text(
            "# Wiki_Index（域路由表）\n\n## 业务域（domain_id｜名称｜一句话范围｜关键词）\n"
            "- logistics｜物流履约｜发货时效\n\n## 全局红线（跨域硬约束，优先于域内规则；不可作为引用来源）\n"
            "- 已废止条款不得作为现行规则依据\n",
            encoding="utf-8",
        )
        worker = FeedbackWorkerForTest(store)
        monkeypatch.setattr(feedback_api, "get_worker", lambda: worker)

        resp = await client.post("/api/feedback", json={
            "question": "台风红色预警延迟发货申诉被驳回怎么办？",
            "answer": "补报不可抗力并上传红色预警凭证后原路退回。",
            "messages": [{"role": "user", "content": "申诉被驳回怎么办？"}],
            "note": "工单 TK-TEST 确认解决。",
            "topic_id": "sop_logistics_delay",
        })
        assert resp.status_code == 200
        report = resp.json()
        assert report["ok"] and report["action"] == "appended"
        assert "触发条件" in report["case_text"]
        assert any("触发条件" in c for c in store.read("sop_logistics_delay").cases)

    async def test_missing_topic_returns_report(self, client, monkeypatch, tmp_env):
        import app.api.feedback as feedback_api

        store = WikiStore(tmp_env.wiki_store_dir, index_token_limit=WIKI_INDEX_TOKEN_LIMIT)
        worker = FeedbackWorkerForTest(store)
        monkeypatch.setattr(feedback_api, "get_worker", lambda: worker)

        resp = await client.post("/api/feedback", json={
            "question": "问题", "topic_id": "ghost_topic",
        })
        assert resp.status_code == 200
        assert resp.json()["ok"] is False and "不存在" in resp.json()["reason"]


class FeedbackWorkerForTest:
    """轻量包装：直接复用 FeedbackWorker（Mock LLM 注入由实例 llm 提供）。"""

    def __init__(self, store):
        from app.feedback.worker import FeedbackWorker

        self._worker = FeedbackWorker(store=store, llm=MockSelectLLM())

    def __getattr__(self, name):
        return getattr(self._worker, name)


# ---------------------------------------------------------------------------
# /api/docs/upload
# ---------------------------------------------------------------------------


class TestDocsUpload:
    async def test_upload_compiles_and_reindexes(self, client, monkeypatch, tmp_env):
        import app.api.docs as docs_api
        from tests.conftest import make_registry_store

        class MockCompileLLM:
            fast_model = "mock-fast"

            async def chat_json(self, messages, model=None, max_tokens=0):
                user = messages[-1]["content"]
                if "（主题词条不存在" in user:
                    return {
                        "action": "create", "title": "演示上传规则", "category": "测试类目",
                        "current_rules_md": "### 1.1 新上传的演示规则条款：API 上传链路验证。",
                        "note": "create",
                    }
                return {
                    "action": "update", "title": "", "category": "",
                    "current_rules_md": "### 1.1 新上传的演示规则条款：API 上传链路验证。",
                    "note": "update",
                }

        store = make_registry_store(tmp_env.wiki_store_dir)
        store.build_root_index()
        compiler = docs_api.WikiCompiler(store, MockCompileLLM(), raw_docs_dir=tmp_env.raw_docs_dir)
        monkeypatch.setattr(docs_api, "get_settings", lambda: tmp_env)
        monkeypatch.setattr(docs_api, "get_compiler", lambda: compiler)

        # frontmatter 声明 domain_id（词面预选会命中开放平台，但声明优先）
        doc = RAW_SOP.format(doc_id="sop_demo_upload_v1", title="演示上传规则").replace(
            "effective_date: 2026-12-17\n", "effective_date: 2026-12-17\ndomain_id: open_platform\n",
        )
        resp = await client.post(
            "/api/docs/upload",
            files={"file": ("sop_demo_upload_v1.md", doc.encode("utf-8"), "text/markdown")},
            data={"reindex": "true"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["doc_id"] == "sop_demo_upload_v1"
        assert data["compile_action"] == "create"
        assert data["index_tokens"] > 0
        # 落盘 + 词条创建 + 检索索引重建（hash provider 离线）
        assert (tmp_env.raw_docs_dir / "sop" / "sop_demo_upload_v1.md").exists()
        assert store.exists("sop_demo_upload")
        assert data["reindex"] is not None and data["reindex"]["chunks"] >= 1
        assert data["reindex"]["provider"] == "hash"
        assert data["domain_id"] == "open_platform"  # frontmatter 声明的业务域

    async def test_upload_reports_domain_in_hierarchical_store(self, client, monkeypatch, tmp_env, registry_store):
        """v1.1：分层布局下响应带 domain_id；无法定域的文档 compile_action=failed。"""
        import app.api.docs as docs_api

        class MockCompileLLM:
            fast_model = "mock-fast"

            async def chat_json(self, messages, model=None, max_tokens=0):
                return {
                    "action": "create", "title": "演示上传规则", "category": "测试类目",
                    "current_rules_md": "### 1.1 新上传的演示规则条款：API 上传链路验证。",
                    "note": "create",
                }

        registry_store.build_root_index()
        compiler = docs_api.WikiCompiler(registry_store, MockCompileLLM(), raw_docs_dir=tmp_env.raw_docs_dir)
        monkeypatch.setattr(docs_api, "get_settings", lambda: tmp_env)
        monkeypatch.setattr(docs_api, "get_compiler", lambda: compiler)

        async def upload(doc_id: str, extra_fm: str = "", title: str = "演示上传规则",
                         rule: str = "新上传的演示规则条款：API 上传链路验证") -> dict:
            doc = RAW_SOP.format(doc_id=doc_id, title=title).replace(
                "effective_date: 2026-12-17\n", f"effective_date: 2026-12-17\n{extra_fm}"
            ).replace("新上传的演示规则条款：API 上传链路验证", rule)
            resp = await client.post(
                "/api/docs/upload",
                files={"file": (f"{doc_id}.md", doc.encode("utf-8"), "text/markdown")},
                data={"reindex": "false"},
            )
            assert resp.status_code == 200
            return resp.json()

        # 正文含 "API" 会被词面预选到开放平台域，但 frontmatter 声明的域优先
        declared = await upload("sop_demo_declared_v1", "domain_id: payment\n")
        assert declared["compile_action"] == "create" and declared["domain_id"] == "payment"
        assert registry_store.read("sop_demo_declared").domain_id == "payment"

        orphan = await upload(  # 词面与任何域都不重叠，模型也未选域
            "sop_demo_orphan_v1", title="咖啡豆采购验收标准", rule="生豆含水率须低于 12%",
        )
        assert orphan["compile_action"] == "failed" and orphan["domain_id"] == ""
        assert not registry_store.exists("sop_demo_orphan")

    async def test_upload_rejects_missing_metadata(self, client, monkeypatch, tmp_env):
        import app.api.docs as docs_api

        monkeypatch.setattr(docs_api, "get_settings", lambda: tmp_env)
        bad = "# 无 frontmatter 的文档\n"
        resp = await client.post(
            "/api/docs/upload",
            files={"file": ("bad.md", bad.encode("utf-8"), "text/markdown")},
        )
        assert resp.status_code == 400
        assert "frontmatter" in resp.json()["detail"]

    async def test_upload_rejects_bad_doc_type(self, client, monkeypatch, tmp_env):
        import app.api.docs as docs_api

        monkeypatch.setattr(docs_api, "get_settings", lambda: tmp_env)
        bad = RAW_SOP.format(doc_id="sop_x_v1", title="X").replace("doc_type: sop", "doc_type: memo")
        resp = await client.post(
            "/api/docs/upload",
            files={"file": ("sop_x_v1.md", bad.encode("utf-8"), "text/markdown")},
        )
        assert resp.status_code == 400
        assert "doc_type" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# 基础端点
# ---------------------------------------------------------------------------


class TestBasics:
    async def test_health(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    async def test_root_lists_api(self, client):
        resp = await client.get("/")
        assert resp.status_code == 200
        api = resp.json()["api"]
        assert "/api/chat/stream" in api["chat_stream_sse"]


# ---------------------------------------------------------------------------
# 引用角标原文回溯 GET /api/chunks/{chunk_id}
# ---------------------------------------------------------------------------


class TestChunkLookup:
    async def test_chunk_found(self, client):
        from urllib.parse import quote

        resp = await client.get(f"/api/chunks/{quote('sop_logistics_delay_v2#sec:1')}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["chunk_id"] == "sop_logistics_delay_v2#sec:1"
        assert body["doc_id"] == "sop_logistics_delay_v2"
        assert body["text"]

    async def test_chunk_not_found_404(self, client):
        resp = await client.get("/api/chunks/no_such_doc#sec:99")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# v1.1：tenant_id 校验、/api/wiki 的域与红线、域子索引接口
# ---------------------------------------------------------------------------


class TestV11Api:
    """DoD：未知 tenant_id 返回 422；/api/wiki 返回 7 个域与红线；未知域返回 404。"""

    async def test_unknown_tenant_id_rejected_with_422(self, client):
        resp = await client.post("/api/chat/stream", json={"question": "问", "tenant_id": "acme"})

        assert resp.status_code == 422
        errors = resp.json()["detail"]
        assert any(e["loc"][-1] == "tenant_id" for e in errors)

    async def test_default_tenant_id_accepted_implicitly_and_explicitly(self, client, monkeypatch):
        _patch_defaults(monkeypatch, plan={
            "route": "rag", "wiki_topics": [], "rag_query": "申诉报错", "reason": "具体报错",
        })

        class DocCiteLLM:
            async def chat_stream(self, messages, **kw):
                yield "结论：按现行申诉流程处理。"
                yield "证据 [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: DocCiteLLM())
        for payload in ({"question": "问"}, {"question": "问", "tenant_id": "default"}):
            events = await _collect_sse(client, payload)
            assert events[-1]["type"] == "done"

    async def test_wiki_index_lists_seven_domains_and_redlines(self, client):
        resp = await client.get("/api/wiki")
        assert resp.status_code == 200
        data = resp.json()

        domains = data["domains"]
        assert len(domains) == 7
        assert [d["sort_order"] for d in domains] == sorted(d["sort_order"] for d in domains)
        assert data["redlines"] and all(isinstance(r, str) and r for r in data["redlines"])
        ids = [d["domain_id"] for d in domains]
        assert sum(d["entry_count"] for d in domains) == len(data["entries"])
        # 词条挂在某个已注册的域下，且带 tenant_id
        assert all(e["domain_id"] in ids and e["tenant_id"] == "default" for e in data["entries"])

    async def test_entry_preview_carries_domain_and_tenant(self, client):
        resp = await client.get("/api/wiki/sop_logistics_delay")
        assert resp.status_code == 200
        data = resp.json()
        assert data["domain_id"] == "logistics" and data["tenant_id"] == "default"

    async def test_domain_index_endpoint_returns_sub_index(self, client):
        resp = await client.get("/api/wiki/domains/logistics")
        assert resp.status_code == 200
        data = resp.json()

        index_resp = await client.get("/api/wiki")
        logistics = next(d for d in index_resp.json()["domains"] if d["domain_id"] == "logistics")
        assert data["domain_id"] == "logistics" and data["name"] == logistics["name"] == "物流履约"
        assert data["entry_count"] == logistics["entry_count"] > 0
        assert 0 < data["index_tokens"] <= 1000  # 域子索引限额 1,000 tokens
        assert "sop_logistics_delay" in data["index_md"]

    async def test_unknown_domain_returns_404(self, client):
        resp = await client.get("/api/wiki/domains/no_such_domain")

        assert resp.status_code == 404
        assert "业务域不存在" in resp.json()["detail"]
