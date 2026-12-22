"""LangGraph 排障推理状态机单元测试（Mock LLM / Mock 工具，离线可复现）。

覆盖面（对应 DoD）：
- 三类路由分支（宏观 wiki / 报错 rag / 多跳 both）执行路径正确；
- sanitize_plan 确定性纠偏（无效 topic 剔除、空查询回退、无主题降级）；
- 路由 LLM 故障降级双引擎，不阻塞推理；
- 工具失败降级记录事件，状态机仍可完成；
- Assembler 接入（XML 标签、审计账单、预算校验）与 Generator 流式产出；
- astream_events 事件顺序：routing -> tool_call -> context_audit -> token -> done。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import nodes as agent_nodes
from app.agent.graph import EvoSopAgent, build_graph
from app.agent.nodes import RouterPlan, sanitize_plan
from app.agent.state import AgentState
from app.agent.tools import cap_tool_obs, read_wiki, render_wiki_text
from app.context_engine.assembler import WarmWikiItem
from app.core.llm import LLMError, LLMUsage
from app.core.tokens import count_tokens
from app.ingestion.wiki_store import WikiEntry, WikiStore

VALID_TOPICS = {"logistics": {"sop_logistics_delay", "sop_aftersales_refund_only"}}


# ---------------------------------------------------------------------------
# Mock LLM 与 Mock 工具
# ---------------------------------------------------------------------------


class MockRouterLLM:
    """确定性路由决策（chat_json 契约）。"""

    fast_model = "mock-fast"

    def __init__(self, plan: dict, calls: list | None = None):
        self.plan = plan
        self.calls = calls if calls is not None else []

    async def chat_json(self, messages, model=None, max_tokens=0):
        self.calls.append(messages[-1]["content"])
        return self.plan


class FailingRouterLLM:
    fast_model = "mock-fast"

    async def chat_json(self, messages, model=None, max_tokens=0):
        raise LLMError("路由 LLM 不可用")


class MockStreamLLM:
    """流式生成 Mock：按固定块产出（chat_stream 契约：OpenAI dict 消息）。"""

    def __init__(self, chunks: list[str] | None = None):
        self.chunks = chunks or [
            "结论：延迟发货按超时时长分级赔付。",
            "超时超过72小时按实付金额10%赔付 [Wiki:sop_logistics_delay]。",
        ]

    async def chat_stream(self, messages, **kwargs):
        assert messages, "final_messages 不能为空"
        assert messages[0]["role"] == "system"
        for chunk in self.chunks:
            yield chunk


def _make_wiki_item() -> WarmWikiItem:
    return WarmWikiItem(
        topic_id="sop_logistics_delay", title="延迟发货判定与赔付规则",
        text="### 3.1 延迟发货赔付按超时分级执行。", date="2026-11-01",
    )


async def stub_read_wiki(topic_id: str, store=None):
    return _make_wiki_item(), f"[read_wiki] topic={topic_id}：正文若干。"


def _patch_defaults(monkeypatch, *, plan: dict, router_llm=None) -> None:
    """统一打桩：路由 LLM / 生成 LLM / 双引擎工具。"""
    monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: router_llm or MockRouterLLM(plan))
    monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: MockStreamLLM())

    async def stub_search_rag(query, top_k=None, settings=None):
        from app.retrieval.hybrid_types import RetrievalHit

        hit = RetrievalHit(
            chunk_id=f"sop_demo_01#sec:1", doc_id="sop_demo_01", doc_type="sop",
            title="演示条款", category="物流履约", effective_date="2026-03-01",
            text="延迟发货申诉需在 15 日内提交，路径：商家后台 -> 交易管理。",
            token_count=30, score=0.91, rrf_score=0.05,
        )
        return [hit], f"[search_rag] query={query!r} 命中 1 条。"

    monkeypatch.setattr(agent_nodes, "read_wiki", stub_read_wiki)
    monkeypatch.setattr(agent_nodes, "search_rag", stub_search_rag)


# ---------------------------------------------------------------------------
# sanitize_plan 确定性纠偏
# ---------------------------------------------------------------------------


class TestSanitizePlan:
    def test_filters_invalid_topics(self):
        plan = RouterPlan(route="wiki", wiki_topics=["sop_logistics_delay", "不存在的主题"], rag_query="")
        out = sanitize_plan(plan, "问", VALID_TOPICS)
        assert out.wiki_topics == ["sop_logistics_delay"]
        assert out.adjusted is True and out.route == "wiki"

    def test_wiki_without_valid_topic_falls_back_to_rag(self):
        plan = RouterPlan(route="wiki", wiki_topics=["ghost_topic"], rag_query="延迟发货赔付")
        out = sanitize_plan(plan, "延迟发货怎么赔？", VALID_TOPICS)
        assert out.route == "rag" and out.rag_query == "延迟发货赔付" and out.adjusted

    def test_wiki_without_anything_falls_back_to_both(self):
        plan = RouterPlan(route="wiki", wiki_topics=[], rag_query="")
        out = sanitize_plan(plan, "这是什么问题？", VALID_TOPICS)
        assert out.route == "both" and out.rag_query == "这是什么问题？" and out.adjusted

    def test_rag_empty_query_backfills_question(self):
        plan = RouterPlan(route="rag", wiki_topics=[], rag_query="  ")
        out = sanitize_plan(plan, "申诉单不存在的报错", VALID_TOPICS)
        assert out.route == "rag" and out.rag_query == "申诉单不存在的报错" and out.adjusted

    def test_both_without_topics_degrades_to_rag(self):
        plan = RouterPlan(route="both", wiki_topics=[], rag_query="报错")
        out = sanitize_plan(plan, "报错", VALID_TOPICS)
        assert out.route == "rag" and out.adjusted

    def test_clean_plan_untouched(self):
        plan = RouterPlan(
            route="both", domains=["logistics"], wiki_topics=["sop_logistics_delay"], rag_query="赔付", reason="ok",
        )
        out = sanitize_plan(plan, "问", VALID_TOPICS)
        assert out == plan and out.adjusted is False


# ---------------------------------------------------------------------------
# Router / Tools 节点行为
# ---------------------------------------------------------------------------


class TestRouterNode:
    async def test_router_emits_plan_and_index(self, monkeypatch):
        seen: list = []
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观"},
            seen,
        ))
        state: AgentState = {"question": "延迟发货怎么赔？", "chat_history": []}
        out = await agent_nodes.router_node(state)
        assert out["plan"].route == "wiki" and out["plan"].adjusted is False
        assert "Wiki_Index" in out["wiki_index"] or "wiki_index" in out["wiki_index"]
        # 热上下文目录已注入路由提示
        assert any("wiki_index" in c for c in seen)

    async def test_router_falls_back_to_both_on_llm_error(self, monkeypatch):
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: FailingRouterLLM())
        state: AgentState = {"question": "报错处理", "chat_history": []}
        out = await agent_nodes.router_node(state)
        assert out["plan"].route == "both"
        assert out["plan"].rag_query == "报错处理" and out["plan"].adjusted


class TestToolsNode:
    async def test_wiki_branch_executes_read_wiki_only(self, monkeypatch):
        rag_calls: list = []
        wiki_item = _make_wiki_item()

        async def stub_search(query, top_k=None, settings=None):
            rag_calls.append(query)
            return [], "obs"

        async def stub_read(topic_id, store=None):
            return wiki_item, f"[read_wiki] topic={topic_id}"

        monkeypatch.setattr(agent_nodes, "read_wiki", stub_read)
        monkeypatch.setattr(agent_nodes, "search_rag", stub_search)
        state: AgentState = {
            "question": "赔付比例", "chat_history": [],
            "plan": RouterPlan(route="wiki", wiki_topics=["sop_logistics_delay"]),
        }
        out = await agent_nodes.tools_node(state)
        assert rag_calls == []
        assert [w.topic_id for w in out["loaded_wikis"]] == ["sop_logistics_delay"]
        assert out["rag_chunks"] == []
        assert [ev.tool for ev in out["tool_events"]] == ["read_wiki"]
        assert all(ev.ok for ev in out["tool_events"])
        assert out["chat_history"][0].name == "read_wiki"

    async def test_rag_branch_executes_search_only(self, monkeypatch):
        from app.retrieval.hybrid_types import RetrievalHit

        read_calls: list = []
        hit = RetrievalHit(
            chunk_id="sop_demo_01#sec:1", doc_id="sop_demo_01", doc_type="sop",
            title="演示条款", category="物流履约", effective_date="2026-03-01",
            text="延迟发货申诉需在 15 日内提交。", token_count=30,
            score=0.91, rrf_score=0.05,
        )

        async def stub_read(topic_id, store=None):
            read_calls.append(topic_id)
            return _make_wiki_item(), "obs"

        async def stub_search(query, top_k=None, settings=None):
            return [hit], f"[search_rag] query={query!r} 命中 1 条。"

        monkeypatch.setattr(agent_nodes, "read_wiki", stub_read)
        monkeypatch.setattr(agent_nodes, "search_rag", stub_search)
        state: AgentState = {
            "question": "报错", "chat_history": [],
            "plan": RouterPlan(route="rag", rag_query="申诉单不存在 报错"),
        }
        out = await agent_nodes.tools_node(state)
        assert read_calls == []
        assert len(out["rag_chunks"]) == 1
        assert [ev.tool for ev in out["tool_events"]] == ["search_rag"]
        assert out["chat_history"][0].name == "search_rag"
        # 观测携带来源 id（观测掩码折叠占位符需要）
        assert out["chat_history"][0].additional_kwargs.get("source_ids")

    async def test_tool_failure_degrades_and_records(self, monkeypatch):
        async def failing_read(topic_id, store=None):
            raise FileNotFoundError("Wiki 词条不存在")

        monkeypatch.setattr(agent_nodes, "read_wiki", failing_read)
        state: AgentState = {
            "question": "问", "chat_history": [],
            "plan": RouterPlan(route="wiki", wiki_topics=["ghost_topic"]),
        }
        out = await agent_nodes.tools_node(state)
        assert out["loaded_wikis"] == []
        ev = out["tool_events"][0]
        assert ev.ok is False and "不存在" in ev.error
        assert "执行失败" in out["chat_history"][0].content


# ---------------------------------------------------------------------------
# 状态机端到端（Mock 注入）
# ---------------------------------------------------------------------------


class TestGraphFlow:
    def _graph(self) -> EvoSopAgent:
        return EvoSopAgent(graph=build_graph())

    async def test_wiki_route_end_to_end(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观规则"})
        result = await self._graph().run("延迟发货赔付比例是多少？")

        assert result.plan.route == "wiki"
        assert result.executed_tools == ["read_wiki"]
        assert result.answer.startswith("结论：")
        assert "[Wiki:sop_logistics_delay]" in result.answer
        # 审计账单：总预算严格不超、热层为 System+Index
        assert result.context_audit.total_tokens <= result.context_audit.budget == 16384
        assert result.context_audit.layer_breakdown.hot > 0

    async def test_rag_route_end_to_end(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "rag", "wiki_topics": [], "rag_query": "申诉单不存在 报错", "reason": "具体报错"})
        result = await self._graph().run("申诉提示报错怎么办？")

        assert result.executed_tools == ["search_rag"]
        assert len(result.tool_events) == 1
        assert result.context_audit.layer_breakdown.cold > 0

    async def test_both_route_dual_engine(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "地址填错 赔付", "reason": "多跳"})
        result = await self._graph().run("地址填错导致的延迟发货怎么赔？")

        assert result.executed_tools == ["read_wiki", "search_rag"]
        assert len(result.tool_events) == 2
        assert result.context_audit.layer_breakdown.warm > 0
        assert result.context_audit.layer_breakdown.cold > 0

    async def test_event_stream_order(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "赔付", "reason": "多跳"})
        types_seen: list[str] = []
        async for event in self._graph().astream_events("地址填错怎么赔？"):
            etype = event["type"]
            if etype == "token":
                if "token" not in types_seen:
                    types_seen.append("token")
            elif etype in ("routing", "tool_call", "context_audit", "done"):
                types_seen.append(etype)
        # 关键顺序：routing -> tool_call -> context_audit -> token -> done
        assert types_seen.index("routing") < types_seen.index("tool_call")
        assert types_seen.index("tool_call") < types_seen.index("context_audit")
        assert types_seen.index("context_audit") < types_seen.index("token")
        assert types_seen[-1] == "done"

    async def test_context_messages_structure(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "赔付", "reason": "多跳"})
        captured: dict = {}

        class CaptureLLM(MockStreamLLM):
            async def chat_stream(self, messages, **kwargs):
                captured["messages"] = messages
                async for chunk in super().chat_stream(messages, **kwargs):
                    yield chunk

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: CaptureLLM())
        await self._graph().run("地址填错怎么赔？")

        messages = captured["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"].startswith("你是云溯商城运营排障工作台")
        assert "<wiki_index>" in messages[0]["content"]
        warm = [m for m in messages if "<wiki_knowledge>" in m["content"]]
        cold = [m for m in messages if "<retrieved_evidence" in m["content"]]
        assert warm and cold  # 双引擎素材分别进入温/冷 XML 沙盒
        # 工具轨迹进入历史层（wire 层折叠为带前缀的 user 轮）
        assert any("[工具观测 | 工具: read_wiki]" in m["content"] for m in messages)
        assert messages[-1] == {"role": "user", "content": "地址填错怎么赔？"}  # 当前问题固定在末尾


# ---------------------------------------------------------------------------
# v1.1：done.metrics（首 token 延迟 / usage / 尝试次数 / 输出 tokens）
# ---------------------------------------------------------------------------


class TestGenerationMetrics:
    """DoD：守卫重试一次 -> attempts == 2 且 metrics 取末次尝试；SSE 顺序不变。"""

    def _graph(self) -> EvoSopAgent:
        return EvoSopAgent(graph=build_graph())

    async def test_done_event_carries_metrics_of_single_attempt(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观规则"})
        events = [e async for e in self._graph().astream_events("延迟发货赔付比例是多少？")]
        done = events[-1]
        answer = [e["answer"] for e in events if e["type"] == "answer"][0]

        assert done["type"] == "done" and set(done) == {"type", "metrics"}
        metrics = done["metrics"]
        assert metrics["attempt"] == metrics["attempts"] == 1
        assert metrics["ttft_ms"] is not None and metrics["ttft_ms"] >= 0
        assert metrics["first_token_ms"] is None  # Mock 不经过 LLM 客户端：无首增量计时，保持 None
        assert metrics["usage"] is None  # Mock 未报告 usage：保持 None 而非编造
        assert metrics["output_tokens"] == metrics["output_tokens_total"] == count_tokens(answer)

    async def test_run_result_exposes_metrics(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "rag", "wiki_topics": [], "rag_query": "申诉单不存在", "reason": "报错"})

        class DocCiteLLM:
            async def chat_stream(self, messages, usage=None, **kw):
                yield "结论：按现行申诉流程处理。"
                yield "证据 [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: DocCiteLLM())
        result = await self._graph().run("申诉提示报错怎么办？")

        assert result.guard_report.verdict == "pass"
        assert result.metrics is not None and result.metrics.attempts == 1
        assert result.metrics.output_tokens == count_tokens(result.answer)

    async def test_guard_retry_reports_last_attempt_and_accumulates_output(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "赔付", "reason": "多跳"})
        first_answer = "结论 [Wiki:ghost_topic]。"

        class FixableLLM:
            calls = 0

            async def chat_stream(self, messages, usage=None, **kw):
                FixableLLM.calls += 1
                if FixableLLM.calls == 1:
                    yield first_answer
                    return
                usage.first_token_ms = 8.5  # 由 LLM 客户端在首个增量帧记录
                usage.usage = LLMUsage(prompt_tokens=900, completion_tokens=12, total_tokens=912, cached_tokens=768)
                yield "结论：超时超72小时按10%赔付 [Wiki:sop_logistics_delay] [Doc:sop_demo_01#sec:1]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: FixableLLM())
        events = [e async for e in self._graph().astream_events("地址填错怎么赔？")]

        assert FixableLLM.calls == 2
        types = [e["type"] for e in events]
        assert types[-1] == "done"  # 事件顺序不变：done 仍是最后一帧
        # 既有契约不变：answer（生成）先于 guard（裁决），重试后再来一轮
        assert types.count("answer") == 2 and types.count("guard") == 2
        assert [e["report"]["verdict"] for e in events if e["type"] == "guard"] == ["retry", "pass"]
        metrics = events[-1]["metrics"]
        assert metrics["attempt"] == metrics["attempts"] == 2
        assert metrics["usage"] == LLMUsage(
            prompt_tokens=900, completion_tokens=12, total_tokens=912, cached_tokens=768,
        ).model_dump()
        assert metrics["output_tokens"] == 12  # 末次尝试，usage 优先于 tiktoken 估算
        assert metrics["first_token_ms"] == 8.5  # 首个流式增量（含推理内容）的延迟，与首正文 token 的 ttft_ms 并存
        assert metrics["output_tokens_total"] == 12 + count_tokens(first_answer)  # 含被守卫否决的首次生成

    async def test_guard_refusal_keeps_metrics_of_last_generation(self, monkeypatch):
        """重试耗尽后守卫直接写拒答模板：metrics 仍取末次生成尝试。"""
        _patch_defaults(monkeypatch, plan={"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观"})
        fake = "结论：按 5% 上不封顶赔付 [Wiki:ghost_topic] [Doc:fake_doc#x]。"

        class PoisonedLLM:
            async def chat_stream(self, messages, usage=None, **kw):
                yield fake

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: PoisonedLLM())
        result = await self._graph().run("延迟发货怎么赔？")

        assert result.guard_report.verdict == "refuse"
        assert result.metrics is not None
        assert result.metrics.attempts == 2
        assert result.metrics.output_tokens == count_tokens(fake)
        assert result.metrics.output_tokens_total == 2 * count_tokens(fake)


# ---------------------------------------------------------------------------
# 工具原语直测（真实 WikiStore，临时目录）
# ---------------------------------------------------------------------------


class TestToolPrimitives:
    async def test_read_wiki_renders_rules_and_cases(self, registry_store):
        store = registry_store
        store.create(WikiEntry(
            topic_id="sop_logistics_delay", title="延迟发货判定与赔付规则",
            category="物流履约", domain_id="logistics", last_updated="2026-11-01",
            active_sources=["sop_logistics_delay_v2"],
            current_rules="### 3.2 超时 48 小时以内按实付金额 3% 赔付。",
            cases=["[2026-11-01] 触发条件：揽收48h无轨迹 -> 处置：视同延迟发货。"],
        ))
        item, obs = await read_wiki("sop_logistics_delay", store=store)
        assert item.topic_id == "sop_logistics_delay" and "3% 赔付" in item.text
        assert "【实战判例】" in item.text
        assert item.date == "2026-11-01"
        assert "[read_wiki]" in obs and "3% 赔付" in obs

    async def test_read_wiki_excludes_revisions(self, registry_store):
        store = registry_store
        store.create(WikiEntry(
            topic_id="sop_demo", title="演示", category="演示", domain_id="logistics",
            last_updated="2026-11-01", current_rules="现行规则。",
            revisions=["已废止：旧 5% 标准。"],
        ))
        item, _ = await read_wiki("sop_demo", store=store)
        assert "旧 5% 标准" not in item.text  # 已废止条款不进入推理上下文

    def test_render_wiki_text_empty_rules(self):
        entry = WikiEntry(topic_id="sop_empty", title="空", category="演示", last_updated="2026-11-01")
        assert render_wiki_text(entry) == ""

    def test_cap_tool_obs_truncates(self):
        text = "延迟发货赔付规则内容。" * 3000
        capped = cap_tool_obs(text, cap=200)
        assert "已截断" in capped
        from app.core.tokens import count_tokens
        assert count_tokens(capped) < 260  # 截断说明本身计入但保持上限邻域

    async def test_search_rag_default_topk_follows_tier(self, monkeypatch):
        """v1.1：未显式传 top_k 时取档位的 RAG Top-K（32k：12，64k：15）。"""
        import app.agent.tools as agent_tools
        from app.core.config import Settings

        seen: dict[str, int] = {}

        async def fake_hybrid_search(query, top_k=5):
            seen["top_k"] = top_k
            return []

        monkeypatch.setattr(agent_tools._hybrid, "search_rag", fake_hybrid_search)
        for profile, expected in (("32k", 12), ("64k", 15)):
            settings = Settings(
                _env_file=None,  # 隔离本地 .env 的预算键（否则会被强制为 custom 档）
                llm_api_key="k", llm_base_url="http://x", rerank_api_key="k",
                context_profile=profile, llm_context_window=262144,
            )
            await agent_tools.search_rag("查询", settings=settings)
            assert seen["top_k"] == expected

    def test_cap_tool_obs_default_follows_tier(self, monkeypatch):
        """v1.1：观测上限缺省取档位值（16k：4,000，64k：7,052）。"""
        import app.agent.tools as agent_tools
        from app.core.config import Settings
        from app.core.tokens import count_tokens

        text = "延迟发货赔付规则内容。" * 1500  # 远超任何档位的观测上限
        for profile, cap in (("16k", 4000), ("64k", 7052)):
            settings = Settings(
                _env_file=None,  # 隔离本地 .env 的预算键（否则会被强制为 custom 档）
                llm_api_key="k", llm_base_url="http://x", rerank_api_key="k",
                context_profile=profile, llm_context_window=262144,
            )
            monkeypatch.setattr(agent_tools, "get_settings", lambda s=settings: s)

            capped = agent_tools.cap_tool_obs(text)

            assert "已截断" in capped
            assert count_tokens(capped) < cap  # 截到上限的 90% 再附说明，必然低于上限


# ---------------------------------------------------------------------------
# 自定义线性小图冒烟（节点可独立装配）
# ---------------------------------------------------------------------------


class TestBuildGraph:
    def test_build_graph_linear_topology(self, monkeypatch):
        _patch_defaults(monkeypatch, plan={"route": "rag", "wiki_topics": [], "rag_query": "报错", "reason": "单跳"})
        graph = build_graph()
        nodes = {n for n in graph.get_graph().nodes}
        assert {"router", "tools", "assemble", "generate"}.issubset(nodes)


# ---------------------------------------------------------------------------
# v1.1：分层布局下的 Router 契约
# ---------------------------------------------------------------------------

# 预选：logistics 0.5、payment 0.1；open_platform 得分为 0 不进入候选
ROUTER_QUESTION = "延迟发货赔付和提现失败"


def _seeded_store(store: WikiStore, mk_entry) -> WikiStore:
    """三域注册表 + 每域一个词条 + 根索引与子索引。"""
    store.build_root_index()
    store.create(mk_entry("sop_logistics_delay", domain_id="logistics"))
    store.create(mk_entry(
        "sop_payment_withdraw", domain_id="payment", title="商家提现规则", category="支付结算",
        current_rules="### 4. 单日提现上限为 50 万元。",
    ))
    store.create(mk_entry(
        "sop_api_gateway", domain_id="open_platform", title="开放平台 API 网关限流规则",
        category="账号与安全", current_rules="### 4. 单应用限流阈值 60 QPS。",
    ))
    for domain in store.domains():
        store.build_domain_index(domain)
    return store


class TestSanitizePlanDomains:
    BY_DOMAIN = {"logistics": {"sop_logistics_delay"}, "payment": {"sop_payment_withdraw"}}

    def test_topic_outside_selected_domains_is_removed(self):
        plan = RouterPlan(route="wiki", wiki_topics=["sop_logistics_delay", "sop_api_gateway"])

        out = sanitize_plan(plan, ROUTER_QUESTION, self.BY_DOMAIN)

        assert out.wiki_topics == ["sop_logistics_delay"] and out.adjusted is True
        assert out.domains == ["logistics", "payment"]  # 缺省取预选名次

    def test_domains_come_from_code_not_model(self):
        plan = RouterPlan(
            route="wiki", domains=["open_platform", "logistics", "payment"],
            wiki_topics=["sop_logistics_delay"],
        )

        out = sanitize_plan(plan, ROUTER_QUESTION, self.BY_DOMAIN)

        assert out.domains == ["logistics", "payment"] and out.adjusted is True

    def test_all_topics_outside_domain_degrades_to_rag(self):
        plan = RouterPlan(route="both", wiki_topics=["sop_api_gateway"], rag_query="网关 429")

        out = sanitize_plan(plan, ROUTER_QUESTION, self.BY_DOMAIN)

        assert out.route == "rag" and out.wiki_topics == [] and out.adjusted is True

    def test_single_domain_mapping_yields_preselect_order(self):
        plan = RouterPlan(route="wiki", wiki_topics=["sop_logistics_delay"])

        out = sanitize_plan(plan, ROUTER_QUESTION, VALID_TOPICS)

        # 未显式传 domains：取 valid_topics 的键序（预选名次）；补齐 domains 属于代码纠偏
        assert out.domains == ["logistics"] and out.fallback == ""
        assert out.route == "wiki" and out.wiki_topics == plan.wiki_topics
        assert out.adjusted is True  # plan.domains 为空 -> 由代码按键序补齐并标记 adjusted


class TestHierarchicalRouter:
    async def test_prompt_has_root_index_and_at_most_two_domain_indexes_in_one_call(
        self, registry_store, mk_entry, monkeypatch
    ):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        seen: list = []
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "提现失败 重试", "reason": "多跳"},
            seen,
        ))

        out = await agent_nodes.router_node({"question": ROUTER_QUESTION, "chat_history": []})

        assert len(seen) == 1  # LLM 调用恰为 1 次，不新增跳数
        prompt = seen[0]
        root = store.read_index()
        assert f"<wiki_index>\n{root}\n</wiki_index>" in prompt and "域路由表" in root
        assert prompt.count("<domain_index ") == 2
        assert '<domain_index domain_id="logistics">' in prompt
        assert '<domain_index domain_id="payment">' in prompt
        assert store.read_domain_index("logistics").strip() in prompt
        assert "open_platform" not in prompt.split("<domain_indexes>", 1)[1]  # 至多 2 个域子索引
        plan = out["plan"]
        assert plan.route == "both" and plan.wiki_topics == ["sop_logistics_delay"]
        assert plan.domains == ["logistics", "payment"] and plan.fallback == "" and plan.adjusted is False
        assert out["root_index"] == out["wiki_index"] == root
        assert [(d.domain_id, d.score) for d in out["domain_scores"]] == [("logistics", 0.5), ("payment", 0.1)]
        assert out["domain_indexes_loaded"] == ["logistics", "payment"]
        assert out["domains"] == ["logistics", "payment"]

    async def test_out_of_domain_topic_removed_and_adjusted(self, registry_store, mk_entry, monkeypatch):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "wiki", "wiki_topics": ["sop_logistics_delay", "sop_api_gateway"], "rag_query": "", "reason": "宏观"},
        ))

        out = await agent_nodes.router_node({"question": ROUTER_QUESTION, "chat_history": []})

        # sop_api_gateway 在库中存在，但 open_platform 不在本轮已选域内
        assert out["plan"].wiki_topics == ["sop_logistics_delay"] and out["plan"].adjusted is True
        assert out["plan"].route == "wiki" and out["plan"].domains == ["logistics", "payment"]

    async def test_no_domain_above_threshold_forces_rag_with_single_call(
        self, registry_store, mk_entry, monkeypatch
    ):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        seen: list = []
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "误判"}, seen,
        ))
        question = "星巴克咖啡多少钱一杯"

        out = await agent_nodes.router_node({"question": question, "chat_history": []})

        assert len(seen) == 1 and "<domain_index" not in seen[0]
        plan = out["plan"]
        assert plan.route == "rag" and plan.fallback == "no_domain" and plan.adjusted is True
        assert plan.wiki_topics == [] and plan.domains == [] and plan.rag_query == question
        assert out["domain_scores"] == [] and out["domain_indexes_loaded"] == []

    async def test_domain_with_missing_index_is_not_loaded(self, registry_store, mk_entry, monkeypatch):
        store = _seeded_store(registry_store, mk_entry)
        store.domain_index_path("payment").unlink()
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        seen: list = []
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "both", "wiki_topics": ["sop_logistics_delay", "sop_payment_withdraw"], "rag_query": "提现"},
            seen,
        ))

        out = await agent_nodes.router_node({"question": ROUTER_QUESTION, "chat_history": []})

        assert seen[0].count("<domain_index ") == 1
        assert out["domain_indexes_loaded"] == ["logistics"]
        assert out["plan"].domains == ["logistics"]
        assert out["plan"].wiki_topics == ["sop_logistics_delay"] and out["plan"].adjusted is True

    async def test_llm_failure_degrades_like_v10_keeping_domains(self, registry_store, mk_entry, monkeypatch):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: FailingRouterLLM())

        out = await agent_nodes.router_node({"question": ROUTER_QUESTION, "chat_history": []})

        assert out["plan"].route == "both" and out["plan"].rag_query == ROUTER_QUESTION
        assert out["plan"].adjusted is True and out["plan"].fallback == ""
        assert out["plan"].domains == ["logistics", "payment"]

    async def test_routing_event_carries_domain_fields_in_order(self, registry_store, mk_entry, monkeypatch):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        _patch_defaults(monkeypatch, plan={
            "route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "提现失败 重试", "reason": "多跳",
        })

        events = [e async for e in EvoSopAgent(graph=build_graph()).astream_events(ROUTER_QUESTION)]
        types = [e["type"] for e in events]

        # 事件类型与顺序不变：routing -> tool_call* -> context_audit -> token* -> ... -> done
        assert types[0] == "routing" and types[-1] == "done"
        assert types.index("routing") < types.index("tool_call") < types.index("context_audit") < types.index("token")
        routing = events[0]
        assert routing["plan"]["domains"] == ["logistics", "payment"] and routing["plan"]["fallback"] == ""
        assert routing["domains"] == [
            {"domain_id": "logistics", "score": 0.5, "sort_order": 1},
            {"domain_id": "payment", "score": 0.1, "sort_order": 2},
        ]
        assert routing["domain_indexes_loaded"] == ["logistics", "payment"]
        assert "域路由表" in routing["wiki_index"]
        assert routing["domain_source"] == "question"

    # ---- v1.1 修订：追问本身无域过阈值时，用最近对话回退预选一次（零 LLM） ----

    FOLLOWUP = "这种情况能申诉吗？"  # 词面与三域都不重叠
    HISTORY = [
        HumanMessage("延迟发货申诉被驳回怎么办？"),
        AIMessage("补报不可抗力并上传红色预警凭证后申诉原路退回。"),
        ToolMessage(content="[read_wiki] 已读取词条。", tool_call_id="t1"),
    ]

    async def test_followup_without_domain_falls_back_to_history(self, registry_store, mk_entry, monkeypatch):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "追问宏观规则"},
        ))

        out = await agent_nodes.router_node({"question": self.FOLLOWUP, "chat_history": list(self.HISTORY)})

        assert out["domain_source"] == "history"
        assert out["domains"] == ["logistics"]  # 由上一轮问答回退得到，Wiki 路径得以保留
        assert out["plan"].route == "wiki" and out["plan"].wiki_topics == ["sop_logistics_delay"]
        assert out["plan"].fallback == "" and out["plan"].adjusted is False

    async def test_history_fallback_not_used_when_question_matches(self, registry_store, mk_entry, monkeypatch):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "both", "wiki_topics": ["sop_logistics_delay"], "rag_query": "提现失败 重试", "reason": "多跳"},
        ))

        out = await agent_nodes.router_node({"question": ROUTER_QUESTION, "chat_history": list(self.HISTORY)})

        assert out["domain_source"] == "question" and out["domains"] == ["logistics", "payment"]

    async def test_no_history_keeps_no_domain(self, registry_store, mk_entry, monkeypatch):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "误判"},
        ))

        out = await agent_nodes.router_node({"question": self.FOLLOWUP, "chat_history": []})

        assert out["domain_source"] == "question" and out["domain_indexes_loaded"] == []
        assert out["plan"].fallback == "no_domain" and out["plan"].route == "rag"

    def test_history_text_skips_tool_messages_and_truncates(self):
        history = [
            HumanMessage("问" * 500),
            ToolMessage(content="[read_wiki] 工具观测不参与预选", tool_call_id="t1"),
            AIMessage("答"),
        ]

        assert agent_nodes._history_text(history) == "问" * 200 + "\n答"
        assert agent_nodes._history_text([]) == ""
        assert agent_nodes._history_text(history[1:2]) == ""

    async def test_routing_event_reports_history_source(self, registry_store, mk_entry, monkeypatch):
        store = _seeded_store(registry_store, mk_entry)
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        _patch_defaults(monkeypatch, plan={
            "route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "追问宏观规则",
        })

        events = [e async for e in EvoSopAgent(graph=build_graph()).astream_events(
            self.FOLLOWUP, chat_history=list(self.HISTORY),
        )]
        routing = events[0]

        assert routing["type"] == "routing" and routing["domain_source"] == "history"
        assert routing["domain_indexes_loaded"] == ["logistics"]
        assert [d["domain_id"] for d in routing["domains"]] == ["logistics"]


class TestUninitializedRouter:
    async def test_missing_registry_degrades_to_rag_with_no_domain(self, tmp_path, monkeypatch):
        """v1.1 收口：知识库未初始化（无域注册表）-> 预选为空、无域子索引，计划强制 rag。"""
        store = WikiStore(tmp_path / "wiki_store")
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        seen: list = []
        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: MockRouterLLM(
            {"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观"}, seen,
        ))

        out = await agent_nodes.router_node({"question": "延迟发货怎么赔？", "chat_history": []})

        assert seen[0].startswith("<wiki_index>\n（Wiki 目录为空，知识库未编译）\n</wiki_index>")
        assert "<domain_index" not in seen[0]
        plan = out["plan"]
        assert plan.route == "rag" and plan.fallback == "no_domain"
        assert plan.domains == [] and plan.wiki_topics == []
        assert plan.rag_query == "延迟发货怎么赔？"
        assert out["root_index"] == "（Wiki 目录为空，知识库未编译）"
        assert out["domains"] == [] and out["domain_scores"] == []
        assert out["domain_indexes_loaded"] == [] and out["domain_source"] == "question"
