"""FeedbackWorker 闭环反哺（Mock LLM，离线可复现）。

验证标准：
- 模拟提交一次新排障闭环 -> 对应 Wiki 词条 ## 实战判例 新增该判例（含日期与 .history 备份）；
- 再次询问相同场景问题 -> Agent 组装的温层上下文直接命中该判例（capture 断言）；
- 显式指定词条 / LLM 定位词条两条路径；高度相似判例去重不重复写入；
- LLM 失败 / 提炼为空 / 定位失败 -> skip 不写入任何猜测内容。
"""

import pytest

from app.feedback.worker import (
    FeedbackSubmission,
    FeedbackWorker,
)
from app.ingestion.wiki_store import WikiStore, WIKI_INDEX_TOKEN_LIMIT

INDEX_TEXT = "# Wiki_Index（共 1 词条）\n\n## 交易与履约\n- sop_logistics_delay｜延迟发货判定与赔付规则｜更新 2026-11-01｜发货时限判定\n"

CASE_TEXT = "触发条件：台风红色预警期间延迟发货申诉被驳回 -> 根因：属不可抗力未在24小时内报备 -> 处置：补报不可抗力并上传红色预警凭证，申诉原路退回"

QUESTION = "延迟发货申诉被驳回，实际是台风红色预警导致的，怎么处理？"


class MockSelectLLM:
    """定位：返回目标词条；提炼：返回结构化判例。"""

    fast_model = "mock-fast"

    def __init__(self, topic_id="sop_logistics_delay"):
        self.topic_id = self._init_topic = topic_id
        self.select_calls = 0
        self.extract_calls = 0

    async def chat_json(self, messages, model=None, max_tokens=0):
        system = messages[0]["content"]
        if "知识库路由器" in system:
            self.select_calls += 1
            return {"topic_id": self.topic_id, "reason": "命中延迟发货主题"}
        self.extract_calls += 1
        return {"case": CASE_TEXT, "duplicate": False, "note": "提炼完成"}


class FailingExtractLLM(MockSelectLLM):
    async def chat_json(self, messages, model=None, max_tokens=0):
        if "知识库路由器" in messages[0]["content"]:
            return {"topic_id": self.topic_id, "reason": "命中"}
        raise RuntimeError("LLM 不可用")


class EmptyCaseLLM(MockSelectLLM):
    async def chat_json(self, messages, model=None, max_tokens=0):
        if "知识库路由器" in messages[0]["content"]:
            return {"topic_id": self.topic_id, "reason": "命中"}
        return {"case": "", "duplicate": False, "note": "轨迹信息不足"}


@pytest.fixture
def store(tmp_path):
    """已写入域注册表（logistics 单域）的 WikiStore + 一个物流词条与占位根索引。"""
    from app.ingestion.wiki_store import REGISTRY_FILE, DomainRegistry, DomainSpec, WikiEntry

    path = tmp_path / "wiki_store"
    DomainRegistry(
        domains=[DomainSpec(domain_id="logistics", name="物流履约", scope="发货时效、延迟赔付", sort_order=1)],
        redlines=["已废止条款不得作为现行规则依据"],
    ).save(path / "domains" / REGISTRY_FILE)
    store = WikiStore(path, index_token_limit=WIKI_INDEX_TOKEN_LIMIT)

    store.create(WikiEntry(
        topic_id="sop_logistics_delay", title="延迟发货判定与赔付规则",
        category="物流履约", domain_id="logistics", last_updated="2026-11-01",
        active_sources=["sop_logistics_delay_v2"],
        current_rules="### 3.1 延迟发货赔付按超时分级执行。",
    ))
    store.build_domain_index("logistics")
    store.index_path.write_text(INDEX_TEXT, encoding="utf-8")  # 占位根索引（内容不影响断言）
    return store


def _submission(topic_id: str | None = None) -> FeedbackSubmission:
    return FeedbackSubmission(
        question=QUESTION,
        answer="经核实属不可抗力情形，补报红色预警凭证后赔付申诉原路退回。",
        messages=[
            {"role": "user", "content": QUESTION},
            {"role": "tool", "content": "[search_rag] 命中不可抗力报备条款。"},
            {"role": "assistant", "content": "补报不可抗力并上传红色预警凭证后原路退回。"},
        ],
        note="工单 TK-20261217-777 确认解决：补报后退款到账。",
        topic_id=topic_id,
    )


class TestFeedbackLoop:
    async def test_explicit_topic_append_case(self, store):
        worker = FeedbackWorker(store=store, llm=MockSelectLLM())
        report = await worker.process(_submission(topic_id="sop_logistics_delay"))

        assert report.ok and report.action == "appended"
        assert report.topic_id == "sop_logistics_delay"
        entry = store.read("sop_logistics_delay")
        assert len(entry.cases) == 1
        assert CASE_TEXT in entry.cases[0]
        assert entry.cases[0].startswith("[2026-")  # 判例带沉淀日期
        assert entry.last_updated >= "2026-12-"  # 词条日期推进
        assert len(store.history_versions("sop_logistics_delay")) == 1  # .history 备份
        # 索引仍受 1000 token 硬限约束（摘要来自规则正文，未变）
        assert len(store.read_index()) > 0

    async def test_llm_topic_selection_path(self, store):
        llm = MockSelectLLM()
        worker = FeedbackWorker(store=store, llm=llm)
        report = await worker.process(_submission(topic_id=None))

        assert report.ok and report.action == "appended"
        assert llm.select_calls == 1 and llm.extract_calls == 1
        assert store.read("sop_logistics_delay").cases

    async def test_duplicate_case_not_rewritten(self, store):
        llm = MockSelectLLM()
        worker = FeedbackWorker(store=store, llm=llm)
        first = await worker.process(_submission(topic_id="sop_logistics_delay"))
        second = await worker.process(_submission(topic_id="sop_logistics_delay", ))

        assert first.action == "appended"
        assert second.ok and second.action == "duplicate"
        assert len(store.read("sop_logistics_delay").cases) == 1  # 未重复写入

    async def test_deterministic_substring_dedup(self, store):
        """LLM 未判重但新判例文本被既有判例包含 -> 兜底去重。"""

        class LooseLLM(MockSelectLLM):
            async def chat_json(self, messages, model=None, max_tokens=0):
                if "知识库路由器" in messages[0]["content"]:
                    return {"topic_id": self.topic_id, "reason": "命中"}
                # 提炼出既有判例的子串（去掉前后缀）
                return {"case": "触发条件：台风红色预警期间延迟发货申诉被驳回", "duplicate": False, "note": ""}

        worker = FeedbackWorker(store=store, llm=LooseLLM())
        await worker.process(_submission(topic_id="sop_logistics_delay"))
        second = await worker.process(_submission(topic_id="sop_logistics_delay"))
        assert second.action == "duplicate"
        assert len(store.read("sop_logistics_delay").cases) == 1

    async def test_extract_failure_skips_write(self, store):
        worker = FeedbackWorker(store=store, llm=FailingExtractLLM())
        report = await worker.process(_submission(topic_id="sop_logistics_delay"))

        assert report.ok is False and report.action == "skipped"
        assert "提炼失败" in report.reason
        assert store.read("sop_logistics_delay").cases == []

    async def test_empty_case_skips_write(self, store):
        worker = FeedbackWorker(store=store, llm=EmptyCaseLLM())
        report = await worker.process(_submission(topic_id="sop_logistics_delay"))

        assert report.ok is False and "提炼结果为空" in report.reason
        assert store.read("sop_logistics_delay").cases == []

    async def test_topic_selection_failure_skips(self, store):
        class NoMatchLLM(MockSelectLLM):
            async def chat_json(self, messages, model=None, max_tokens=0):
                if "知识库路由器" in messages[0]["content"]:
                    return {"topic_id": "", "reason": "目录无匹配"}
                raise AssertionError("不应进入提炼环节")

        worker = FeedbackWorker(store=store, llm=NoMatchLLM())
        report = await worker.process(_submission(topic_id=None))
        assert report.ok is False and "无法从目录定位" in report.reason

    async def test_nonexistent_explicit_topic_skips(self, store):
        worker = FeedbackWorker(store=store, llm=MockSelectLLM())
        report = await worker.process(_submission(topic_id="ghost_topic"))
        assert report.ok is False and "不存在" in report.reason


class TestQueueWorker:
    async def test_queue_worker_serial_consumption(self, store):
        worker = FeedbackWorker(store=store, llm=MockSelectLLM())
        worker.start()
        worker.submit(_submission(topic_id="sop_logistics_delay"))
        worker.submit(_submission(topic_id="sop_logistics_delay"))
        await worker.wait_idle()
        await worker.stop()

        assert len(worker.results) == 2
        assert worker.results[0].action == "appended"
        assert worker.results[1].action == "duplicate"
        assert len(store.read("sop_logistics_delay").cases) == 1


class TestHierarchicalIndexRefresh:
    """v1.1：分层布局下判例写入只重建所在域子索引，根索引不变。"""

    async def test_append_refreshes_only_domain_index(self, registry_store, mk_entry):
        registry_store.build_root_index()
        registry_store.create(mk_entry("sop_logistics_delay", title="延迟发货判定与赔付规则"))
        registry_store.build_domain_index("logistics")
        root_before = registry_store.index_path.read_bytes()

        report = await FeedbackWorker(store=registry_store, llm=MockSelectLLM()).process(
            _submission(topic_id="sop_logistics_delay")
        )

        assert report.ok and report.action == "appended"
        assert registry_store.index_path.read_bytes() == root_before
        assert "sop_logistics_delay｜" in registry_store.read_domain_index("logistics")
        assert not registry_store.domain_index_path("payment").exists()  # 其他域未被触碰


# ---------------------------------------------------------------------------
# v1.1：分层布局下的主题定位（预选 Top-3 + 单次 LLM + 空则重试一次）
# ---------------------------------------------------------------------------

HIER_TOPICS = ("sop_logistics_delay", "sop_payment_withdraw", "sop_api_gateway")


class ScriptedSelectLLM:
    """定位：按脚本依次返回 topic_id（脚本耗尽后返回空）；提炼：返回结构化判例。记录每次定位的提示。"""

    fast_model = "mock-fast"

    def __init__(self, *topic_ids: str):
        self.topic_ids = list(topic_ids)
        self.select_prompts: list[str] = []

    async def chat_json(self, messages, model=None, max_tokens=0):
        if "知识库路由器" in messages[0]["content"]:
            self.select_prompts.append(messages[-1]["content"])
            topic = self.topic_ids.pop(0) if self.topic_ids else ""
            return {"topic_id": topic, "reason": f"脚本返回 {topic!r}"}
        return {"case": CASE_TEXT, "duplicate": False, "note": "提炼完成"}


def _domain_store(store, mk_entry):
    """三域各一个词条 + 根索引与子索引；延迟发货问题只会预选到 logistics。"""
    store.build_root_index()
    store.create(mk_entry("sop_logistics_delay", title="延迟发货判定与赔付规则", domain_id="logistics"))
    store.create(mk_entry(
        "sop_payment_withdraw", title="商家提现规则", domain_id="payment", category="支付结算",
        current_rules="### 4. 单日提现上限为 50 万元。",
    ))
    store.create(mk_entry(
        "sop_api_gateway", title="开放平台 API 网关限流规则", domain_id="open_platform",
        category="账号与安全", current_rules="### 4. 单应用限流阈值 60 QPS。",
    ))
    for domain in store.domains():
        store.build_domain_index(domain)
    return store


def _nothing_written(store) -> bool:
    """本次闭环未写入：任何词条都没有新增判例 CASE_TEXT，也没有产生历史备份。"""
    return all(
        not any(CASE_TEXT in case for case in store.read(t).cases) and store.history_versions(t) == []
        for t in HIER_TOPICS
    )


class TestHierarchicalTopicSelection:
    async def test_topic_in_preselected_domains_accepted_with_single_call(self, registry_store, mk_entry):
        store = _domain_store(registry_store, mk_entry)
        llm = ScriptedSelectLLM("sop_logistics_delay")

        report = await FeedbackWorker(store=store, llm=llm).process(_submission())

        assert report.ok and report.action == "appended" and report.topic_id == "sop_logistics_delay"
        assert len(llm.select_prompts) == 1  # 单次 LLM
        prompt = llm.select_prompts[0]
        assert store.read_index() in prompt and "域路由表" in prompt
        assert '<domain_index domain_id="logistics">' in prompt
        assert '<domain_index domain_id="open_platform">' not in prompt  # 与问题无重叠的域不加载
        assert "sop_api_gateway" not in prompt

    async def test_out_of_domain_topic_triggers_one_retry_with_remaining_domains(self, registry_store, mk_entry):
        store = _domain_store(registry_store, mk_entry)
        llm = ScriptedSelectLLM("sop_api_gateway", "sop_api_gateway")  # 首轮给出预选域之外的词条

        report = await FeedbackWorker(store=store, llm=llm).process(_submission())

        assert len(llm.select_prompts) == 2  # 重试恰为一次
        assert '<domain_index domain_id="open_platform">' not in llm.select_prompts[0]
        retry = llm.select_prompts[1]
        assert '<domain_index domain_id="open_platform">' in retry
        assert '<domain_index domain_id="logistics">' not in retry  # 重试只加载其余域
        assert report.ok and report.action == "appended" and report.topic_id == "sop_api_gateway"

    async def test_empty_then_retry_empty_is_skipped_without_write(self, registry_store, mk_entry):
        store = _domain_store(registry_store, mk_entry)
        llm = ScriptedSelectLLM()  # 两轮都返回空

        report = await FeedbackWorker(store=store, llm=llm).process(_submission())

        assert report.ok is False and report.action == "skipped" and "无法从目录定位" in report.reason
        assert len(llm.select_prompts) == 2
        assert _nothing_written(store)

    async def test_out_of_domain_in_both_rounds_is_skipped(self, registry_store, mk_entry):
        store = _domain_store(registry_store, mk_entry)
        llm = ScriptedSelectLLM("sop_api_gateway", "sop_logistics_delay")  # 每轮都给出本轮已选域之外的词条

        report = await FeedbackWorker(store=store, llm=llm).process(_submission())

        assert report.ok is False and report.action == "skipped"
        assert len(llm.select_prompts) == 2 and _nothing_written(store)

    async def test_no_domain_matched_retries_once_over_all_domains(self, registry_store, mk_entry):
        store = _domain_store(registry_store, mk_entry)
        llm = ScriptedSelectLLM("sop_logistics_delay")
        submission = _submission()
        submission.question, submission.answer, submission.note = "星巴克咖啡多少钱一杯", "", ""

        report = await FeedbackWorker(store=store, llm=llm).process(submission)

        assert len(llm.select_prompts) == 1  # 首轮无可加载的域：不调用，直接用全部域重试一次
        assert all(f'<domain_index domain_id="{d}">' in llm.select_prompts[0] for d in store.domains())
        assert report.ok and report.action == "appended" and report.topic_id == "sop_logistics_delay"


class TestSelfEvolvingRecall:
    """闭环第二半：沉淀后再次询问相同场景 -> Agent 温层上下文直接命中判例。"""

    async def test_new_case_reaches_agent_warm_context(self, store, monkeypatch):
        from app.agent import nodes as agent_nodes
        from app.agent.graph import EvoSopAgent, build_graph

        worker = FeedbackWorker(store=store, llm=MockSelectLLM())
        await worker.process(_submission(topic_id="sop_logistics_delay"))

        plan = {"route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观规则"}

        class FixedRouterLLM:
            fast_model = "mock-fast"

            async def chat_json(self, messages, model=None, max_tokens=0):
                return plan

        monkeypatch.setattr(agent_nodes, "get_router_llm", lambda: FixedRouterLLM())
        monkeypatch.setattr(agent_nodes, "get_wiki_store", lambda: store)
        captured: dict = {}

        class CaptureLLM:
            async def chat_stream(self, messages, **kw):
                captured["wire"] = messages
                yield "结论：补报不可抗力并上传红色预警凭证，申诉原路退回 [Wiki:sop_logistics_delay]。"

        monkeypatch.setattr(agent_nodes, "get_generator_llm", lambda: CaptureLLM())

        async def stub_read(topic_id, st=None):
            from app.agent.tools import read_wiki as real_read
            return await real_read(topic_id, store=store)

        monkeypatch.setattr(agent_nodes, "read_wiki", stub_read)

        async def noop_search(query, top_k=None, settings=None):
            return [], "[search_rag] 无命中"

        monkeypatch.setattr(agent_nodes, "search_rag", noop_search)

        result = await EvoSopAgent(graph=build_graph()).run(QUESTION)

        wire_text = "\n".join(str(m.get("content", "")) for m in captured["wire"])
        assert CASE_TEXT in wire_text, "新沉淀判例应直接进入温层上下文"
        assert result.guard_report.verdict == "pass"
        assert "[Wiki:sop_logistics_delay]" in result.answer
