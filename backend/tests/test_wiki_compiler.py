"""Wiki 编译器（Mock LLM，离线可复现）。

- SOP -> CREATE：词条创建、来源登记、索引 ≤1000 tokens；
- 冲突公告 -> SUPERSEDE：正文覆写为新规、被废止旧条款**确定性折叠**进修订历史；
- asyncio.Queue Worker 串行消费、LLM 失败不拖垮 Worker、动作纠偏（结构约束优先）。
"""

import json
from pathlib import Path

import pytest
import pytest_asyncio

from app.core.llm import LLMError
from app.core.tokens import count_tokens
from app.ingestion.wiki_store import WikiStore, WIKI_INDEX_TOKEN_LIMIT
from app.ingestion.wiki_compiler import (
    CompileReport,
    WikiCompiler,
    WikiCompilerWorker,
    topic_id_of_doc,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw_docs"
SOP_DELAY = RAW / "sop" / "sop_logistics_delay_v2.md"
NOTICE_DELAY = RAW / "notices" / "notice_20261101_logistics_delay.md"


class MockLLM:
    """确定性 Mock：无词条 -> create（保留旧 5% 标准）；有词条 -> supersede（分级新规）。"""

    fast_model = "mock-fast"

    async def chat_json(self, messages, model=None, max_tokens=0):
        user = messages[-1]["content"]
        if "（主题词条不存在" in user:
            return {
                "action": "create",
                "title": "延迟发货判定与赔付规则",
                "category": "物流履约",
                "current_rules_md": (
                    "### 3.1 发货时限以订单承诺发货时间为准，以首次揽收扫描为准。\n"
                    "### 3.2 延迟发货订单一律按该笔订单实付金额的 5% 支付违约赔付，赔付金额上不封顶。\n"
                    "### 3.3 买家需在订单超时后 15 日内发起赔付申请。"
                ),
                "note": "create",
            }
        return {
            "action": "supersede",
            "title": "",
            "category": "",
            "current_rules_md": (
                "### 3.1 发货时限以订单承诺发货时间为准，以首次揽收扫描为准。\n"
                "### 3.2 延迟发货赔付按分级标准：超时 48 小时以内按实付金额 3% 赔付；"
                "超过 72 小时按 10% 赔付，单笔上限 500 元。"
            ),
            "note": "supersede",
        }


class FailingLLM(MockLLM):
    async def chat_json(self, messages, model=None, max_tokens=0):
        raise LLMError("LLM 不可用")


@pytest_asyncio.fixture
async def store(tmp_path):
    """已写入域注册表（logistics 单域）的 WikiStore：编译器可在其上定域与建索引。"""
    from app.ingestion.wiki_store import REGISTRY_FILE, DomainRegistry, DomainSpec

    path = tmp_path / "wiki_store"
    DomainRegistry(
        domains=[DomainSpec(domain_id="logistics", name="物流履约", scope="发货时效、延迟赔付、丢件理赔", sort_order=1)],
        redlines=["已废止条款不得作为现行规则依据"],
    ).save(path / "domains" / REGISTRY_FILE)
    store = WikiStore(path, index_token_limit=WIKI_INDEX_TOKEN_LIMIT)
    store.build_root_index()  # 根索引由注册表渲染；编译只重建所在域的子索引
    return store


def test_topic_id_mapping():
    assert topic_id_of_doc("sop_logistics_delay_v2") == "sop_logistics_delay"
    assert topic_id_of_doc("sop_payment_withdraw_v1") == "sop_payment_withdraw"


class TestCompileFlows:
    async def test_sop_creates_topic(self, store):
        compiler = WikiCompiler(store, MockLLM(), raw_docs_dir=RAW)
        report = await compiler.compile_document(SOP_DELAY)

        assert report.ok and report.action == "create"
        assert report.topic_id == "sop_logistics_delay"
        entry = store.read("sop_logistics_delay")
        assert "5% 支付违约赔付" in entry.current_rules
        assert entry.active_sources == ["sop_logistics_delay_v2"]
        assert entry.last_updated == "2026-03-01"
        assert 0 < report.index_tokens <= WIKI_INDEX_TOKEN_LIMIT

    async def test_notice_supersedes_and_folds_old_clause(self, store):
        compiler = WikiCompiler(store, MockLLM(), raw_docs_dir=RAW)
        await compiler.compile_document(SOP_DELAY)
        report = await compiler.compile_document(NOTICE_DELAY)

        assert report.ok and report.action == "supersede"
        entry = store.read("sop_logistics_delay")
        # 正文覆写为新规（分级赔付），不再含被废止的 5% 无上限标准
        assert "10%" in entry.current_rules and "500 元" in entry.current_rules
        assert "5% 支付违约赔付" not in entry.current_rules
        # 旧条款逐字折叠进修订历史（确定性，非 LLM 生成）
        assert report.folded_revisions, "应折叠至少一条被废止条款"
        folded = report.folded_revisions[0]
        assert folded.startswith("~~") and folded.endswith("~~")
        assert "5% 支付违约赔付" in folded
        assert "notice_20261101_logistics_delay" in folded
        assert folded in entry.revisions
        # 元数据：来源登记 + 更新日期 + 索引预算
        assert "notice_20261101_logistics_delay" in entry.active_sources
        assert entry.last_updated == "2026-11-01"
        assert report.index_tokens <= WIKI_INDEX_TOKEN_LIMIT

    async def test_notice_action_is_forced_supersede_even_if_llm_says_update(self, store):
        class StubbornLLM(MockLLM):
            async def chat_json(self, messages, model=None, max_tokens=0):
                plan = await super().chat_json(messages, model=model, max_tokens=max_tokens)
                if "（主题词条不存在" not in messages[-1]["content"]:
                    plan["action"] = "update"  # 模型误判，应被结构约束纠偏
                return plan

        compiler = WikiCompiler(store, StubbornLLM(), raw_docs_dir=RAW)
        await compiler.compile_document(SOP_DELAY)
        report = await compiler.compile_document(NOTICE_DELAY)
        assert report.action == "supersede"
        assert report.folded_revisions, "纠偏后仍需执行确定性折叠"

    async def test_llm_failure_reports_without_crash(self, store):
        compiler = WikiCompiler(store, FailingLLM(), raw_docs_dir=RAW)
        report = await compiler.compile_document(SOP_DELAY)
        assert not report.ok and report.action == "failed"
        assert "LLM 不可用" in report.error


class TestWorker:
    async def test_queue_processes_documents_in_order(self, store):
        compiler = WikiCompiler(store, MockLLM(), raw_docs_dir=RAW)
        worker = WikiCompilerWorker(compiler)
        worker.start()
        worker.submit(SOP_DELAY)
        worker.submit(NOTICE_DELAY)
        await worker.wait_idle()
        await worker.stop()

        assert len(worker.results) == 2
        assert all(r.ok for r in worker.results)
        assert [r.action for r in worker.results] == ["create", "supersede"]
        entry = store.read("sop_logistics_delay")
        assert "10%" in entry.current_rules and "5% 支付违约赔付" not in entry.current_rules
        assert any(f.startswith("~~") for f in entry.revisions)
        assert 0 < count_tokens(store.read_index()) <= WIKI_INDEX_TOKEN_LIMIT


class TestHierarchicalIndexRefresh:
    """v1.1：分层布局下编译写词条只重建所在域子索引，根索引不变。"""

    async def test_notice_refreshes_only_domain_index(self, registry_store, mk_entry):
        registry_store.build_root_index()
        registry_store.create(mk_entry("sop_logistics_delay", title="延迟发货判定与赔付规则"))
        registry_store.build_domain_index("logistics")
        root_before = registry_store.index_path.read_bytes()

        report = await WikiCompiler(registry_store, MockLLM(), raw_docs_dir=RAW).compile_document(NOTICE_DELAY)

        assert report.ok and report.action == "supersede"
        assert registry_store.index_path.read_bytes() == root_before
        assert report.index_tokens == count_tokens(registry_store.read_domain_index("logistics"))
        assert registry_store.read("sop_logistics_delay").domain_id == "logistics"

    async def test_new_sop_lands_in_preselected_domain(self, registry_store):
        """未声明 domain_id 的新文档由编译器定域：预选 Top-1，不产生孤儿词条。"""
        worker = WikiCompilerWorker(WikiCompiler(registry_store, MockLLM(), raw_docs_dir=RAW))
        worker.start()
        worker.submit(SOP_DELAY)
        await worker.wait_idle()
        await worker.stop()

        assert worker.results[0].action == "create" and worker.results[0].domain_id == "logistics"
        assert registry_store.read("sop_logistics_delay").domain_id == "logistics"


# ---------------------------------------------------------------------------
# v1.1：编译器域解析三级规则与规划提示
# ---------------------------------------------------------------------------


def _write_doc(
    directory: Path, doc_id: str, *, frontmatter_extra: str = "",
    title: str = "延迟发货判定与赔付规则",
    body: str = "# 延迟发货判定与赔付规则\n\n## 1. 规则\n### 1.1 延迟发货赔付按超时分级执行。\n",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{doc_id}.md"
    path.write_text(
        f"---\ndoc_id: {doc_id}\ndoc_type: sop\ntitle: {title}\ncategory: 测试类目\n"
        f"version: v1\neffective_date: 2026-12-10\n{frontmatter_extra}---\n\n{body}",
        encoding="utf-8",
    )
    return path


class DomainChoosingLLM(MockLLM):
    """create 计划附带模型选定的 domain_id。"""

    def __init__(self, domain_id: str):
        self.domain_id = domain_id

    async def chat_json(self, messages, model=None, max_tokens=0):
        plan = await super().chat_json(messages, model=model, max_tokens=max_tokens)
        plan["domain_id"] = self.domain_id
        return plan


class CapturingLLM(MockLLM):
    def __init__(self):
        self.calls: list = []

    async def chat_json(self, messages, model=None, max_tokens=0):
        self.calls.append(messages)
        return await super().chat_json(messages, model=model, max_tokens=max_tokens)


class TestHierarchicalDomainResolution:
    async def test_existing_entry_keeps_its_domain(self, registry_store, mk_entry):
        registry_store.build_root_index()
        registry_store.create(mk_entry("sop_logistics_delay", title="延迟发货判定与赔付规则"))
        registry_store.build_domain_index("logistics")
        root_before = registry_store.index_path.read_bytes()
        domain_index_before = registry_store.read_domain_index("logistics")  # 编译后子索引会重建
        llm = CapturingLLM()

        report = await WikiCompiler(registry_store, llm, raw_docs_dir=RAW).compile_document(NOTICE_DELAY)

        assert report.ok and report.action == "supersede" and report.domain_id == "logistics"
        assert registry_store.read("sop_logistics_delay").domain_id == "logistics"
        assert registry_store.index_path.read_bytes() == root_before  # 根索引不变
        # 规划提示 = 根索引 + 词条所在域的子索引 + 当前词条 + 新文档；LLM 恰为 1 次
        assert len(llm.calls) == 1
        system, user = llm.calls[0][0]["content"], llm.calls[0][1]["content"]
        assert "domain_id" in system and "全局红线" in system
        assert user.startswith(f"【Wiki_Index.md（根索引：域路由表与全局红线）】\n{registry_store.read_index()}\n\n")
        assert f"【目标域子索引（logistics）】\n{domain_index_before}\n\n" in user
        assert "【新文档（doc_type=notice）】" in user

    async def test_frontmatter_domain_wins_over_preselect_and_model(self, registry_store, tmp_path):
        registry_store.build_root_index()
        doc = _write_doc(tmp_path / "raw", "sop_logistics_delay_v2", frontmatter_extra="domain_id: payment\n")

        report = await WikiCompiler(
            registry_store, DomainChoosingLLM("open_platform"), raw_docs_dir=tmp_path / "raw",
        ).compile_document(doc)

        assert report.ok and report.action == "create" and report.domain_id == "payment"
        entry = registry_store.read("sop_logistics_delay")
        assert entry.domain_id == "payment" and entry.category == "支付结算" and entry.tenant_id == "default"
        assert registry_store.entry_path("sop_logistics_delay") == (
            registry_store.domains_dir / "payment" / "sop_logistics_delay.md"
        )

    async def test_registered_model_choice_is_used(self, registry_store, tmp_path):
        registry_store.build_root_index()
        doc = _write_doc(tmp_path / "raw", "sop_logistics_delay_v2")

        report = await WikiCompiler(
            registry_store, DomainChoosingLLM("payment"), raw_docs_dir=tmp_path / "raw",
        ).compile_document(doc)

        assert report.ok and report.domain_id == "payment"  # 预选为 logistics，模型选了另一个已注册域
        assert registry_store.read("sop_logistics_delay").category == "支付结算"

    async def test_unregistered_model_domain_falls_back_to_preselect(self, registry_store, tmp_path):
        registry_store.build_root_index()
        doc = _write_doc(tmp_path / "raw", "sop_logistics_delay_v2")

        report = await WikiCompiler(
            registry_store, DomainChoosingLLM("ghost_domain"), raw_docs_dir=tmp_path / "raw",
        ).compile_document(doc)

        assert report.ok and report.domain_id == "logistics"  # 回退预选 Top-1
        assert registry_store.entry_path("sop_logistics_delay").parent.name == "logistics"

    async def test_no_domain_anywhere_fails_without_write(self, registry_store, tmp_path):
        registry_store.build_root_index()
        doc = _write_doc(
            tmp_path / "raw", "sop_coffee_sourcing_v1", title="咖啡豆采购验收标准",
            body="# 咖啡豆采购验收标准\n\n## 1. 规则\n### 1.1 生豆含水率须低于 12%。\n",
        )

        report = await WikiCompiler(registry_store, MockLLM(), raw_docs_dir=tmp_path / "raw").compile_document(doc)

        assert report.action == "failed" and not report.ok and report.domain_id == ""
        assert "无法确定新词条所属业务域" in report.error
        assert registry_store.list_topics() == [] and report.index_tokens == 0

    async def test_unregistered_frontmatter_domain_fails_without_write(self, registry_store, tmp_path):
        registry_store.build_root_index()
        doc = _write_doc(tmp_path / "raw", "sop_logistics_delay_v2", frontmatter_extra="domain_id: ghost\n")

        report = await WikiCompiler(registry_store, MockLLM(), raw_docs_dir=tmp_path / "raw").compile_document(doc)

        assert report.action == "failed" and "未注册" in report.error and "'ghost'" in report.error
        assert registry_store.list_topics() == []

    async def test_planning_prompt_for_new_entry(self, registry_store, mk_entry, tmp_path):
        registry_store.build_root_index()
        registry_store.create(mk_entry("sop_logistics_lost", title="包裹丢失认定与理赔规则", domain_id="logistics"))
        registry_store.build_domain_index("logistics")
        domain_index_before = registry_store.read_domain_index("logistics")  # 编译后子索引会重建
        llm = CapturingLLM()
        doc = _write_doc(tmp_path / "raw", "sop_logistics_delay_v2")

        report = await WikiCompiler(registry_store, llm, raw_docs_dir=tmp_path / "raw").compile_document(doc)

        assert len(llm.calls) == 1  # LLM 调用数不变
        system, user = llm.calls[0][0]["content"], llm.calls[0][1]["content"]
        assert "必须逐字取自根索引【业务域】列表" in system
        assert user.startswith(f"【Wiki_Index.md（根索引：域路由表与全局红线）】\n{registry_store.read_index()}\n\n")
        assert f"【目标域子索引（logistics）】\n{domain_index_before}\n\n" in user
        assert "【当前主题词条】\n（主题词条不存在，需 create）\n\n" in user
        assert report.domain_id == "logistics"
        assert report.index_tokens == count_tokens(registry_store.read_domain_index("logistics"))

    async def test_unregistered_existing_domain_fails(self, registry_store, mk_entry):
        registry_store.create(mk_entry("sop_logistics_delay", domain_id="logistics"))
        registry_store.registry_path.write_text(json.dumps({
            "version": 1, "domains": [{"domain_id": "payment", "name": "支付结算", "scope": "提现", "keywords": [], "sort_order": 1}],
            "redlines": [],
        }, ensure_ascii=False), encoding="utf-8")

        report = await WikiCompiler(registry_store, MockLLM(), raw_docs_dir=RAW).compile_document(NOTICE_DELAY)

        assert report.action == "failed" and "未在注册表中登记" in report.error and report.domain_id == "logistics"


class TestUninitializedCompiler:
    async def test_missing_registry_fails_without_llm_or_writes(self, tmp_path):
        """v1.1 收口：知识库未初始化（无域注册表）-> 编译失败，不调用 LLM、不写入任何内容。"""
        store = WikiStore(tmp_path / "wiki_store", index_token_limit=WIKI_INDEX_TOKEN_LIMIT)
        llm = CapturingLLM()
        doc = _write_doc(tmp_path / "raw", "sop_logistics_delay_v2")

        report = await WikiCompiler(store, llm, raw_docs_dir=tmp_path / "raw").compile_document(doc)

        assert llm.calls == []  # 注册表缺失在规划调用之前就失败
        assert not report.ok and report.action == "failed"
        assert "域注册表不存在" in report.error
        assert not store.exists("sop_logistics_delay")
