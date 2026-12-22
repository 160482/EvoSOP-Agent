"""Wiki 存储管理与索引器单元测试。

- 创建/更新词条后 YAML 元数据格式合法；
- `## 修订历史` 区块完整保留（更新不丢）；
- `.history/`（随域）自动备份且旧版本逐字节保留；
- 根索引由域注册表渲染，域子索引经 tiktoken 计数严格 <= 1000 tokens；
- v1.1 收口：域注册表是唯一事实源，缺失时新建词条显式报错并给出迁移提示。
"""

from pathlib import Path
import re

import pytest
from pydantic import ValidationError

from app.core.tokens import count_tokens
from app.ingestion.wiki_store import (
    INDEX_FILE,
    REGISTRY_FILE,
    WIKI_INDEX_TOKEN_LIMIT,
    DomainRegistry,
    DomainSpec,
    WikiEntry,
    WikiFormatError,
    WikiStore,
)


def _mk_entry(topic_id: str = "logistics_delayed_shipment", **overrides) -> WikiEntry:
    base = dict(
        topic_id=topic_id,
        title="延迟发货判定与不可抗力报备规则",
        category="物流履约",
        domain_id="logistics",
        tenant_id="default",
        last_updated="2026-11-15",
        active_sources=["sop_logistics_delay_v2", "notice_20261101_logistics_delay"],
        current_rules=(
            "### 3.2 延迟发货赔付按分级标准：超时 48 小时内按实付金额 3%，"
            "超过 72 小时按 10%，单笔上限 500 元。"
        ),
        cases=["[2026-12-02 | TK-20261102-101] 台风红色预警未报备 -> 补报备走绿色通道申诉"],
        revisions=[
            "~~[2026-11-01 废止] 原《延迟发货规则》第 3.2 条：一律按实付金额 5% 赔付（无上限）。~~"
        ],
    )
    base.update(overrides)
    return WikiEntry(**base)


@pytest.fixture
def store(tmp_path) -> WikiStore:
    """已写入域注册表（logistics 单域）的 WikiStore。"""
    path = tmp_path / "wiki_store"
    DomainRegistry(
        domains=[DomainSpec(domain_id="logistics", name="物流履约", scope="发货时效、延迟赔付、丢件理赔", sort_order=1)],
        redlines=["已废止条款不得作为现行规则依据"],
    ).save(path / "domains" / REGISTRY_FILE)
    return WikiStore(path, index_token_limit=WIKI_INDEX_TOKEN_LIMIT)


class TestCreateReadRoundtrip:
    def test_create_then_read_keeps_all_fields(self, store):
        entry = _mk_entry()
        store.create(entry)
        loaded = store.read(entry.topic_id)

        assert loaded.topic_id == entry.topic_id
        assert loaded.title == entry.title
        assert loaded.category == entry.category
        assert loaded.last_updated == "2026-11-15"
        assert loaded.active_sources == entry.active_sources
        assert loaded.cases == entry.cases
        assert loaded.revisions == entry.revisions

    def test_rendered_markdown_has_contract_structure(self, store):
        store.create(_mk_entry())
        text = store.entry_path("logistics_delayed_shipment").read_text(encoding="utf-8")
        assert text.startswith("---\ntopic_id: logistics_delayed_shipment\n")
        assert "## 当前生效规则" in text
        assert "## 实战判例" in text
        assert "## 修订历史（已废止条款留档）" in text
        assert '  - "sop_logistics_delay_v2"' in text

    def test_create_duplicate_raises(self, store):
        store.create(_mk_entry())
        with pytest.raises(FileExistsError):
            store.create(_mk_entry())

    def test_read_missing_raises(self, store):
        with pytest.raises(FileNotFoundError):
            store.read("not_exists_topic")


class TestUpdateAndHistory:
    def test_update_backups_old_version_byte_identical(self, store):
        entry = _mk_entry()
        store.create(entry)
        original_bytes = store.entry_path(entry.topic_id).read_text(encoding="utf-8")

        entry.current_rules = "### 3.2 新规：按 10% 分级赔付。"
        entry.cases.append("[2026-12-10 | TK-110] 新增判例")
        store.update(entry)

        versions = store.history_versions(entry.topic_id)
        assert len(versions) == 1
        assert versions[0].read_text(encoding="utf-8") == original_bytes
        # 新版本生效
        assert store.read(entry.topic_id).current_rules.startswith("### 3.2 新规")

    def test_update_preserves_revisions_and_grows_cases(self, store):
        store.create(_mk_entry())
        entry = store.read("logistics_delayed_shipment")
        entry.cases.append("[2026-12-08 | TK-104] 包裹停滞 10 天按新时效受理")
        store.update(entry)

        reloaded = store.read("logistics_delayed_shipment")
        assert len(reloaded.cases) == 2, "更新后判例应累计"
        assert len(reloaded.revisions) == 1, "更新不得丢失修订历史"
        assert "一律按实付金额 5% 赔付" in reloaded.revisions[0]

    def test_append_revision_and_case(self, store):
        store.create(_mk_entry())
        store.append_case("logistics_delayed_shipment", "台风免责判例补充")
        store.append_revision("logistics_delayed_shipment", "~~[2026-12-06 废止] 旧上限条款。~~")

        entry = store.read("logistics_delayed_shipment")
        assert any("台风免责判例补充" in c for c in entry.cases)
        assert any("旧上限条款" in r for r in entry.revisions)
        assert len(store.history_versions("logistics_delayed_shipment")) == 2


class TestFormatValidation:
    def test_malformed_frontmatter_raises(self, store, tmp_path):
        bad = tmp_path / "wiki_store" / "bad_topic.md"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text("# 没有frontmatter的文档\n\n## 当前生效规则\n内容\n", encoding="utf-8")
        with pytest.raises(WikiFormatError):
            store.read("bad_topic")

    def test_missing_fixed_section_raises(self, store, tmp_path):
        bad = tmp_path / "wiki_store" / "bad_sections.md"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text(
            "---\ntopic_id: bad_sections\ntitle: T\ncategory: C\nlast_updated: 2026-01-01\nactive_sources:\n---\n\n"
            "## 当前生效规则\n内容\n",
            encoding="utf-8",
        )
        with pytest.raises(WikiFormatError):
            store.read("bad_sections")

    def test_invalid_topic_id_rejected(self):
        with pytest.raises(Exception):
            _mk_entry(topic_id="Bad-ID!")


class TestWikiIndex:
    def test_domain_index_within_1000_tokens(self, store):
        for i in range(25):
            store.create(_mk_entry(topic_id=f"topic_{i:02d}", title=f"测试词条{i}"))
        report = store.build_domain_index("logistics")

        assert report.entries == 25
        index_text = store.read_domain_index("logistics")
        tokens = count_tokens(index_text)
        assert tokens == report.tokens
        assert tokens <= 1000, f"域子索引超出 1000 tokens：{tokens}"
        assert tokens <= store.index_token_limit
        # 25 个词条都应出现在目录中（收缩摘要而非丢词条）
        for i in range(25):
            assert f"topic_{i:02d}" in index_text

    def test_domain_index_rebuilds_on_growth(self, store):
        for i in range(10):
            store.create(_mk_entry(topic_id=f"topic_{i:02d}"))
        store.build_domain_index("logistics")
        store.create(_mk_entry(topic_id="topic_new"))
        report = store.build_domain_index("logistics")
        assert report.entries == 11
        assert "topic_new" in store.read_domain_index("logistics")

    def test_domain_index_hard_limit_never_broken(self, tmp_path):
        """极端场景：词条数多到最紧凑也无法收缩时必须显式失败。"""
        path = tmp_path / "wiki_store"
        DomainRegistry(domains=[DomainSpec(domain_id="logistics", name="物流履约")]).save(
            path / "domains" / REGISTRY_FILE
        )
        store = WikiStore(path, index_token_limit=10)
        for i in range(30):
            store.create(_mk_entry(topic_id=f"topic_{i:02d}"))
        with pytest.raises(RuntimeError, match="无法收缩"):
            store.build_domain_index("logistics")

    def test_domain_index_format_contains_contract_keys(self, store):
        store.create(_mk_entry(topic_id="logistics_delayed_shipment"))
        store.build_domain_index("logistics")
        index_text = store.read_domain_index("logistics")
        assert index_text.startswith("# 物流履约（logistics，共 1 词条）")
        assert "## 物流履约" in index_text
        assert "logistics_delayed_shipment" in index_text


# ---------------------------------------------------------------------------
# v1.1：领域模型与注册表
# ---------------------------------------------------------------------------

# 迁移前的旧文档：frontmatter 没有 domain_id / tenant_id
LEGACY_MD = (
    "---\ntopic_id: legacy_topic\ntitle: 旧文档\ncategory: 物流履约\n"
    "last_updated: 2026-11-15\nactive_sources:\n  - \"sop_x_v1\"\n---\n\n"
    "# 旧文档\n\n## 当前生效规则\n旧规则。\n\n"
    "## 实战判例\n- （暂无判例）\n\n## 修订历史（已废止条款留档）\n- （暂无废止条款）\n"
)


class TestDomainModels:
    def test_entry_roundtrip_keeps_domain_and_tenant(self, store):
        store.create(_mk_entry(domain_id="logistics", tenant_id="default"))
        loaded = store.read("logistics_delayed_shipment")
        text = store.entry_path("logistics_delayed_shipment").read_text(encoding="utf-8")

        assert loaded.domain_id == "logistics" and loaded.tenant_id == "default"
        assert "domain_id: logistics\n" in text and "tenant_id: default\n" in text

    def test_markdown_always_writes_both_fields(self):
        # 序列化层面：未指定 domain_id 时仍输出两行（迁移前的旧文档形态）
        text = WikiEntry(
            topic_id="legacy_doc", title="旧文档", category="物流履约", last_updated="2026-01-01",
        ).to_markdown()

        assert "domain_id: \n" in text and "tenant_id: default\n" in text

    def test_legacy_markdown_without_new_fields_parses(self, store):
        legacy_file = store.domains_dir / "logistics" / "legacy_topic.md"
        legacy_file.parent.mkdir(parents=True, exist_ok=True)
        legacy_file.write_text(LEGACY_MD, encoding="utf-8")

        entry = store.read("legacy_topic")

        assert entry.domain_id == "" and entry.tenant_id == "default"
        assert entry.title == "旧文档" and entry.active_sources == ["sop_x_v1"]

    def test_invalid_domain_and_tenant_ids_rejected(self):
        with pytest.raises(ValidationError):
            _mk_entry(domain_id="Bad-ID")
        with pytest.raises(ValidationError):
            _mk_entry(tenant_id="")

    def test_registry_validation_and_ordering(self):
        registry = DomainRegistry(
            domains=[
                DomainSpec(domain_id="payment", name="支付结算", sort_order=2),
                DomainSpec(domain_id="logistics", name="物流履约", sort_order=1),
                DomainSpec(domain_id="aftersales", name="售后与交易", sort_order=1),
            ],
            redlines=["已废止条款不得作为现行规则依据"],
        )

        # 先 sort_order 再 domain_id：根索引行序与预选并列次序都依赖它
        assert [d.domain_id for d in registry.ordered] == ["aftersales", "logistics", "payment"]
        assert registry.has("payment") and not registry.has("ghost")
        assert registry.get("logistics").name == "物流履约"

        with pytest.raises(ValidationError, match="重复"):
            DomainRegistry(domains=[
                DomainSpec(domain_id="a", name="A"), DomainSpec(domain_id="a", name="B"),
            ])
        with pytest.raises(ValidationError, match="domain_id 仅允许"):
            DomainSpec(domain_id="Bad-ID", name="X")
        with pytest.raises(ValidationError, match="不能为空白"):
            DomainSpec(domain_id="ok", name="   ")

    def test_registry_save_load_roundtrip(self, tmp_path):
        path = tmp_path / "wiki_store" / "domains" / REGISTRY_FILE
        registry = DomainRegistry(
            domains=[DomainSpec(domain_id="logistics", name="物流履约", scope="发货时效", keywords=["发货"])],
            redlines=["红线一"],
        )
        registry.save(path)

        assert DomainRegistry.load(path) == registry
        assert '"物流履约"' in path.read_text(encoding="utf-8")  # 中文不转义，Git 友好
        with pytest.raises(FileNotFoundError):
            DomainRegistry.load(tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# v1.1：分层存储路径
# ---------------------------------------------------------------------------


class TestHierarchicalLayout:
    def test_create_read_update_backup_inside_domain(self, registry_store, mk_entry):
        store = registry_store
        store.create(mk_entry(domain_id="logistics"))
        store.create(mk_entry("payment_withdraw_v1", domain_id="payment"))

        entry_file = store.domains_dir / "logistics" / "logistics_delayed_shipment.md"
        assert store.entry_path("logistics_delayed_shipment") == entry_file
        assert store.read("logistics_delayed_shipment").domain_id == "logistics"
        assert store.read("payment_withdraw_v1").domain_id == "payment"

        original = entry_file.read_text(encoding="utf-8")
        entry = store.read("logistics_delayed_shipment")
        entry.current_rules = "### 3.2 新规：按 10% 分级赔付。"
        store.update(entry)
        store.append_case("logistics_delayed_shipment", "包裹停滞 10 天按新时效受理")

        versions = store.history_versions("logistics_delayed_shipment")
        assert len(versions) == 2
        assert versions[0].parent == store.domains_dir / "logistics" / ".history" / "logistics_delayed_shipment"
        assert versions[0].read_text(encoding="utf-8") == original
        # 备份随域：根目录不再出现 .history/
        assert not (store.store_dir / ".history").exists()

    def test_unregistered_or_missing_domain_rejected_on_create(self, registry_store, mk_entry):
        with pytest.raises(WikiFormatError, match="未注册"):
            registry_store.create(mk_entry(domain_id="ghost"))
        with pytest.raises(WikiFormatError, match="domain_id"):
            registry_store.create(mk_entry(domain_id=""))

        assert not (registry_store.domains_dir / "ghost").exists()
        assert registry_store.list_topics() == []

    def test_update_cannot_move_domain(self, registry_store, mk_entry):
        registry_store.create(mk_entry(domain_id="logistics"))
        entry = registry_store.read("logistics_delayed_shipment")
        entry.domain_id = "payment"

        with pytest.raises(WikiFormatError, match="跨域"):
            registry_store.update(entry)

        assert not (registry_store.domains_dir / "payment" / "logistics_delayed_shipment.md").exists()
        assert registry_store.history_versions("logistics_delayed_shipment") == []  # 拒绝发生在备份之前
        assert registry_store.read("logistics_delayed_shipment").domain_id == "logistics"

    def test_cross_domain_listing(self, registry_store, mk_entry):
        store = registry_store
        store.create(mk_entry("sop_logistics_delay", domain_id="logistics"))
        store.create(mk_entry("sop_logistics_lost", domain_id="logistics"))
        store.create(mk_entry("sop_payment_withdraw", domain_id="payment"))
        store.create(mk_entry("sop_api_gateway", domain_id="open_platform"))

        # 分层模式按 (domain_id 目录名, topic_id) 排序
        assert [e.topic_id for e in store.list_topics()] == [
            "sop_logistics_delay", "sop_logistics_lost", "sop_api_gateway", "sop_payment_withdraw",
        ]
        assert store.domains() == ["logistics", "payment", "open_platform"]  # 按 sort_order
        assert store.topic_ids_of_domain("logistics") == {"sop_logistics_delay", "sop_logistics_lost"}
        assert store.topic_ids_of_domain("payment") == {"sop_payment_withdraw"}
        assert store.topic_ids_of_domain("unknown") == set()
        assert store.topic_ids_of_domain("../wiki_store") == set()  # 非法域 id 不得逃出 domains/

    def test_missing_entry(self, registry_store, mk_entry):
        store = registry_store
        assert not store.exists("ghost_topic")
        assert not store.entry_path("ghost_topic").exists()
        assert store.history_versions("ghost_topic") == []
        with pytest.raises(FileNotFoundError):
            store.read("ghost_topic")

        store.create(mk_entry("ghost_topic", domain_id="payment"))  # 不存在的词条按 domain_id 新建

        assert store.read("ghost_topic").domain_id == "payment"

    def test_duplicate_topic_across_domains_is_corruption(self, registry_store, mk_entry):
        store = registry_store
        store.create(mk_entry(domain_id="logistics"))
        text = (store.domains_dir / "logistics" / "logistics_delayed_shipment.md").read_text(encoding="utf-8")
        orphan_dir = store.domains_dir / "payment"
        orphan_dir.mkdir(parents=True)
        (orphan_dir / "logistics_delayed_shipment.md").write_text(text, encoding="utf-8")

        with pytest.raises(WikiFormatError, match="重复"):
            store.read("logistics_delayed_shipment")


class TestMissingRegistry:
    """v1.1 收口：注册表不存在 = 知识库未初始化；依赖注册表的操作显式报错并给出迁移提示。"""

    def test_create_requires_registry_with_migration_hint(self, tmp_path):
        store = WikiStore(tmp_path / "wiki_store")
        with pytest.raises(WikiFormatError, match="域注册表不存在"):
            store.create(_mk_entry(domain_id="logistics"))
        with pytest.raises(FileNotFoundError):
            store.registry()
        # 词条定位与存在性判断不依赖注册表（迁移后同一实例可继续使用）
        assert not store.exists("logistics_delayed_shipment")
        assert store.history_versions("logistics_delayed_shipment") == []

    def test_index_entrypoints_fail_clearly_without_registry(self, tmp_path):
        store = WikiStore(tmp_path / "wiki_store")
        with pytest.raises(FileNotFoundError):
            store.read_index()
        with pytest.raises(WikiFormatError, match="域注册表不存在"):
            store.build_domain_index("logistics")
        with pytest.raises(WikiFormatError, match="域注册表不存在"):
            store.read_domain_index("logistics")


# ---------------------------------------------------------------------------
# v1.1：根索引与域子索引
# ---------------------------------------------------------------------------


class TestRootAndDomainIndexes:
    def test_root_index_rendered_from_registry_and_stable(self, registry_store, mk_entry):
        store = registry_store
        report = store.build_root_index()
        text = store.read_index()

        assert report.scope == "root" and report.entries == 3
        assert report.tokens == count_tokens(text) <= WIKI_INDEX_TOKEN_LIMIT
        # 每个域一行 domain_id｜名称｜范围｜关键词，按 (sort_order, domain_id)
        domain_lines = [ln for ln in text.splitlines() if ln.startswith("- ") and "｜" in ln]
        assert [ln.split("｜")[0][2:] for ln in domain_lines] == ["logistics", "payment", "open_platform"]
        assert domain_lines[0] == "- logistics｜物流履约｜发货时效、延迟赔付、丢件理赔"
        assert "## 全局红线" in text and "- 已废止条款不得作为现行规则依据" in text

        store.create(mk_entry("sop_logistics_delay", last_updated="2026-12-01", domain_id="logistics"))
        store.index_after_write("sop_logistics_delay")

        after = store.read_index()
        assert after == text  # 词条写入不改变根索引：不含词条 id、日期与计数
        assert "sop_logistics_delay" not in after and not re.search(r"\d{4}-\d{2}-\d{2}", after)
        assert store.build_root_index().tokens == report.tokens  # 再次构建逐字节相同

    def test_entry_write_only_rebuilds_own_domain_index(self, registry_store, mk_entry):
        store = registry_store
        store.build_root_index()
        store.create(mk_entry("sop_logistics_delay", domain_id="logistics"))
        store.create(mk_entry("sop_payment_withdraw", domain_id="payment"))
        store.build_domain_index("logistics")
        store.build_domain_index("payment")
        root_before = store.index_path.read_bytes()
        payment_before = store.read_domain_index("payment")

        store.append_case("sop_logistics_delay", "新判例", case_date="2026-12-10")
        report = store.index_after_write("sop_logistics_delay")

        assert report.scope == "domain" and report.domain_id == "logistics" and report.entries == 1
        logistics_index = store.read_domain_index("logistics")
        assert "sop_logistics_delay｜" in logistics_index and "更新 2026-12-10" in logistics_index
        assert "sop_payment_withdraw" not in logistics_index
        assert store.read_domain_index("payment") == payment_before  # 其他域不受影响
        assert store.index_path.read_bytes() == root_before          # 根索引不变

    def test_domain_index_uses_v10_line_format(self, registry_store, mk_entry):
        store = registry_store
        store.create(mk_entry("sop_logistics_delay", domain_id="logistics"))
        store.create(mk_entry("sop_logistics_lost", title="包裹丢失理赔规则", domain_id="logistics"))

        report = store.build_domain_index("logistics")
        text = store.read_domain_index("logistics")

        assert store.domain_index_path("logistics") == store.domains_dir / "logistics" / "_index.md"
        assert report.entries == 2 and report.tokens == count_tokens(text) <= WIKI_INDEX_TOKEN_LIMIT
        assert text.startswith("# 物流履约（logistics，共 2 词条）\n\n## 物流履约\n")
        assert "- sop_logistics_delay｜延迟发货判定与不可抗力报备规则｜更新 2026-11-15｜" in text
        assert "- sop_logistics_lost｜包裹丢失理赔规则｜更新 2026-11-15｜" in text

    def test_empty_domain_and_unbuilt_or_unknown_domains(self, registry_store):
        store = registry_store
        with pytest.raises(FileNotFoundError, match="尚未生成"):
            store.read_domain_index("logistics")

        report = store.build_domain_index("open_platform")  # 已注册但暂无词条

        assert report.entries == 0 and "（本域暂无词条）" in store.read_domain_index("open_platform")
        with pytest.raises(WikiFormatError, match="未注册"):
            store.build_domain_index("ghost")
        with pytest.raises(WikiFormatError, match="未注册"):
            store.read_domain_index("ghost")
        with pytest.raises(FileNotFoundError):
            store.index_after_write("ghost_topic")

    def test_domain_index_overflow_asks_to_split_domain(self, tmp_path, mk_entry):
        store = WikiStore(tmp_path / "wiki_store", index_token_limit=60)
        DomainRegistry(domains=[DomainSpec(domain_id="logistics", name="物流履约")]).save(store.registry_path)
        for i in range(30):
            store.create(mk_entry(f"topic_{i:02d}", domain_id="logistics"))

        with pytest.raises(RuntimeError, match="拆分域 logistics"):
            store.build_domain_index("logistics")

    def test_root_index_has_hard_limit_too(self, tmp_path):
        store = WikiStore(tmp_path / "wiki_store", index_token_limit=20)
        DomainRegistry(domains=[
            DomainSpec(domain_id="logistics", name="物流履约", scope="发货时效"),
            DomainSpec(domain_id="payment", name="支付结算", scope="提现"),
        ]).save(store.registry_path)

        with pytest.raises(RuntimeError, match="根索引超过 20 tokens"):
            store.build_root_index()
        assert not store.index_path.exists()
