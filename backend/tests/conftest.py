"""pytest 全局夹具：保证测试在无 .env / 无真实密钥的环境下可复现运行。"""

import os
import shutil
from pathlib import Path

import pytest

from app.ingestion.wiki_store import (
    REGISTRY_FILE,
    WIKI_INDEX_TOKEN_LIMIT,
    DomainRegistry,
    DomainSpec,
    WikiEntry,
    WikiStore,
)

# 为正常路径的测试提供默认必填项（优先级低于显式 monkeypatch 覆盖）
os.environ.setdefault("LLM_API_KEY", "test-llm-key")
os.environ.setdefault("LLM_BASE_URL", "https://api.example.com/v1")
os.environ.setdefault("RERANK_API_KEY", "test-rerank-key")


@pytest.fixture
def clean_required_env(monkeypatch):
    """移除全部必填配置项，模拟 .env 缺失场景。"""
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "RERANK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


# ---- v1.1 分层目录 ----

# registry_store 的三个测试域：domain_id, name, scope, sort_order
TEST_DOMAINS = (
    ("logistics", "物流履约", "发货时效、延迟赔付、丢件理赔", 1),
    ("payment", "支付结算", "提现、结算周期、发票", 2),
    ("open_platform", "开放平台", "API 网关、限流、Webhook 推送", 3),
)

TEST_REDINES = ["已废止条款不得作为现行规则依据"]


def make_entry(topic_id: str = "logistics_delayed_shipment", **overrides) -> WikiEntry:
    """测试词条工厂：默认是物流域词条，任意字段可用关键字参数覆盖。"""
    base = dict(
        topic_id=topic_id,
        title="延迟发货判定与不可抗力报备规则",
        category="物流履约",
        domain_id="logistics",
        tenant_id="default",
        last_updated="2026-11-15",
        active_sources=["sop_logistics_delay_v2"],
        current_rules="### 3.2 延迟发货赔付按分级标准：超时 48 小时内按实付金额 3%。",
        cases=["[2026-12-02 | TK-20261102-101] 台风红色预警未报备 -> 补报备走绿色通道申诉"],
        revisions=["~~[2026-11-01 废止] 原第 3.2 条：一律按实付金额 5% 赔付（无上限）。~~"],
    )
    base.update(overrides)
    return WikiEntry(**base)


@pytest.fixture
def mk_entry():
    """词条工厂夹具：``mk_entry("sop_x", domain_id="payment")``。"""
    return make_entry


def make_registry_store(path, index_token_limit=WIKI_INDEX_TOKEN_LIMIT) -> WikiStore:
    """在 ``path`` 写入测试域注册表并返回 WikiStore（v1.1 收口后的标准测试夹具形态）。"""
    DomainRegistry(
        domains=[
            DomainSpec(domain_id=d, name=n, scope=s, sort_order=o) for d, n, s, o in TEST_DOMAINS
        ],
        redlines=list(TEST_REDINES),
    ).save(path / "domains" / REGISTRY_FILE)
    return WikiStore(path, index_token_limit=index_token_limit)


@pytest.fixture
def registry_store(tmp_path) -> WikiStore:
    """已写入域注册表的分层模式 WikiStore（logistics / payment / open_platform 三域）。"""
    return make_registry_store(tmp_path / "wiki_store", index_token_limit=WIKI_INDEX_TOKEN_LIMIT)


# v1.0 平铺布局的真实库快照：25 词条 + 平铺索引 + 17 份历史备份（迁移测试离线回放用）
LEGACY_STORE_FIXTURE = Path(__file__).parent / "fixtures" / "legacy_store"


@pytest.fixture
def legacy_store_fixture() -> Path:
    """v1.0 真实库快照目录本身（只读参照，不要在其上执行迁移）。"""
    return LEGACY_STORE_FIXTURE


@pytest.fixture
def legacy_store(tmp_path) -> Path:
    """v1.0 平铺布局 Wiki_store 的临时副本（逐字节复制，迁移测试可随意改写）。"""
    dest = tmp_path / "wiki_store"
    shutil.copytree(LEGACY_STORE_FIXTURE, dest)
    return dest
