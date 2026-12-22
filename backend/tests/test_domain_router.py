"""v1.1：确定性域预选模块与可配置停用词表。

- Top-K 与得分正确（覆盖比例，手算）；并列按 (sort_order, domain_id) 顺序稳定；
- 得分低于阈值返回空；停用词文件完整替换默认表；ASCII 词元与数字永不过滤；
- 启动日志打印生效的停用词数量与来源。
"""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.ingestion.wiki_store import DomainRegistry, DomainSpec, WikiEntry, WikiStore
from app.retrieval.domain_router import (
    DEFAULT_DOMAIN_STOPWORDS,
    DomainRouter,
    StopwordTable,
    domain_text,
    extract_features,
    load_stopwords,
    parse_stopwords_file,
    preselect_domains,
)

SW = DEFAULT_DOMAIN_STOPWORDS


def _settings(**overrides) -> Settings:
    kwargs = {"llm_api_key": "k", "llm_base_url": "http://x", "rerank_api_key": "k"}
    kwargs.update(overrides)
    return Settings(_env_file=None, **kwargs)


LOGISTICS = DomainSpec(domain_id="logistics", name="物流履约", scope="发货时效", keywords=["延迟发货"], sort_order=1)
PAYMENT = DomainSpec(domain_id="payment", name="支付结算", scope="提现到账", keywords=[], sort_order=2)
ACCOUNT = DomainSpec(domain_id="account", name="账号与安全", scope="子账号权限", keywords=[], sort_order=3)
REGISTRY = DomainRegistry(domains=[LOGISTICS, PAYMENT, ACCOUNT])
TEXTS = {
    "logistics": "物流履约 发货时效 延迟发货 sop_logistics_delay｜延迟发货判定与赔付规则",
    "payment": "支付结算 提现到账 sop_payment_withdraw｜商家提现规则",
    "account": "账号与安全 子账号权限 sop_account_subaccount｜子账号开设与权限规则",
}


class TestExtractFeatures:
    def test_cjk_bigrams_and_ascii_tokens(self):
        # 汉字二元组；ASCII 词元小写、长度 >= 2；单字符（5%、T+1）丢弃
        features = extract_features("API 返回 429，按 5% 赔付 T+1", SW)

        assert {"api", "429"} <= features
        assert "赔付" in features and "返回" in features
        assert not {"5", "t", "1", "API"} & features

    def test_stopwords_only_affect_cjk_bigrams(self):
        # 停用词含 ASCII 词与数字时，ASCII 词元仍保留；命中的汉字段被整体剔除
        features = extract_features("API 返回 429，app_key 被限流", ("api", "429", "app_key", "被限流"))

        assert {"api", "429", "app_key", "返回"} <= features
        assert not {"被限", "限流", "流被"} & features

    def test_stopword_removal_leaves_no_gap_bigram(self):
        assert extract_features("提现失败怎么办", ("怎么",)) == frozenset({"提现", "现失", "失败"})
        assert extract_features("提现失败怎么办", ()) == frozenset(
            {"提现", "现失", "失败", "败怎", "怎么", "么办"}
        )

    def test_empty_or_featureless_text(self):
        assert extract_features("", SW) == frozenset()
        assert extract_features("！！！？？？ 5", SW) == frozenset()

    def test_domain_text_joins_registry_fields_and_index(self):
        assert domain_text(LOGISTICS, "IDX") == "物流履约 发货时效 延迟发货 IDX"

    def test_domain_text_drops_dates_and_counts_from_index(self):
        index = "# 物流履约（logistics，共 2 词条）\n\n## 物流履约\n- sop_x｜延迟发货规则｜更新 2026-12-17｜超时 48 小时按 3% 赔付\n"

        text = domain_text(LOGISTICS, index)

        assert "2026-12-17" not in text and "共 2 词条" not in text
        assert "延迟发货规则" in text and "超时 48 小时按 3% 赔付" in text  # 规则摘要里的数字是语义内容，保留
        # 含数字的问题不会仅凭日期数字与域"重叠"
        ranked = preselect_domains("双 12 活动什么时候开始", {"logistics": text}, REGISTRY, stopwords=SW)
        assert ranked == []


class TestPreselect:
    def test_top_k_and_scores(self):
        # 问题特征 10 个：延迟 迟发 发货 货赔 赔付 付和 和提 提现 现失 失败
        # logistics 命中 延迟/迟发/发货/赔付 = 4/10；payment 命中 提现 = 1/10；account 为 0
        ranked = preselect_domains("延迟发货赔付和提现失败", TEXTS, REGISTRY, top_k=3, stopwords=SW)

        assert [(d.domain_id, d.score) for d in ranked] == [("logistics", 0.4), ("payment", 0.1)]
        assert ranked[0].sort_order == 1

    def test_top_k_limits_candidates(self):
        ranked = preselect_domains("延迟发货赔付和提现失败", TEXTS, REGISTRY, top_k=1, stopwords=SW)

        assert [d.domain_id for d in ranked] == ["logistics"]

    def test_ties_ordered_by_sort_order_then_domain_id(self):
        # 问题特征 3 个：发货 货提 提现；logistics 与 payment 各命中 1 个 -> 0.333… 并列
        question = "发货提现"
        ranked = preselect_domains(question, TEXTS, REGISTRY, stopwords=SW)

        assert [(d.domain_id, d.score) for d in ranked] == [("logistics", 1 / 3), ("payment", 1 / 3)]

        swapped = DomainRegistry(domains=[
            PAYMENT.model_copy(update={"sort_order": 0}), LOGISTICS.model_copy(update={"sort_order": 5}),
        ])
        assert [d.domain_id for d in preselect_domains(question, TEXTS, swapped, stopwords=SW)] == [
            "payment", "logistics",
        ]
        same_order = DomainRegistry(domains=[
            DomainSpec(domain_id="beta", name="退货", sort_order=1),
            DomainSpec(domain_id="alpha", name="退货", sort_order=1),
        ])
        texts = {"beta": "退货", "alpha": "退货"}
        assert [d.domain_id for d in preselect_domains("退货", texts, same_order)] == ["alpha", "beta"]

    def test_threshold_is_inclusive_and_near_zero_short_circuit(self):
        assert preselect_domains("完全无关的词汇组合", TEXTS, REGISTRY, stopwords=SW) == []
        ranked = preselect_domains(
            "延迟发货赔付和提现失败", TEXTS, REGISTRY, top_k=3, threshold=0.1, stopwords=SW
        )
        assert [d.domain_id for d in ranked] == ["logistics", "payment"]  # 0.1 >= 0.1
        ranked = preselect_domains(
            "延迟发货赔付和提现失败", TEXTS, REGISTRY, top_k=3, threshold=0.1001, stopwords=SW
        )
        assert [d.domain_id for d in ranked] == ["logistics"]

    def test_featureless_question_returns_empty(self):
        assert preselect_domains("？？？", TEXTS, REGISTRY, stopwords=SW) == []
        assert preselect_domains("怎么 什么", TEXTS, REGISTRY, stopwords=SW) == []

    def test_domain_without_text_scores_zero(self):
        ranked = preselect_domains("延迟发货", {"payment": "提现"}, REGISTRY, stopwords=SW)

        assert ranked == []


PAYMENT_ENTRY = dict(
    title="商家提现规则", category="支付结算",
    current_rules="### 4. 单日提现上限为 50 万元。",
)


class TestDomainRouter:
    def test_reads_registry_and_subindexes_from_store(self, registry_store, mk_entry):
        registry_store.build_root_index()
        registry_store.create(mk_entry("sop_logistics_delay", domain_id="logistics"))
        registry_store.create(mk_entry("sop_payment_withdraw", domain_id="payment", **PAYMENT_ENTRY))
        registry_store.build_domain_index("logistics")
        registry_store.build_domain_index("payment")

        ranked = DomainRouter(_settings()).preselect("延迟发货赔付和提现失败", registry_store)

        # 10 个特征；域文本 = 注册表字段 + 子索引全文（标题、摘要）：
        # logistics 命中 延迟/迟发/发货/货赔/赔付 = 0.5；payment 命中 提现 = 0.1；open_platform 为 0
        assert [(d.domain_id, d.score) for d in ranked] == [("logistics", 0.5), ("payment", 0.1)]

    def test_settings_drive_top_k_and_threshold(self, registry_store, mk_entry):
        registry_store.create(mk_entry("sop_logistics_delay", domain_id="logistics"))
        registry_store.create(mk_entry("sop_payment_withdraw", domain_id="payment", **PAYMENT_ENTRY))
        registry_store.build_domain_index("logistics")
        registry_store.build_domain_index("payment")
        question = "延迟发货赔付和提现失败"

        one = DomainRouter(_settings(domain_top_k=1)).preselect(question, registry_store)
        strict = DomainRouter(_settings(domain_match_threshold=0.2)).preselect(question, registry_store)

        assert [d.domain_id for d in one] == ["logistics"]
        assert [d.domain_id for d in strict] == ["logistics"]  # payment 的 0.1 低于阈值被短路

    def test_missing_registry_has_no_domains(self, tmp_path):
        """v1.1 收口：知识库未初始化（无域注册表）-> 预选恒为空，不抛异常。"""
        store = WikiStore(tmp_path / "wiki_store")

        assert DomainRouter(_settings()).preselect("延迟发货赔付", store) == []

    def test_settings_validation(self):
        with pytest.raises(ValidationError, match="domain_match_threshold"):
            _settings(domain_match_threshold=1.5)
        with pytest.raises(ValidationError, match="domain_top_k"):
            _settings(domain_top_k=0)


class TestStopwordTable:
    def test_default_table_has_20_distinct_words(self):
        assert len(DEFAULT_DOMAIN_STOPWORDS) == 20 == len(set(DEFAULT_DOMAIN_STOPWORDS))
        assert load_stopwords(_settings()).describe() == "停用词 20 个，来源：代码内默认表"

    def test_file_fully_replaces_default_table(self, tmp_path):
        path = tmp_path / "stopwords.txt"
        path.write_text("# 只保留两条\n怎么\n\n发货   # 行内注释\n怎么\n", encoding="utf-8")

        table = load_stopwords(_settings(domain_stopwords_file=str(path)))

        assert table.words == frozenset({"怎么", "发货"})  # 解析：注释、空行、去重
        assert table.source == str(path) and table.describe() == f"停用词 2 个，来源：文件 {path}"
        # 替换而非追加：默认词不再生效；被移除的词不产生跨缺口二元组
        assert "商家" not in table.words
        assert "商家" in extract_features("商家提现", table.words)
        assert extract_features("延迟发货赔付", table.words) == frozenset({"延迟", "赔付"})

    def test_missing_file_falls_back_to_default_with_warning(self, tmp_path, caplog):
        missing = tmp_path / "missing.txt"

        table = load_stopwords(_settings(domain_stopwords_file=str(missing)))

        assert table.source == "default" and table.words == frozenset(DEFAULT_DOMAIN_STOPWORDS)
        assert "不存在" in caplog.text and str(missing) in caplog.text

    def test_empty_file_is_a_config_error(self, tmp_path):
        path = tmp_path / "stopwords.txt"
        path.write_text("# 只有注释\n\n", encoding="utf-8")

        with pytest.raises(ValueError, match="没有任何词条"):
            load_stopwords(_settings(domain_stopwords_file=str(path)))

    def test_file_change_reloads_table(self, tmp_path):
        path = tmp_path / "stopwords.txt"
        path.write_text("怎么\n", encoding="utf-8")
        settings = _settings(domain_stopwords_file=str(path))
        first = load_stopwords(settings)
        stamp = path.stat().st_mtime_ns + 10_000_000_000
        path.write_text("怎么\n发货\n提现\n", encoding="utf-8")
        os.utime(path, ns=(stamp, stamp))

        second = load_stopwords(settings)

        assert first.words == frozenset({"怎么"}) and second.words == frozenset({"怎么", "发货", "提现"})

    def test_parse_stopwords_file(self):
        text = "# 注释\n  a  # 尾注\nb\n\na\n c#d\n"

        assert parse_stopwords_file(text) == ("a", "b", "c")  # 注释、空行、去重，保持首次出现顺序

    def test_startup_prints_count_and_source(self, capsys):
        from fastapi.testclient import TestClient

        from app.main import app

        with TestClient(app):
            out = capsys.readouterr().out

        assert "[domain_router] 停用词 " in out and "个，来源：" in out

    def test_stopword_table_model(self):
        table = StopwordTable(words=frozenset({"x"}), source="/p/stopwords.txt")

        assert table.describe() == "停用词 1 个，来源：文件 /p/stopwords.txt"
        assert isinstance(table.words, frozenset) and Path(table.source).name == "stopwords.txt"
