"""配置读取模块能正确校验必填 API Key。"""

import pytest
from pydantic import ValidationError

from app.core.config import BACKEND_DIR, Settings

_VALID_KWARGS = {
    "llm_api_key": "sk-test-llm",
    "llm_base_url": "https://api.example.com/v1",
    "rerank_api_key": "sk-test-rerank",
}


def _build_settings(**overrides) -> Settings:
    """绕过 .env 文件，用显式参数构造 Settings。"""
    kwargs = {**_VALID_KWARGS, **overrides}
    return Settings(_env_file=None, **kwargs)


class TestRequiredKeys:
    def test_valid_config_loads(self):
        settings = _build_settings()
        assert settings.llm_api_key == "sk-test-llm"
        assert settings.llm_base_url == "https://api.example.com/v1"
        assert settings.rerank_api_key == "sk-test-rerank"

    def test_missing_all_required_keys_raises(self, clean_required_env):
        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None)
        message = str(exc_info.value)
        for field in ("llm_api_key", "llm_base_url", "rerank_api_key"):
            assert field in message

    def test_missing_single_required_key_raises(self, clean_required_env):
        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None, llm_api_key="sk-test-llm", llm_base_url="https://api.example.com/v1")
        assert "rerank_api_key" in str(exc_info.value)

    def test_blank_required_key_rejected(self):
        with pytest.raises(ValidationError):
            _build_settings(llm_api_key="   ")

    def test_required_keys_loaded_from_environment(self, clean_required_env, monkeypatch):
        """必填项可以从进程环境变量读取（运行时主路径）。"""
        monkeypatch.setenv("LLM_API_KEY", "env-llm-key")
        monkeypatch.setenv("LLM_BASE_URL", "https://env.example.com/v1")
        monkeypatch.setenv("RERANK_API_KEY", "env-rerank-key")
        monkeypatch.setenv("LLM_MODEL", "env-override-model")

        settings = Settings(_env_file=None)

        assert settings.llm_api_key == "env-llm-key"
        assert settings.llm_base_url == "https://env.example.com/v1"
        assert settings.rerank_api_key == "env-rerank-key"
        assert settings.llm_model == "env-override-model"


class TestContractDefaults:
    """架构契约默认值（AGENTS.md §3.1 / §3.2）。"""

    def test_context_budget_contract(self):
        settings = _build_settings()
        assert settings.context_total_budget == 16384
        assert settings.hot_ratio == 0.10
        assert settings.warm_ratio == 0.25
        assert settings.cold_ratio == 0.35
        assert settings.history_ratio == 0.30

    def test_layer_budget_derivation(self):
        settings = _build_settings()
        assert settings.hot_budget == 1638
        assert settings.warm_budget == 4096
        assert settings.cold_budget == 5734
        assert settings.history_budget == 4915

    def test_wiki_index_token_limit(self):
        assert _build_settings().wiki_index_token_limit == 1000

    def test_observation_masking_thresholds(self):
        settings = _build_settings()
        assert settings.mask_turn_distance == 2
        assert settings.mask_token_threshold == 300

    def test_invalid_layer_ratios_rejected(self):
        with pytest.raises(ValidationError):
            _build_settings(hot_ratio=0.5, warm_ratio=0.5, cold_ratio=0.35, history_ratio=0.30)

    def test_invalid_observability_mode_rejected(self):
        with pytest.raises(ValidationError):
            _build_settings(observability_mode="prometheus")

    def test_embedding_key_falls_back_to_rerank_key(self):
        settings = _build_settings()
        assert settings.effective_embedding_api_key == "sk-test-rerank"


class TestFieldSourceTracking:
    """v1.1：model_fields_set 是否反映各配置来源。

    这是"显式覆写即 custom 档"的依据：只有进程环境变量或 dotenv 文件显式给出的
    预算键，才应出现在 model_fields_set 中；由代码默认值填充的不算。
    """

    BUDGET_KEYS = {"context_total_budget", "hot_ratio", "warm_ratio", "cold_ratio", "history_ratio"}

    @pytest.fixture(autouse=True)
    def _clean_budget_env(self, monkeypatch):
        """隔离进程环境中可能残留的预算键，保证三种来源互不干扰。"""
        for key in ("CONTEXT_TOTAL_BUDGET", "HOT_RATIO", "WARM_RATIO", "COLD_RATIO", "HISTORY_RATIO"):
            monkeypatch.delenv(key, raising=False)

    def test_defaults_do_not_mark_budget_keys_as_set(self):
        settings = _build_settings()

        assert settings.context_total_budget == 16384
        assert not (self.BUDGET_KEYS & settings.model_fields_set)

    def test_process_env_marks_field_as_set(self, monkeypatch):
        monkeypatch.setenv("CONTEXT_TOTAL_BUDGET", "32768")
        settings = _build_settings()

        assert settings.context_total_budget == 32768
        assert self.BUDGET_KEYS & settings.model_fields_set == {"context_total_budget"}

    def test_dotenv_file_marks_field_as_set(self, tmp_path):
        dotenv = tmp_path / "dotenv" / ".env"
        dotenv.parent.mkdir(parents=True)
        dotenv.write_text("CONTEXT_TOTAL_BUDGET=32768\n", encoding="utf-8")
        kwargs = {**_VALID_KWARGS, "_env_file": str(dotenv)}

        settings = Settings(**kwargs)

        assert settings.context_total_budget == 32768  # 来源只能是 dotenv 文件
        assert self.BUDGET_KEYS & settings.model_fields_set == {"context_total_budget"}


class TestContextTiers:
    """v1.1：档位表、解析规则与启动校验（技术方案 §4.1–4.2）。"""

    TIER_TOTALS = {"16k": 16384, "32k": 32768, "64k": 65536, "128k": 131072}
    TIER_QUOTAS = {
        "16k": (1638, 4096, 5734, 4915),
        "32k": (1638, 6225, 10813, 14090),
        "64k": (1638, 7667, 20971, 35258),
        "128k": (1638, 10485, 39321, 79626),
    }
    # (RAG Top-K, 淘汰步长, 工具观测上限)
    TIER_PARAMS = {"16k": (10, 2, 4000), "32k": (12, 3, 4000), "64k": (15, 4, 7052), "128k": (20, 4, 15925)}
    WIDE_WINDOW = {"llm_context_window": 262144}  # 放行全部命名档位，单独验证档位数值

    @pytest.mark.parametrize("profile", list(TIER_TOTALS))
    def test_tier_quotas(self, profile):
        settings = _build_settings(context_profile=profile, **self.WIDE_WINDOW)

        assert settings.context_profile == profile
        assert settings.context_total_budget == self.TIER_TOTALS[profile]
        quotas = (settings.hot_budget, settings.warm_budget, settings.cold_budget, settings.history_budget)
        assert quotas == self.TIER_QUOTAS[profile]

    @pytest.mark.parametrize("profile", list(TIER_TOTALS))
    def test_tier_drives_topk_eviction_and_obs_cap(self, profile):
        settings = _build_settings(context_profile=profile, **self.WIDE_WINDOW)

        assert (settings.rag_top_k, settings.history_evict_turns, settings.tool_obs_token_cap) == (
            self.TIER_PARAMS[profile]
        )
        # 掩码阈值：16k/32k 沿用 v1.0 语义；64k/128k"入层即折叠"（归因复核，
        # 大窗口不堆积观测原文）。custom 档不在表内，由显式键或默认值决定。
        assert settings.mask_turn_distance == (1 if profile in ("64k", "128k") else 2)
        assert settings.mask_token_threshold == 300

    def test_16k_tier_equals_v1_0_defaults(self):
        default = _build_settings()
        named = _build_settings(context_profile="16k")

        assert default.context_profile == "16k"
        for attr in ("context_total_budget", "hot_ratio", "warm_ratio", "cold_ratio", "history_ratio",
                     "hot_budget", "warm_budget", "cold_budget", "history_budget",
                     "mask_turn_distance", "mask_token_threshold", "rag_top_k",
                     "history_evict_turns", "tool_obs_token_cap"):
            assert getattr(named, attr) == getattr(default, attr)

    def test_explicit_total_budget_forces_custom(self):
        settings = _build_settings(
            context_profile="32k", context_total_budget=100000, llm_context_window=200000,
        )

        assert settings.context_profile == "custom"
        # custom = v1.0 语义：比例 x 总预算，Hot 不受绝对上限约束
        assert (settings.hot_budget, settings.warm_budget, settings.cold_budget,
                settings.history_budget) == (10000, 25000, 35000, 30000)
        # 未显式设置的档位驱动字段不取自被覆盖的 32k 档，回到默认值
        assert (settings.rag_top_k, settings.history_evict_turns, settings.tool_obs_token_cap) == (10, 2, 4000)

    def test_explicit_ratio_forces_custom(self):
        settings = _build_settings(warm_ratio=0.30, cold_ratio=0.30)

        assert settings.context_profile == "custom"
        assert (settings.warm_budget, settings.cold_budget) == (4915, 4915)

    def test_named_tier_fills_only_unset_fields(self):
        settings = _build_settings(
            context_profile="32k", llm_context_window=200000,
            mask_turn_distance=5, retrieval_rerank_topn=8,
        )

        assert settings.context_total_budget == 32768  # 未显式设置 -> 取档位值
        assert settings.mask_turn_distance == 5 and settings.rag_top_k == 8  # 显式设置优先

    def test_invalid_profile_rejected(self):
        with pytest.raises(ValidationError, match="context_profile 仅支持"):
            _build_settings(context_profile="48k")

    def test_tier_above_window_capacity_fails_fast(self):
        with pytest.raises(ValidationError, match="LLM_CONTEXT_WINDOW"):
            _build_settings(context_profile="64k")  # 默认窗口 65,536 -> 容量 60,130 < 65,536
        assert _build_settings(context_profile="32k").context_profile == "32k"  # 32,768 <= 60,130 通过

    def test_window_capacity_math(self):
        settings = _build_settings()

        assert settings.output_safety_margin == 1310  # 65,536 x 2% = 1,310.72 -> 1,310
        assert settings.window_capacity == 60130  # 65,536 - 4,096 - 1,310

    def test_tier_fill_does_not_mark_fields_as_set(self):
        """档位填充不是"显式设置"：来源追踪只反映用户提供的字段。"""
        settings = _build_settings(context_profile="32k", llm_context_window=200000)

        budget_keys = TestFieldSourceTracking.BUDGET_KEYS
        assert settings.context_total_budget == 32768
        assert not (budget_keys & settings.model_fields_set)


def test_backend_dir_points_to_backend():
    assert (BACKEND_DIR / "app" / "main.py").exists()
