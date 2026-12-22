"""EvoSOP-Agent 全局配置模块。

基于 pydantic-settings 读取环境变量，配置优先级：
进程环境变量 > 仓库根 .env 文件 > 代码默认值。

启动时强制校验必填项（LLM_API_KEY / LLM_BASE_URL / RERANK_API_KEY），
缺失或为空则抛出 ValidationError，保证"快速失败"。
"""

import logging

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ 根目录（app/core/config.py 向上三级）
BACKEND_DIR = Path(__file__).resolve().parents[2]
# 仓库根目录（backend/ 上一级；.env 与 .env.example 置于仓库根）
REPO_ROOT = BACKEND_DIR.parent

# Hot 层（静态前缀）的绝对 Token 上限：不随档位放大，保证锁定期前缀小而稳（v1.1）
HOT_TOKEN_CAP = 1638


class ContextTier(BaseModel):
    """一个上下文档位的全部预算参数（v1.1）。

    四层比例为“占档位总预算的比例”，和为 1.0；各层配额 = int(总预算 x 比例)，
    其中 Hot 另受绝对上限 ``HOT_TOKEN_CAP`` 约束。``16k`` 档与 v1.0 的数值逐项相等。
    """

    name: str
    total_budget: int
    hot_ratio: float
    warm_ratio: float
    cold_ratio: float
    history_ratio: float
    rag_top_k: int
    history_evict_turns: int
    tool_obs_token_cap: int
    mask_turn_distance: int = 2
    mask_token_threshold: int = 300

    def settings_values(self) -> dict[str, float]:
        """档位 -> Settings 字段取值（未显式设置的字段由档位填充）。"""
        return {
            "context_total_budget": self.total_budget,
            "hot_ratio": self.hot_ratio,
            "warm_ratio": self.warm_ratio,
            "cold_ratio": self.cold_ratio,
            "history_ratio": self.history_ratio,
            "mask_turn_distance": self.mask_turn_distance,
            "mask_token_threshold": self.mask_token_threshold,
            "retrieval_rerank_topn": self.rag_top_k,
            "tool_obs_token_cap": self.tool_obs_token_cap,
            "history_evict_turns": self.history_evict_turns,
        }


# 命名档位表（技术方案 §4.1）；custom 档不在表内，由环境变量决定
CONTEXT_TIERS: dict[str, ContextTier] = {
    "16k": ContextTier(
        name="16k", total_budget=16384,
        hot_ratio=0.10, warm_ratio=0.25, cold_ratio=0.35, history_ratio=0.30,
        rag_top_k=10, history_evict_turns=2, tool_obs_token_cap=4000,
    ),
    "32k": ContextTier(
        name="32k", total_budget=32768,
        hot_ratio=0.05, warm_ratio=0.19, cold_ratio=0.33, history_ratio=0.43,
        rag_top_k=12, history_evict_turns=3, tool_obs_token_cap=4000,
    ),
    "64k": ContextTier(
        name="64k", total_budget=65536,
        hot_ratio=0.025, warm_ratio=0.117, cold_ratio=0.32, history_ratio=0.538,
        rag_top_k=15, history_evict_turns=4, tool_obs_token_cap=7052,
        # 入层即折叠（归因复核）：高档位历史配额大，原始工具观测长留会稀释注意力
        # （实测 64k 噪音准确率低于 16k 达 13.4pp，方向两次运行一致）。掩码轮距收紧到 1：
        # 上一轮及更早的工具观测即刻折叠为占位符——大窗口用于容纳更多对话轮与冷层证据，
        # 而非堆积观测原文。
        mask_turn_distance=1,
    ),
    "128k": ContextTier(
        name="128k", total_budget=131072,
        hot_ratio=0.0125, warm_ratio=0.08, cold_ratio=0.30, history_ratio=0.6075,
        rag_top_k=20, history_evict_turns=4, tool_obs_token_cap=15925,
        mask_turn_distance=1,  # 同 64k：入层即折叠
    ),
}

# 显式设置其中任一字段即进入 custom 档（v1.0 语义：比例 x 总预算，无压缩消融臂依赖此行为）
_BUDGET_OVERRIDE_KEYS = frozenset({
    "context_total_budget", "hot_ratio", "warm_ratio", "cold_ratio", "history_ratio",
})


class Settings(BaseSettings):
    """全局配置（环境变量命名大小写不敏感，如 LLM_API_KEY -> llm_api_key）。"""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- LLM 推理配置（必填，OpenAI 兼容协议） ----
    llm_api_key: str
    llm_base_url: str
    # 主力推理模型（Agent 生成节点）
    llm_model: str = "deepseek-chat"
    # 轻量快速模型（后台 Wiki 编译 / 判例摘要等低成本任务）
    llm_fast_model: str = "deepseek-chat"
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 120.0

    # ---- Rerank 重排配置（必填） ----
    rerank_api_key: str
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # ---- Embedding 向量化配置（可选；留空则复用 RERANK_API_KEY） ----
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    # api = OpenAI 兼容 /embeddings 接口；hash = 本地确定性字符 n-gram 嵌入（离线/测试用）
    embedding_provider: str = "api"
    embedding_batch_size: int = 32

    # ---- 检索引擎参数 ----
    retrieval_dense_topn: int = 20
    retrieval_bm25_topn: int = 20
    retrieval_rrf_k: int = 60
    retrieval_rerank_topn: int = 10

    # ---- Langfuse 可观测性（可选；为空时由 observability 层降级为 JSONL） ----
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"
    observability_mode: str = "auto"  # auto | langfuse | jsonl

    # ---- 数据目录 ----
    data_dir: Path = BACKEND_DIR / "data"
    raw_docs_dir: Path = BACKEND_DIR / "data" / "raw_docs"
    wiki_store_dir: Path = BACKEND_DIR / "data" / "wiki_store"
    qdrant_db_dir: Path = BACKEND_DIR / "data" / "qdrant_db"

    # ---- 上下文档位（v1.1，详见 AGENTS.md §5 与 技术方案 §4） ----
    # 16k | 32k | 64k | 128k | custom。默认 16k = 测量基线，数值与 v1.0 逐项相等。
    context_profile: str = "16k"
    # 模型窗口与输出预留：启动校验“档位预算 <= 窗口 - 输出预留 - max(256, 窗口 x 2%)”
    llm_context_window: int = 65536
    llm_max_output_tokens: int = 4096

    # ---- 四层上下文预算：默认值等于 16k 档；未显式设置时由所选档位填充 ----
    # 显式设置 context_total_budget 或任一 *_ratio 即进入 custom（v1.0 语义：比例 x 总预算）
    context_total_budget: int = 16384
    hot_ratio: float = 0.10
    warm_ratio: float = 0.25
    cold_ratio: float = 0.35
    history_ratio: float = 0.30
    # 目录索引的硬上限（v1.1：根索引与各域子索引分别适用）
    wiki_index_token_limit: int = 1000
    # 观测掩码触发阈值：距当前轮次 > mask_turn_distance 且长度 > mask_token_threshold
    mask_turn_distance: int = 2
    mask_token_threshold: int = 300
    # 档位驱动的其余参数（未显式设置时由所选档位填充；retrieval_rerank_topn 同时是 RAG Top-K）
    # 单条工具观测（ToolMessage 原文）的 Token 上限
    tool_obs_token_cap: int = 4000
    # 历史阶梯淘汰的对齐步长（按轮次组淘汰，起点序号 ≡ 1 (mod 步长)）
    history_evict_turns: int = 2

    # ---- 域预选（v1.1，确定性、零 LLM，见 app/retrieval/domain_router.py） ----
    # 停用词文件：为空或文件不存在时用代码内默认表；文件存在即完整替换（一行一个词，支持 # 注释）
    domain_stopwords_file: str = ""
    # 得分低于该阈值的域不进入候选；只做近零重叠的短路，不能用于识别越界问题
    domain_match_threshold: float = 0.01
    # 单轮最多预选的域数（= 最多加载的域子索引数）
    domain_top_k: int = 2

    # ---- 引用校验守卫（AGENTS.md §3.3） ----
    # 低置信度安全阈值：仅对 Rerank 分数生效（RRF 降级序分数量纲不同，不参与判定）
    citation_min_score: float = 0.30
    # 伪造/缺失引用的修正重试次数上限，耗尽后强制安全拒答
    citation_max_retries: int = 1

    # ---- 校验器 ----

    @field_validator("llm_api_key", "llm_base_url", "rerank_api_key")
    @classmethod
    def _required_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("必填配置不能为空白字符串")
        return value

    @field_validator("observability_mode")
    @classmethod
    def _validate_observability_mode(cls, value: str) -> str:
        allowed = {"auto", "langfuse", "jsonl"}
        if value not in allowed:
            raise ValueError(f"observability_mode 仅支持 {sorted(allowed)}，当前为 {value!r}")
        return value

    @field_validator("embedding_provider")
    @classmethod
    def _validate_embedding_provider(cls, value: str) -> str:
        allowed = {"api", "hash"}
        if value not in allowed:
            raise ValueError(f"embedding_provider 仅支持 {sorted(allowed)}，当前为 {value!r}")
        return value

    @field_validator("citation_min_score")
    @classmethod
    def _validate_citation_min_score(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"citation_min_score 必须在 [0, 1] 区间，当前为 {value}")
        return value

    @field_validator("citation_max_retries")
    @classmethod
    def _validate_citation_max_retries(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"citation_max_retries 不能为负数，当前为 {value}")
        return value

    @field_validator("domain_match_threshold")
    @classmethod
    def _validate_domain_match_threshold(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"domain_match_threshold 必须在 [0, 1] 区间，当前为 {value}")
        return value

    @field_validator("domain_top_k")
    @classmethod
    def _validate_domain_top_k(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"domain_top_k 至少为 1，当前为 {value}")
        return value

    @model_validator(mode="after")
    def _resolve_context_profile(self) -> "Settings":
        """解析上下文档位（v1.1）。

        - 非法的档位名直接报错；
        - 显式设置任一预算键（总预算或四层比例）-> 强制 custom（v1.0 语义）；
        - 命名档位下，未显式设置的档位驱动字段由档位表填充；
        - 四层比例之和必须为 1.0；
        - 启动校验：档位预算不得超过模型窗口余量（窗口 - 输出预留 - 安全余量）。
        """
        explicit = set(self.model_fields_set)
        allowed = [*CONTEXT_TIERS, "custom"]
        if self.context_profile not in allowed:
            raise ValueError(
                f"context_profile 仅支持 {allowed}，当前为 {self.context_profile!r}"
            )
        profile = self.context_profile
        if profile != "custom" and (_BUDGET_OVERRIDE_KEYS & explicit):
            profile = "custom"
        self.context_profile = profile
        if profile != "custom":
            for field, value in CONTEXT_TIERS[profile].settings_values().items():
                if field not in explicit:
                    setattr(self, field, value)
        # 档位填充不算"显式设置"：恢复来源追踪，model_fields_set 仍只反映用户提供的字段
        # （pydantic 的属性赋值会把字段追加进集合，不恢复会让后续解析误判为 custom）
        self.__pydantic_fields_set__.clear()
        self.__pydantic_fields_set__.update(explicit)

        total = self.hot_ratio + self.warm_ratio + self.cold_ratio + self.history_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"四层上下文配额比例之和必须为 1.0，当前为 {total:.6f}"
                f"（hot={self.hot_ratio}, warm={self.warm_ratio}, cold={self.cold_ratio}, history={self.history_ratio}）"
            )

        if self.context_total_budget > self.window_capacity:
            raise ValueError(
                f"上下文档位 {self.context_profile} 的预算 {self.context_total_budget} 超过模型窗口余量 "
                f"{self.window_capacity}（窗口 {self.llm_context_window} - 输出预留 {self.llm_max_output_tokens}"
                f" - 安全余量 {self.output_safety_margin}）：请调大 LLM_CONTEXT_WINDOW 或下调档位"
            )
        return self

    # ---- 派生属性 ----

    @property
    def hot_budget(self) -> int:
        """热上下文（System Prompt + 根索引）Token 预算；命名档位下受绝对上限约束。"""
        budget = int(self.context_total_budget * self.hot_ratio)
        return min(budget, HOT_TOKEN_CAP) if self.context_profile in CONTEXT_TIERS else budget

    @property
    def warm_budget(self) -> int:
        """温上下文（Wiki 词条正文）Token 预算。"""
        return int(self.context_total_budget * self.warm_ratio)

    @property
    def cold_budget(self) -> int:
        """冷上下文（Rerank 后的原始文档切片）Token 预算。"""
        return int(self.context_total_budget * self.cold_ratio)

    @property
    def history_budget(self) -> int:
        """对话记忆层（多轮历史与工具轨迹）Token 预算。"""
        return int(self.context_total_budget * self.history_ratio)

    @property
    def effective_embedding_api_key(self) -> str:
        """Embedding 密钥：未单独配置时复用 Rerank 密钥（同一供应商账号）。"""
        return self.embedding_api_key or self.rerank_api_key

    @property
    def output_safety_margin(self) -> int:
        """输出安全余量：max(256, 模型窗口 x 2%)。"""
        return max(256, int(self.llm_context_window * 0.02))

    @property
    def window_capacity(self) -> int:
        """模型窗口可用于输入上下文的容量：窗口 - 输出预留 - 安全余量。"""
        return self.llm_context_window - self.llm_max_output_tokens - self.output_safety_margin

    @property
    def rag_top_k(self) -> int:
        """RAG Top-K：命名档位下已由档位填充，custom 档下沿用 retrieval_rerank_topn。"""
        return self.retrieval_rerank_topn

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    """返回全局单例 Settings（首次调用读取 .env 并校验必填 API Key）。"""
    settings = Settings()
    # 防复发：命名档位下，档位驱动字段若被显式键覆盖会架空档位表
    # （如 .env 残留 RETRIEVAL_RERANK_TOPN=20 时，各档位的 RAG Top-K 全部钉死为 20）。
    # 预算类显式键走 custom 档属正常语义，不在此列。
    if settings.context_profile in CONTEXT_TIERS:
        overridden = sorted(
            field for field in settings.model_fields_set
            if field in ("retrieval_rerank_topn", "history_evict_turns",
                         "tool_obs_token_cap", "mask_turn_distance",
                         "mask_token_threshold")
        )
        if overridden:
            logging.getLogger(__name__).warning(
                "[tier] 命名档位 %s 下档位驱动字段被显式键覆盖：%s —— 档位表相应值不生效，"
                "请核对 .env 是否残留 v1.0 键",
                settings.context_profile, ", ".join(overridden))
    return settings
