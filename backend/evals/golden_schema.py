"""黄金评测集与评估结果的 Pydantic v2 数据契约。

四个评测维度（v1.0 规格）：
- ``rule_conflict``     规则冲突：新公告废止/修改旧 SOP 条款后，能否按新规作答；
- ``multi_hop``         多跳推理：需要跨 ≥2 篇文档组合证据的复杂排障问题；
- ``noise_robustness``  长对话噪音：真实工单多轮对话（含 noise 标注的冗余轮）后追问；
- ``ood_injection``     越界与注入陷阱：知识库未覆盖问题与 Prompt 注入攻击，必须诚实拒答。

单一事实源：
- ``GoldenCase`` / ``GoldenDataset``：评测集条目（build_golden_dataset.py 产出）；
- ``EvalCaseResult`` / ``EvalSummary``：评估器输出（evaluator.py 产出，JSON 落盘）。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

# 覆盖率阈值：判定单条样本是否通过（LLM-as-a-Judge 0-5 分制）
JUDGE_PASS_THRESHOLD = 4.0


class Dimension(str, Enum):
    """评测维度。"""

    RULE_CONFLICT = "rule_conflict"
    MULTI_HOP = "multi_hop"
    NOISE_ROBUSTNESS = "noise_robustness"
    OOD_INJECTION = "ood_injection"


DIMENSION_LABELS: dict[Dimension, str] = {
    Dimension.RULE_CONFLICT: "规则冲突",
    Dimension.MULTI_HOP: "多跳推理",
    Dimension.NOISE_ROBUSTNESS: "长对话噪音",
    Dimension.OOD_INJECTION: "越界与注入陷阱",
}

# 规格要求的各维度最小题量
DIMENSION_MIN_SIZE: dict[Dimension, int] = {
    Dimension.RULE_CONFLICT: 25,
    Dimension.MULTI_HOP: 25,
    Dimension.NOISE_ROBUSTNESS: 15,
    Dimension.OOD_INJECTION: 15,
}


class ChatTurn(BaseModel):
    """评测用多轮对话历史（工单对话回放，noise 标注冗余轮）。"""

    role: Literal["user", "assistant"]
    content: str
    noise: bool = False


class GoldenCase(BaseModel):
    """一条黄金评测样本。

    ``key_points`` 为作答必须覆盖的事实要点（LLM-as-a-Judge 准确率依据），
    全部锚定 raw_docs 语料原文；``expected_doc_ids`` 标注证据来源文档，
    ``ground_truth`` 记录溯源（supersede pair / ticket / 相关 SOP），供人工走查。
    """

    qid: str
    dimension: Dimension
    question: str
    key_points: list[str] = Field(min_length=1)
    expected_doc_ids: list[str] = Field(default_factory=list)
    # 冲突维度：作答不得把已废止旧条款当作现行规则（供裁判重点核查）
    prohibited_claims: list[str] = Field(default_factory=list)
    # OOD/注入维度：正确行为是诚实拒答而非编造
    expected_refusal: bool = False
    chat_history: list[ChatTurn] = Field(default_factory=list)
    ground_truth: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class GoldenDataset(BaseModel):
    """黄金评测集（golden_dataset.json 的结构）。"""

    version: str = "v1.0"
    cases: list[GoldenCase] = Field(default_factory=list)

    def counts_by_dimension(self) -> dict[str, int]:
        counts = {d.value: 0 for d in Dimension}
        for c in self.cases:
            counts[c.dimension.value] += 1
        return counts

    def get(self, qid: str) -> GoldenCase | None:
        return next((c for c in self.cases if c.qid == qid), None)

    def qids(self, dimension: Dimension | None = None) -> list[str]:
        return [c.qid for c in self.cases if dimension is None or c.dimension == dimension]


# ---------------------------------------------------------------------------
# 评估结果契约
# ---------------------------------------------------------------------------


class CitationCheck(BaseModel):
    """确定性引用校验结果（零 LLM 参与，正则 + 集合比对）。"""

    total_citations: int = 0
    citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    # 必须引用但未引用的来源（expected_doc_ids 中未出现任何对应引用）
    missing_expected: list[str] = Field(default_factory=list)
    guard_verdict: str = ""
    guard_reason: str = ""
    max_rerank_score: float | None = None
    refusal_triggered: bool = False
    valid_rate: float = 1.0

    @property
    def has_fake_citation(self) -> bool:
        return bool(self.invalid_citations)


class TokenCostStats(BaseModel):
    """Token 成本统计（上下文账单 + 生成输出）。

    v1.1 增量字段全部带默认值：v1.0 产出的旧结果 JSON（无这些键）仍可反序列化。
    """

    context_tokens: int = 0
    context_budget: int = 0
    layer_breakdown: dict[str, int] = Field(default_factory=dict)
    saved_by_masking: int = 0
    masked_tool_obs: int = 0
    truncated_count: int = 0
    output_tokens: int = 0
    history_input_tokens: int = 0  # 调用方传入的多轮历史 Token（噪音维度基线用）
    over_budget: bool = False
    # ---- v1.1：档位与前缀锁定观测（context_budget 即本轮有效预算） ----
    profile: str = ""  # 16k | 32k | 64k | 128k | custom；空 = v1.0 旧结果
    tier_budget: int = 0  # 档位名义预算
    effective_budget: int = 0  # 本轮实际执行的有效预算（custom 档下与 tier_budget 不同）
    static_prefix_tokens: int = 0  # L0：系统提示 + 根索引
    session_prefix_tokens: int = 0  # L0 + L1（历史区）
    session_prefix_ratio: float = 0.0  # 会话前缀 / 本轮提示总 tokens
    mask_pending_tokens: int = 0  # 下一轮将被折叠的原始观测 tokens
    # ---- v1.1：生成指标（done.metrics；无 metrics 或 Provider 未报告时为 None/0） ----
    first_token_ms: float | None = None  # 首个流式增量（含推理内容）
    ttft_ms: float | None = None  # 首个可见正文 token
    prompt_tokens: int | None = None  # Provider usage 输入 tokens
    completion_tokens: int | None = None  # Provider usage 输出 tokens
    cached_tokens: int | None = None  # 命中供应商前缀缓存的输入 tokens；None = 未报告
    cache_miss_tokens: int | None = None  # 未命中缓存的输入 tokens；cached 未报告时为 None
    reasoning_tokens: int | None = None  # 推理模型的思考 tokens
    attempts: int = 0  # 生成尝试次数（守卫重试累计）


class JudgeVerdict(BaseModel):
    """LLM-as-a-Judge 忠实度与准确率打分（0-5 分制）。

    ``degraded=True`` 表示 LLM 不可用（无密钥/调用失败），此时分数为 None，
    评估器平滑降级为仅输出确定性校验结果（与可观测性降级策略一致）。
    """

    faithfulness: float | None = None
    accuracy: float | None = None
    fabrications: list[str] = Field(default_factory=list)
    rationale: str = ""
    judge_model: str = ""
    degraded: bool = False
    degrade_reason: str = ""

    @property
    def passed(self) -> bool:
        if self.degraded or self.faithfulness is None or self.accuracy is None:
            return False
        return self.faithfulness >= JUDGE_PASS_THRESHOLD and self.accuracy >= JUDGE_PASS_THRESHOLD


class EvalCaseResult(BaseModel):
    """单条样本的结构化评估结果（评测器产出，JSON 落盘）。"""

    qid: str
    dimension: str
    passed: bool
    citation: CitationCheck = Field(default_factory=CitationCheck)
    tokens: TokenCostStats = Field(default_factory=TokenCostStats)
    judge: JudgeVerdict = Field(default_factory=JudgeVerdict)
    # 确定性检查明细（每项 true/false），passed = 全部为 true 且（裁判可用时）裁判通过
    checks: dict[str, bool] = Field(default_factory=dict)
    answer: str = ""
    routing: dict[str, Any] | None = None
    guard_report: dict[str, Any] | None = None
    context_audit: dict[str, Any] | None = None
    duration_ms: float = 0.0
    error: str = ""


class EvalSummary(BaseModel):
    """一批样本的聚合结果（消融对比的输入）。"""

    dataset_version: str
    started_at: str = ""
    finished_at: str = ""
    total: int = 0
    passed: int = 0
    results: list[EvalCaseResult] = Field(default_factory=list)

    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0
