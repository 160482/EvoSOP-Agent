"""反馈闭环层：工单排障经验沉淀 Worker（Self-Evolving Loop）。

接收用户确认解决的会话轨迹与补充备注，经轻量 LLM 提炼结构化判例
（触发条件 -> 根因 -> 处置动作），合并写入对应 Wiki 词条的 ## 实战判例 章节，
供 Agent 后续问答经 read_wiki 温层直接命中。
"""

from app.feedback.worker import (
    CaseDraft,
    FeedbackReport,
    FeedbackSubmission,
    FeedbackWorker,
    TopicChoice,
)

__all__ = [
    "CaseDraft",
    "FeedbackReport",
    "FeedbackSubmission",
    "FeedbackWorker",
    "TopicChoice",
]
