"""Agent 层：LangGraph 状态机（Router -> Tools -> Assembler -> Generator -> CitationGuard）。

核心交付：AgentState / 双引擎工具 / 四节点状态机 / 事件流门面；
CitationGuard：确定性引用校验 + 修正重试环 + 低置信度安全拒答。
"""

from app.agent.graph import EvoSopAgent, RunResult, build_graph, get_graph
from app.agent.guard import SAFE_REFUSAL_TEMPLATE, extract_citations
from app.agent.state import AgentState, GuardReport, RouterPlan, ToolEvent

__all__ = [
    "AgentState",
    "EvoSopAgent",
    "GuardReport",
    "RouterPlan",
    "RunResult",
    "SAFE_REFUSAL_TEMPLATE",
    "ToolEvent",
    "build_graph",
    "extract_citations",
    "get_graph",
]
