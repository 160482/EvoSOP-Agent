"""LangGraph 排障推理状态机：
Router -> Tools -> Assemble -> Generator -> CitationGuard（条件重试环）。

- ``build_graph()``  ：装配 StateGraph。Generator 产出后进入 CitationGuard 守卫：
  引用全部合法 -> END；伪造/缺失引用且未超重试上限 -> 带反馈回到 Generator 修正；
  低置信度或重试耗尽 -> 守卫直接写入标准安全拒答模板后 END；
- ``EvoSopAgent``    ：高层运行门面。``astream_events`` 输出结构化事件流
  （routing / tool_call / context_audit / token / answer / guard / done，与
  SSE 事件契约同构；v1.1 起 ``done`` 附带末次生成的 ``metrics``），``run`` 聚合为单次 RunResult；
- 每个节点经 @observe 上报 Langfuse Span（jsonl 降级模式写入本地 trace.jsonl）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache

from pydantic import BaseModel, Field

from app.agent.guard import guard_node
from app.agent.nodes import assemble_node, generate_node, router_node, tools_node
from app.agent.state import AgentState, GenerationMetrics, GuardReport, RouterPlan, ToolEvent
from app.context_engine.assembler import ContextAuditReport
from langgraph.graph import END, START, StateGraph


def _route_after_guard(state: AgentState) -> str:
    """守卫条件边：retry -> 回到 Generator 修正；pass/refuse -> 结束。"""
    return "generate" if state.get("guard_verdict") == "retry" else END


def build_graph():
    """装配排障推理状态机（每调用一次编译一份，便于测试注入）。"""
    g = StateGraph(AgentState)
    g.add_node("router", router_node)
    g.add_node("tools", tools_node)
    g.add_node("assemble", assemble_node)
    g.add_node("generate", generate_node)
    g.add_node("guard", guard_node)
    g.add_edge(START, "router")
    g.add_edge("router", "tools")
    g.add_edge("tools", "assemble")
    g.add_edge("assemble", "generate")
    g.add_edge("generate", "guard")
    g.add_conditional_edges("guard", _route_after_guard, {"generate": "generate", END: END})
    return g.compile()


@lru_cache
def get_graph():
    """进程内共享的已编译状态机。"""
    return build_graph()


class RunResult(BaseModel):
    """单轮运行的聚合结果（CLI / API 复用）。"""

    plan: RouterPlan | None = None
    tool_events: list[ToolEvent] = Field(default_factory=list)
    context_audit: ContextAuditReport | None = None
    answer: str = ""
    guard_report: GuardReport | None = None
    metrics: GenerationMetrics | None = None  # v1.1：末次生成尝试的指标（生成失败时为 None）

    @property
    def executed_tools(self) -> list[str]:
        """实际成功执行的工具名（去重保序）。"""
        seen: list[str] = []
        for ev in self.tool_events:
            if ev.ok and ev.tool not in seen:
                seen.append(ev.tool)
        return seen


class EvoSopAgent:
    """高层运行门面：事件流输出与结果聚合。"""

    def __init__(self, graph=None):
        self.graph = graph if graph is not None else get_graph()

    async def astream_events(
        self, question: str, chat_history: list | None = None
    ) -> AsyncIterator[dict]:
        """运行一轮排障推理，逐个产出结构化事件（含生成期 token 增量与守卫裁决）。"""
        initial: AgentState = {
            "question": question,
            "chat_history": list(chat_history or []),
        }
        metrics: GenerationMetrics | None = None
        async for mode, payload in self.graph.astream(
            initial, stream_mode=["updates", "custom"]
        ):
            if mode == "custom":
                if isinstance(payload, dict) and "type" in payload:
                    yield payload
                continue
            for node, delta in payload.items():
                if node == "router" and delta.get("plan") is not None:
                    yield {
                        "type": "routing",
                        "plan": delta["plan"].model_dump(),
                        "wiki_index": delta.get("wiki_index", ""),
                        # v1.1 只增不改：域预选得分与本轮实际加载的域子索引（无域过阈值时为空列表）
                        "domains": [s.model_dump() for s in delta.get("domain_scores", [])],
                        "domain_indexes_loaded": list(delta.get("domain_indexes_loaded", [])),
                        "domain_source": delta.get("domain_source", "question"),
                    }
                elif node == "tools":
                    for event in delta.get("tool_events", []):
                        yield {"type": "tool_call", "event": event.model_dump()}
                elif node == "assemble" and delta.get("context_audit") is not None:
                    yield {
                        "type": "context_audit",
                        "audit": delta["context_audit"].model_dump(),
                    }
                elif node == "guard" and delta.get("guard_report") is not None:
                    yield {
                        "type": "guard",
                        "report": delta["guard_report"].model_dump(),
                    }
                    if delta.get("answer") is not None:  # 安全拒答：守卫直接产出
                        yield {"type": "answer", "answer": delta["answer"]}
                elif node == "generate" and delta.get("answer") is not None:
                    metrics = delta.get("generation_metrics") or metrics
                    yield {"type": "answer", "answer": delta["answer"]}
        # v1.1 只增不改：done 事件附带末次生成尝试的指标（未进入生成节点或生成失败时无该字段）
        done: dict = {"type": "done"}
        if metrics is not None:
            done["metrics"] = metrics.model_dump()
        yield done

    async def run(self, question: str, chat_history: list | None = None) -> RunResult:
        """聚合运行：消费全部事件，返回单次 RunResult。"""
        result = RunResult()
        async for event in self.astream_events(question, chat_history):
            etype = event["type"]
            if etype == "routing":
                result.plan = RouterPlan.model_validate(event["plan"])
            elif etype == "tool_call":
                result.tool_events.append(ToolEvent.model_validate(event["event"]))
            elif etype == "context_audit":
                result.context_audit = ContextAuditReport.model_validate(event["audit"])
            elif etype == "guard":
                result.guard_report = GuardReport.model_validate(event["report"])
            elif etype == "answer":
                result.answer = event["answer"]  # retry 场景以最后一次为准
            elif etype == "done" and event.get("metrics"):
                result.metrics = GenerationMetrics.model_validate(event["metrics"])
        return result
