"""POST /api/chat/stream —— 排障推理 SSE 流式接口。

事件流契约（与 EvoSopAgent.astream_events 同构，AGENTS.md §3）：

    routing -> tool_call* -> context_audit -> token* -> guard? -> answer? -> done

- 每个事件为一条 SSE 数据帧：``data: {json}\n\n``；
- token 增量实时透传（前端逐字渲染）；guard 事件携带 CitationGuard 裁决；
- 最终回复统一由 ``answer`` 事件给出（retry 场景以最后一次生成为准）；
- 异常时推送 ``{"type": "error", ...}`` 后关闭流，不让连接悬挂。
"""

from __future__ import annotations

import json
from functools import lru_cache

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.graph import EvoSopAgent, get_graph
from app.api.schemas import ChatRequest, HistoryItem

router = APIRouter(prefix="/api/chat", tags=["chat"])


@lru_cache
def _cached_agent() -> EvoSopAgent:
    """进程内共享的排障 Agent（测试可通过替换底层节点 Mock 注入）。"""
    return EvoSopAgent(graph=get_graph())


def get_agent() -> EvoSopAgent:
    return _cached_agent()


def _to_message(item: HistoryItem, index: int):
    if item.role == "assistant":
        return AIMessage(content=item.content)
    if item.role == "tool":
        return ToolMessage(
            content=item.content,
            tool_call_id=item.tool_call_id or f"hist_{index}",
            name=item.name or "unknown_tool",
        )
    return HumanMessage(content=item.content)


def _sse_frame(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """SSE 推送一次排障推理全链路事件（思考步骤/工具调用/审计账单/回复）。"""
    history = [_to_message(item, i) for i, item in enumerate(req.history)]
    agent = get_agent()

    async def event_source():
        try:
            async for event in agent.astream_events(req.question, history):
                yield _sse_frame(event)
        except Exception as exc:  # noqa: BLE001 —— 链路异常以 error 事件收尾，不让连接悬挂
            yield _sse_frame({"type": "error", "message": str(exc)})
            yield _sse_frame({"type": "done"})

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
