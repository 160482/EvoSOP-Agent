"""观测掩码（Observation Masking）与历史轨迹压缩器。

规则（AGENTS.md §3.2 契约）：
- 轮次归属：以 HumanMessage 为界切分轮次，ToolMessage 归属其前面最近的用户提问轮；
- 折叠条件：工具结果距离最近一轮 >= mask_turn_distance（默认 2，即"最近 2 轮保持原样"）
  且原文长度 > mask_token_threshold（默认 300 tokens）；
- 折叠格式（契约占位符）：
  `[观测已折叠 | 工具: {name} | 来源: {ids} | 原始长度: {tokens} tokens]`
- 本函数为纯函数：不修改输入列表，返回新列表与审计报告（MaskingReport）。

DoD 口径：6 轮含冗长工具结果的对话 -> 早期 4 轮折叠、最近 2 轮原样、压缩率 > 50%。
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage
from pydantic import BaseModel, Field

from app.core.tokens import count_tokens

PLACEHOLDER_TEMPLATE = (
    "[观测已折叠 | 工具: {tool_name} | 来源: {source_ids} | 原始长度: {tokens} tokens]"
)
PLACEHOLDER_RE = re.compile(r"^\[观测已折叠 \| 工具: .+?\]$")


class MaskedItem(BaseModel):
    """一条被折叠的工具观测。"""

    turn: int  # 1-based 轮次
    distance_from_latest: int
    tool_name: str
    source_ids: list[str] = Field(default_factory=list)
    original_tokens: int


class MaskingReport(BaseModel):
    original_tokens: int
    masked_tokens: int
    saved_tokens: int
    masked_count: int
    compression_ratio: float  # saved_tokens / original_tokens
    masked_items: list[MaskedItem] = Field(default_factory=list)


def _tool_name(msg: ToolMessage) -> str:
    return msg.name or (msg.additional_kwargs or {}).get("name") or "unknown_tool"


def _source_ids(msg: ToolMessage) -> list[str]:
    """来源 ID：优先取工具结果挂载的 source_ids（如检索命中的 chunk_id），否则用 tool_call_id。"""
    kw = msg.additional_kwargs or {}
    ids = kw.get("source_ids")
    if isinstance(ids, list) and ids:
        return [str(i) for i in ids]
    if msg.tool_call_id:
        return [msg.tool_call_id]
    return ["unknown_source"]


def _assign_turns(messages: list[BaseMessage]) -> list[int]:
    """给每条消息标注轮次（1-based）：HumanMessage 开启新轮，后续消息归属该轮。"""
    turns: list[int] = []
    current = 0
    for msg in messages:
        if msg.type == "human":
            current += 1
        turns.append(current)
    return turns


def mask_history(
    messages: list[BaseMessage],
    *,
    mask_turn_distance: int = 2,
    token_threshold: int = 300,
) -> tuple[list[BaseMessage], MaskingReport]:
    """扫描多轮工具轨迹并折叠冗长观测；返回（新消息列表, 审计报告）。

    - 保留最近 mask_turn_distance 轮的工具原文（当前轮与上一轮）；
    - 更早轮次中长度 > token_threshold 的 ToolMessage 替换为契约占位符；
    - 已是占位符的内容不再处理（幂等）。
    """
    if not messages:
        return list(messages), MaskingReport(
            original_tokens=0, masked_tokens=0, saved_tokens=0,
            masked_count=0, compression_ratio=0.0,
        )

    turns = _assign_turns(messages)
    latest_turn = max(turns) if turns else 0

    original_tokens = sum(count_tokens(str(m.content)) for m in messages)
    masked_items: list[MaskedItem] = []
    masked_messages: list[BaseMessage] = []

    for msg, turn in zip(messages, turns):
        if not isinstance(msg, ToolMessage):
            masked_messages.append(msg)
            continue

        content = str(msg.content)
        if PLACEHOLDER_RE.match(content.strip()):  # 幂等：已是占位符
            masked_messages.append(msg)
            continue

        distance = latest_turn - turn
        tokens = count_tokens(content)
        if distance >= mask_turn_distance and tokens > token_threshold:
            item = MaskedItem(
                turn=turn, distance_from_latest=distance,
                tool_name=_tool_name(msg), source_ids=_source_ids(msg),
                original_tokens=tokens,
            )
            masked_items.append(item)
            placeholder = PLACEHOLDER_TEMPLATE.format(
                tool_name=item.tool_name,
                source_ids=",".join(item.source_ids),
                tokens=tokens,
            )
            masked_messages.append(ToolMessage(
                content=placeholder,
                tool_call_id=msg.tool_call_id,
                name=msg.name,
                additional_kwargs={**(msg.additional_kwargs or {}), "masked": True},
            ))
        else:
            masked_messages.append(msg)

    masked_tokens = sum(count_tokens(str(m.content)) for m in masked_messages)
    saved = max(0, original_tokens - masked_tokens)
    report = MaskingReport(
        original_tokens=original_tokens,
        masked_tokens=masked_tokens,
        saved_tokens=saved,
        masked_count=len(masked_items),
        compression_ratio=(saved / original_tokens) if original_tokens else 0.0,
        masked_items=masked_items,
    )
    return masked_messages, report


def count_messages_tokens(messages: list[BaseMessage]) -> int:
    """消息列表 Token 总数（供 ContextAssembler 预算分配复用）。"""
    return sum(count_tokens(str(m.content)) for m in messages)
