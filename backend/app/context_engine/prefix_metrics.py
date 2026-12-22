"""前缀度量（v1.1，纯函数）：相邻轮次最长公共前缀、前缀稳定率、掩码过渡 tokens。

技术方案 §4.5 / §5：审计账单里的 ``session_prefix_*`` 只是"本轮装配意义上的会话前缀"，
跨轮真实可复用量必须以相邻两轮实际发出的提示做最长公共前缀（LCP）实测。本模块不依赖组装器
与存储，输入为消息序列（LangChain BaseMessage 或 OpenAI dict）。

- 序列化：先按 wire 协议转换（ToolMessage 映射为带 ``[工具观测]`` 前缀的 user 轮），再把每条消息
  写成 ``<|role|>\\n<content>\\n``；
- LCP：取两段序列化文本逐字节相同的前缀，再用 cl100k_base 计数（与 Token 审计同一编码）；
- 前缀稳定率：``LCP(prev, cur) / tokens(prev)``，即上一轮提示中有多大比例的 tokens 可被本轮直接复用；
- 掩码过渡 tokens：上一轮提示中仍是原文、本轮被折叠为占位符的原始观测 tokens
  （即上一轮审计的 ``mask_pending_tokens``），用来解释稳定率在掩码过渡轮次上的下降。
"""

from __future__ import annotations

from collections.abc import Sequence
from os.path import commonprefix

from pydantic import BaseModel

from app.core.llm import to_chat_messages
from app.core.tokens import count_tokens


def _wire(messages: Sequence) -> list[dict[str, str]]:
    if all(isinstance(m, dict) for m in messages):
        return [dict(m) for m in messages]
    return to_chat_messages(list(messages))


def serialize_prompt(messages: Sequence) -> str:
    """把一轮提示序列化成可比较的文本（角色标记 + 内容）。"""
    return "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in _wire(messages))


class PrefixComparison(BaseModel):
    """相邻两轮提示的前缀比较。"""

    lcp_tokens: int  # 最长公共前缀 tokens
    prev_tokens: int
    cur_tokens: int

    @property
    def stability(self) -> float:
        """前缀稳定率：上一轮提示中可被本轮直接复用的 tokens 占比。"""
        return (self.lcp_tokens / self.prev_tokens) if self.prev_tokens else 0.0


def compare_prompts(prev: Sequence, cur: Sequence) -> PrefixComparison:
    """计算两轮提示的最长公共前缀（逐字节相同前缀的 tokens）与各自的 tokens。"""
    prev_text, cur_text = serialize_prompt(prev), serialize_prompt(cur)
    return PrefixComparison(
        lcp_tokens=count_tokens(commonprefix([prev_text, cur_text])),
        prev_tokens=count_tokens(prev_text),
        cur_tokens=count_tokens(cur_text),
    )


def stability_series(prompts: Sequence[Sequence]) -> list[PrefixComparison]:
    """按轮次顺序给出提示序列，返回相邻轮次的比较结果（第 i 项对应第 i 轮 -> 第 i+1 轮）。"""
    return [compare_prompts(prev, cur) for prev, cur in zip(prompts, prompts[1:])]


def mean_stability(series: Sequence[PrefixComparison], *, last: int | None = None) -> float:
    """平均前缀稳定率；``last`` 只取最后 ``last`` 项（如第 6 轮起的三项）。"""
    items = list(series)[-last:] if last else list(series)
    return sum(item.stability for item in items) / len(items) if items else 0.0


def mask_transition_tokens(prev_mask_pending_tokens: int) -> int:
    """两轮之间的掩码过渡 tokens：上一轮仍是原文、本轮被折叠的原始观测 tokens。"""
    return int(prev_mask_pending_tokens)


def locked_layout(static: Sequence, history: Sequence, dynamic: Sequence, query: Sequence) -> list:
    """v1.1 锁定布局：L0 静态前缀 -> L1 历史区 -> L2 动态区 -> 当前问题。"""
    return [*static, *history, *dynamic, *query]


def legacy_layout(static: Sequence, history: Sequence, dynamic: Sequence, query: Sequence) -> list:
    """v1.0 布局（对照用）：L0 -> L2 动态区 -> L1 历史区 -> 当前问题。"""
    return [*static, *dynamic, *history, *query]
