"""LLM 客户端封装（OpenAI 兼容 /chat/completions 协议，异步 + 重试）。

- 主力推理模型 settings.llm_model；后台编译/摘要用低成本快模型 settings.llm_fast_model；
- 兼容推理型模型（content 为空但 reasoning_content 占用时给出明确错误提示）；
- chat_json()：JSON 模式输出（先尝试 response_format，Provider 不支持时降级为
  prompt 约束 + 代码围栏剥离），解析失败自动带错误反馈重试一次。
- chat_stream()：SSE 流式生成（Agent Generator 节点逐块推送前端）；请求带
  ``stream_options.include_usage``，Provider 拒绝时去掉该参数重发；流末的 usage 帧归一为
  ``LLMUsage`` 写入调用方传入的 ``UsageSink``（v1.1，），并记录首 token 延迟
  ``UsageSink.first_token_ms``（v1.1，：推理模型先出 reasoning_content，需与首个正文 token 区分）。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from functools import lru_cache

import httpx
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.http_safe import LoopSafeHttp

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?|\n?```\s*$", re.MULTILINE)


class LLMError(RuntimeError):
    """LLM 调用或解析失败。"""


class LLMUsage(BaseModel):
    """一次 LLM 调用的用量（归一化，兼容 OpenAI 与 DeepSeek 两种响应形态）。

    ``cached_tokens`` 是命中 Provider 前缀缓存的输入 tokens：取 OpenAI 的
    ``prompt_tokens_details.cached_tokens``，没有时取 DeepSeek 的 ``prompt_cache_hit_tokens``。
    两者都没有时为 None（Provider 未报告），区别于 0（报告了但未命中）。
    ``reasoning_tokens`` 是推理模型的思考 tokens（``completion_tokens_details.reasoning_tokens``，
    已包含在 ``completion_tokens`` 内）；非推理模型或 Provider 未单列时为 None。
    """

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None


class UsageSink(BaseModel):
    """单次调用的用量接收器：调用方创建并传入，调用结束后读取。

    客户端实例在进程内共享（``build_llm_client`` 带缓存），usage 不能存在客户端属性上，
    否则并发请求会互相覆盖。

    ``first_token_ms``：流式调用的首 token 延迟——从发起请求到收到首个带增量的数据帧。
    推理模型会先输出 ``reasoning_content`` 再输出正文，所以它是预填充 + 排队延迟的近似；
    "首个可见正文 token"的延迟（TTFT）由调用方自行计时。
    """

    usage: LLMUsage | None = None
    first_token_ms: float | None = None


def parse_usage(usage: object) -> LLMUsage | None:
    """把响应里的 ``usage`` 对象归一为 LLMUsage；缺失或形态不合法时返回 None。"""
    if not isinstance(usage, dict):
        return None
    try:
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or prompt + completion)
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if cached is None:
            cached = usage.get("prompt_cache_hit_tokens")
        cached = int(cached) if cached is not None else None
        completion_details = usage.get("completion_tokens_details")
        reasoning = completion_details.get("reasoning_tokens") if isinstance(completion_details, dict) else None
        reasoning = int(reasoning) if reasoning is not None else None
    except (TypeError, ValueError):
        return None
    return LLMUsage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=total,
        cached_tokens=cached, reasoning_tokens=reasoning,
    )


class LLMClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self.api_key = settings.llm_api_key
        self.base_url = settings.llm_base_url.rstrip("/")
        self.model = settings.llm_model
        self.fast_model = settings.llm_fast_model
        self._http = LoopSafeHttp(
            lambda: httpx.AsyncClient(
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=httpx.Timeout(settings.llm_timeout_seconds, connect=15.0),
            ),
            injected=client,
        )

    @property
    def _client(self) -> httpx.AsyncClient:
        """当前事件循环可用的 httpx 客户端（跨 asyncio.run 复用时自动重建）。"""
        return self._http.get()

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        usage: UsageSink | None = None,
    ) -> str:
        settings = self.settings
        payload: dict = {
            "model": model or self.model,
            "messages": messages,
            # 输出上限缺省取 settings.llm_max_output_tokens（档位启动校验预留的那一部分）
            "max_tokens": max_tokens or settings.llm_max_output_tokens,
        }
        payload["temperature"] = settings.llm_temperature if temperature is None else temperature
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
                if resp.status_code == 400 and json_mode and "response_format" in resp.text:
                    # Provider 不支持 response_format：降级为 prompt 约束重发
                    payload.pop("response_format", None)
                    payload["messages"] = messages + [
                        {"role": "user", "content": "（请只输出一个合法 JSON 对象，不要任何其他文本）"}
                    ]
                    continue
                resp.raise_for_status()
                body = resp.json()
                if usage is not None:
                    usage.usage = parse_usage(body.get("usage"))
                message = body["choices"][0]["message"]
                content = (message.get("content") or "").strip()
                if not content:
                    raise LLMError(
                        "LLM 返回空 content（reasoning 模型可能被 max_tokens 截断，"
                        f"finish_reason={body['choices'][0].get('finish_reason')}），"
                        "请增大 max_tokens"
                    )
                return content
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 —— 网络/5xx 统一退避重试
                last_err = exc
                await asyncio.sleep(1.5 * (attempt + 1))
        raise LLMError(f"LLM 调用失败（已重试 3 次）：{last_err}")

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        usage: UsageSink | None = None,
    ) -> AsyncIterator[str]:
        """流式生成（OpenAI 兼容 SSE）：逐块 yield 正文增量。

        - 已产出增量后中断不重试（避免重复输出）；尚未产出时按 3 次退避重试；
        - 仅 yield delta.content，跳过 reasoning_content / 角色帧 / [DONE]；
        - 流内嵌 error JSON 视为失败并抛 LLMError；
        - 请求带 ``stream_options.include_usage``；Provider 以 400 拒绝该参数时去掉它重发。
          流末的 usage 帧归一为 LLMUsage 写入 ``usage``（调用方传入的接收器），未返回则保持 None；
        - ``usage.first_token_ms`` 在收到首个带增量的数据帧时记录（正文或推理内容都算）。
        """
        settings = self.settings
        payload: dict = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens or settings.llm_max_output_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        payload["temperature"] = settings.llm_temperature if temperature is None else temperature

        last_err: Exception | None = None
        for attempt in range(3):
            emitted = 0
            started = time.perf_counter()
            try:
                async with self._client.stream(
                    "POST", f"{self.base_url}/chat/completions", json=payload
                ) as resp:
                    if (
                        resp.status_code == 400
                        and "stream_options" in payload
                        and "stream_options" in (await resp.aread()).decode("utf-8", "replace")
                    ):
                        # Provider 不支持 stream_options：去掉该参数重发（与 response_format 的降级同构）
                        payload.pop("stream_options", None)
                        continue
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if usage is not None:
                            if usage.first_token_ms is None and _is_model_delta(line):
                                usage.first_token_ms = round((time.perf_counter() - started) * 1000, 2)
                            frame = _extract_stream_usage(line)
                            if frame is not None:
                                usage.usage = parse_usage(frame)
                        content = _extract_stream_content(line)
                        if content:
                            emitted += 1
                            yield content
                    return
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 —— 网络/5xx 统一退避重试
                last_err = exc
                if emitted:  # 已有增量输出：中断重试会导致重复，直接失败
                    raise LLMError(f"流式响应中断（已输出 {emitted} 块）：{exc}") from exc
                await asyncio.sleep(1.5 * (attempt + 1))
        raise LLMError(f"LLM 流式调用失败（已重试 3 次）：{last_err}")

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """要求 JSON 输出并解析；解析失败把错误反馈给模型重试一次。"""
        for attempt in range(2):
            content = await self.chat(messages, model=model, max_tokens=max_tokens)
            try:
                return _parse_json_loose(content)
            except Exception as exc:  # noqa: BLE001
                if attempt == 1:
                    raise LLMError(f"LLM 输出无法解析为 JSON：{exc}\n原始输出：\n{content}") from exc
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"你的输出解析失败（{exc}）。请只输出合法 JSON 对象，不要代码围栏与解释。"},
                ]
        raise LLMError("unreachable")


def _extract_stream_content(line: str) -> str | None:
    """从一条 SSE 行提取正文增量；非数据行 / 角色帧 / [DONE] / 空增量返回 None。"""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return None
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return None
    if obj.get("error"):
        raise LLMError(f"流式响应返回错误：{obj['error']}")
    choices = obj.get("choices") or []
    if not choices:
        return None
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if content else None


def _is_model_delta(line: str) -> bool:
    """该 SSE 行是否带模型增量（正文或推理内容）——用于记录首 token 延迟；角色帧与空增量不算。"""
    line = line.strip()
    if not line.startswith("data:"):
        return False
    data = line[5:].strip()
    if data == "[DONE]":
        return False
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return False
    choices = obj.get("choices") or [] if isinstance(obj, dict) else []
    if not choices:
        return False
    delta = choices[0].get("delta") or {}
    return bool(delta.get("content") or delta.get("reasoning_content"))


def _extract_stream_usage(line: str) -> dict | None:
    """从一条 SSE 行提取 usage 对象。

    开启 include_usage 后，OpenAI 兼容服务在流末单独发一帧 ``choices`` 为空、带 ``usage`` 的数据；
    部分服务把 usage 放在最后一帧的 choices 旁。两种形态在这里都能取到。
    """
    line = line.strip()
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if data == "[DONE]":
        return None
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return None
    frame = obj.get("usage") if isinstance(obj, dict) else None
    return frame if isinstance(frame, dict) else None


def to_chat_messages(messages) -> list[dict[str, str]]:
    """LangChain BaseMessage 序列 -> OpenAI /chat/completions 消息格式（Generator 适配）。

    工具观测（ToolMessage）映射为 user 轮并加 ``[工具观测]`` 前缀：多数 OpenAI 兼容
    Provider 的 wire 协议要求 tool 消息与 assistant tool_calls 成对出现，而本项目的
    工具轨迹仅是对话记忆层素材（温/冷知识另有专用 XML 沙盒），故以用户轮回放最稳。
    """
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    out: list[dict[str, str]] = []
    for m in messages:
        if m.type in ("tool", "function"):
            name = getattr(m, "name", "") or ""
            prefix = f"[工具观测 | 工具: {name}] " if m.type == "tool" else "[工具观测] "
            out.append({"role": "user", "content": prefix + str(m.content)})
            continue
        out.append({"role": role_map.get(m.type, m.type), "content": str(m.content)})
    return out


def _parse_json_loose(content: str) -> dict:
    """宽容解析：剥离代码围栏/前后缀后取首个 JSON 对象。"""
    cleaned = _FENCE_RE.sub("", content.strip())
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("未找到 JSON 对象")
    return json.loads(cleaned[start:end + 1])


@lru_cache
def build_llm_client() -> LLMClient:
    return LLMClient(get_settings())
