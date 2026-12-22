"""v1.1：LLM usage 采集与归一（httpx.MockTransport 注入，离线可复现）。

- 流式请求带 ``stream_options.include_usage``；Provider 以 400 拒绝时去掉该参数重发，输出不变；
- OpenAI（``prompt_tokens_details.cached_tokens``）与 DeepSeek（``prompt_cache_hit_tokens``）
  两种 usage 形态解析正确，归一为 ``LLMUsage``；
- 未返回 usage 时接收器为 None；usage 存在但两种缓存字段都没有时 ``cached_tokens`` 为 None。
"""

import json

import httpx

from app.core.config import Settings
from app.core.llm import LLMClient, LLMUsage, UsageSink, parse_usage

OPENAI_USAGE = {
    "prompt_tokens": 1200, "completion_tokens": 80, "total_tokens": 1280,
    "prompt_tokens_details": {"cached_tokens": 1024},
}
DEEPSEEK_USAGE = {
    "prompt_tokens": 1200, "completion_tokens": 80, "total_tokens": 1280,
    "prompt_cache_hit_tokens": 960, "prompt_cache_miss_tokens": 240,
}
DELTA = ({"choices": [{"delta": {"content": "你"}}]}, {"choices": [{"delta": {"content": "好"}}]})
SSE_HEADERS = {"content-type": "text/event-stream"}
MESSAGES = [{"role": "user", "content": "hi"}]


def _settings() -> Settings:
    return Settings(_env_file=None, llm_api_key="k", llm_base_url="http://llm.test/v1", rerank_api_key="k")


def _client(handler) -> tuple[LLMClient, httpx.AsyncClient]:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LLMClient(_settings(), client=http), http


def _sse(*frames) -> str:
    lines = [f"data: {json.dumps(frame, ensure_ascii=False)}" for frame in frames] + ["data: [DONE]"]
    return "\n\n".join(lines) + "\n\n"


class TestStreamUsage:
    async def test_openai_usage_shape_in_trailing_frame(self):
        seen: dict[str, dict] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["payload"] = json.loads(request.read())
            return httpx.Response(200, text=_sse(*DELTA, {"choices": [], "usage": OPENAI_USAGE}), headers=SSE_HEADERS)

        llm, http = _client(handler)
        sink = UsageSink()
        try:
            chunks = [chunk async for chunk in llm.chat_stream(MESSAGES, usage=sink)]
        finally:
            await http.aclose()

        assert chunks == ["你", "好"]  # usage 帧不产生输出
        assert seen["payload"]["stream"] is True
        assert seen["payload"]["stream_options"] == {"include_usage": True}
        assert sink.usage == LLMUsage(prompt_tokens=1200, completion_tokens=80, total_tokens=1280, cached_tokens=1024)

    async def test_deepseek_usage_beside_last_choice(self):
        last = {"choices": [{"delta": {"content": "好"}}], "usage": DEEPSEEK_USAGE}  # 部分服务把 usage 放在末帧旁

        llm, http = _client(lambda request: httpx.Response(200, text=_sse(DELTA[0], last), headers=SSE_HEADERS))
        sink = UsageSink()
        try:
            chunks = [chunk async for chunk in llm.chat_stream(MESSAGES, usage=sink)]
        finally:
            await http.aclose()

        assert chunks == ["你", "好"]
        assert sink.usage == LLMUsage(prompt_tokens=1200, completion_tokens=80, total_tokens=1280, cached_tokens=960)

    async def test_no_usage_frame_leaves_sink_none(self):
        llm, http = _client(lambda request: httpx.Response(200, text=_sse(*DELTA), headers=SSE_HEADERS))
        sink = UsageSink()
        try:
            chunks = [chunk async for chunk in llm.chat_stream(MESSAGES, usage=sink)]
        finally:
            await http.aclose()

        assert chunks == ["你", "好"] and sink.usage is None

    async def test_usage_without_cache_field_reports_none_not_zero(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        llm, http = _client(lambda request: httpx.Response(200, text=_sse(*DELTA, {"choices": [], "usage": usage}), headers=SSE_HEADERS))
        sink = UsageSink()
        try:
            _ = [chunk async for chunk in llm.chat_stream(MESSAGES, usage=sink)]
        finally:
            await http.aclose()

        assert sink.usage == LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cached_tokens=None)

    async def test_provider_rejecting_stream_options_falls_back_without_it(self):
        payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.read())
            payloads.append(payload)
            if "stream_options" in payload:
                return httpx.Response(400, json={
                    "error": {"message": "Unrecognized request argument supplied: stream_options",
                              "type": "invalid_request_error"},
                })
            return httpx.Response(200, text=_sse(*DELTA), headers=SSE_HEADERS)

        llm, http = _client(handler)
        sink = UsageSink()
        try:
            chunks = [chunk async for chunk in llm.chat_stream(MESSAGES, usage=sink)]
        finally:
            await http.aclose()

        assert chunks == ["你", "好"]  # 输出不变
        assert len(payloads) == 2
        assert "stream_options" in payloads[0] and "stream_options" not in payloads[1]
        assert payloads[1]["stream"] is True
        assert sink.usage is None

    async def test_stream_without_sink_is_unchanged(self):
        llm, http = _client(lambda request: httpx.Response(200, text=_sse(*DELTA), headers=SSE_HEADERS))
        try:
            chunks = [chunk async for chunk in llm.chat_stream(MESSAGES)]
        finally:
            await http.aclose()

        assert chunks == ["你", "好"]

    async def test_reasoning_tokens_parsed_from_completion_details(self):
        """推理模型在 completion_tokens_details.reasoning_tokens 单列思考 tokens。"""
        usage = {
            "prompt_tokens": 674, "completion_tokens": 300, "total_tokens": 974,
            "prompt_tokens_details": {"cached_tokens": 512},
            "completion_tokens_details": {"reasoning_tokens": 300},
        }
        llm, http = _client(lambda request: httpx.Response(
            200, text=_sse(DELTA[0], {"choices": [], "usage": usage}), headers=SSE_HEADERS,
        ))
        sink = UsageSink()
        try:
            _ = [chunk async for chunk in llm.chat_stream(MESSAGES, usage=sink)]
        finally:
            await http.aclose()

        assert sink.usage == LLMUsage(
            prompt_tokens=674, completion_tokens=300, total_tokens=974, cached_tokens=512, reasoning_tokens=300,
        )

    async def test_first_token_ms_counts_reasoning_delta_before_content(self):
        """推理模型先出 reasoning_content——首 token 延迟在该帧记录，正文增量照常只 yield content。"""
        role = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        reasoning = {"choices": [{"delta": {"reasoning_content": "先想一下"}}]}
        content = {"choices": [{"delta": {"content": "答"}}]}
        llm, http = _client(lambda request: httpx.Response(200, text=_sse(role, reasoning, content), headers=SSE_HEADERS))
        sink = UsageSink()
        try:
            chunks = [chunk async for chunk in llm.chat_stream(MESSAGES, usage=sink)]
        finally:
            await http.aclose()

        assert chunks == ["答"]  # 角色帧与推理帧不产出正文
        assert sink.first_token_ms is not None and sink.first_token_ms >= 0

    async def test_first_token_ms_stays_none_without_model_deltas(self):
        role_only = {"choices": [{"delta": {"role": "assistant", "content": ""}}]}
        llm, http = _client(lambda request: httpx.Response(200, text=_sse(role_only), headers=SSE_HEADERS))
        sink = UsageSink()
        try:
            _ = [chunk async for chunk in llm.chat_stream(MESSAGES, usage=sink)]
        finally:
            await http.aclose()

        assert sink.first_token_ms is None and sink.usage is None


class TestNonStreamUsage:
    async def test_chat_reports_usage(self):
        body = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": OPENAI_USAGE}
        llm, http = _client(lambda request: httpx.Response(200, json=body))
        sink = UsageSink()
        try:
            assert await llm.chat(MESSAGES, usage=sink) == "ok"
        finally:
            await http.aclose()

        assert sink.usage == LLMUsage(prompt_tokens=1200, completion_tokens=80, total_tokens=1280, cached_tokens=1024)


def test_parse_usage_tolerates_garbage():
    assert parse_usage(None) is None and parse_usage("x") is None
    assert parse_usage({"prompt_tokens": "abc"}) is None
    assert parse_usage({}) == LLMUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cached_tokens=None)
    # 两种缓存字段同时存在时以 OpenAI 字段为准；total_tokens 缺失时按两者之和
    assert parse_usage({"prompt_tokens": 7, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 5},
                        "prompt_cache_hit_tokens": 9}).cached_tokens == 5
    assert parse_usage({"prompt_tokens": 7, "completion_tokens": 3}).total_tokens == 10
    assert parse_usage(OPENAI_USAGE).reasoning_tokens is None  # Provider 未单列推理 tokens 时为 None
    assert parse_usage({"prompt_tokens": 1, "completion_tokens": 9,
                        "completion_tokens_details": {"reasoning_tokens": "x"}}) is None
