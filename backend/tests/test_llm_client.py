"""v1.1：LLM 客户端默认输出上限取自配置。

用 httpx.MockTransport 注入，校验非流式与流式请求体的 max_tokens：
未显式传入时等于 settings.llm_max_output_tokens，显式传入时以传入值为准。
"""

import json

import httpx

from app.core.config import Settings
from app.core.llm import LLMClient


def _settings(**overrides) -> Settings:
    kwargs = {
        "llm_api_key": "k", "llm_base_url": "http://llm.test/v1", "rerank_api_key": "k",
        "llm_max_output_tokens": 2048,
    }
    kwargs.update(overrides)
    return Settings(_env_file=None, **kwargs)


def _client(settings: Settings, handler) -> tuple[LLMClient, httpx.AsyncClient]:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LLMClient(settings, client=http), http


async def test_chat_default_max_tokens_from_settings():
    captured: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.read())
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )

    llm, http = _client(_settings(), handler)
    try:
        assert await llm.chat([{"role": "user", "content": "hi"}]) == "ok"
        assert captured["json"]["max_tokens"] == 2048

        await llm.chat([{"role": "user", "content": "hi"}], max_tokens=512)
        assert captured["json"]["max_tokens"] == 512  # 显式传入优先
    finally:
        await http.aclose()


async def test_chat_stream_default_max_tokens_from_settings():
    captured: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.read())
        body = (
            'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    llm, http = _client(_settings(llm_max_output_tokens=1024), handler)
    try:
        chunks = [chunk async for chunk in llm.chat_stream([{"role": "user", "content": "hi"}])]

        assert chunks == ["你", "好"]
        assert captured["json"]["max_tokens"] == 1024
        assert captured["json"]["stream"] is True
    finally:
        await http.aclose()
