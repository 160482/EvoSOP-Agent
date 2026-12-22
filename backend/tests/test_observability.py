"""调用一次模拟 LLM 请求，验证 Trace 与 Span 耗时记录完整可见。

双模式自适应断言：
- jsonl 模式  -> 校验本地 backend/observability_logs/trace.jsonl 中
  包含三个 Span（agent_turn / router / llm_completion）且均带正耗时；
- langfuse 模式 -> flush 后通过 Langfuse Public API 轮询查询同名 Trace，
  验证其已成功上报（含完整 Span 树）。

该测试在"无 Docker / 无 Langfuse 服务"的环境下依然可以全部通过（自动走
JSONL 降级分支），保证 CI 与离线环境的可执行性。

v1.1 另覆盖 span 属性：``mark(**attrs)`` 写入 jsonl 记录的 ``attrs``、嵌套与并发
span 互不串扰、Langfuse 模式合并写入当前 span 的 metadata（上报异常不阻塞业务），
以及 Router / 组装 / 生成三个节点 span 的 v1.1 属性。
"""

import asyncio
import json
import time

import httpx
import pytest

from app.agent.graph import EvoSopAgent, build_graph
from app.core import observability
from app.core.config import get_settings
from app.core.llm import LLMUsage
from app.core.observability import (
    JSONL_LOG_PATH,
    flush_observability,
    mark,
    observe,
    resolve_observability_mode,
)
from tests.test_agent_graph import _patch_defaults


@observe(name="mock_agent_turn")
async def mock_agent_turn(question: str) -> str:
    """模拟一次 Agent 推理轮：路由决策 -> 伪 LLM 生成。"""
    route = mock_router(question)
    answer = await mock_llm_completion(prompt=question, route=route)
    return answer


@observe(name="mock_router")
def mock_router(question: str) -> str:
    """模拟 Router 节点（同步路径）。"""
    return "rag" if "报错" in question else "wiki"


@observe(name="mock_llm_completion")
async def mock_llm_completion(prompt: str, route: str) -> str:
    """模拟 LLM 推理（异步路径，注入固定耗时）。"""
    await asyncio.sleep(0.05)
    return f"[{route}] mock answer for: {prompt}"


def _read_jsonl_tail(path, limit: int = 10) -> list[dict]:
    assert path.exists(), f"JSONL Trace 日志不存在: {path}"
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines[-limit:]]


def _find_trace_in_langfuse(name: str, timeout_s: float = 40.0) -> dict:
    """通过 Langfuse Public API 轮询等待指定名称的 Trace 上报完成。"""
    settings = get_settings()
    base = settings.langfuse_host.rstrip("/")
    auth = (settings.langfuse_public_key, settings.langfuse_secret_key)
    deadline = time.monotonic() + timeout_s
    last_status = None
    while time.monotonic() < deadline:
        try:
            # trust_env=False：绕过系统级代理（如 FlClash 写入注册表的 127.0.0.1:7890），
            # 避免本机回环 API 请求被代理转发到远端节点后返回 502。
            resp = httpx.get(
                f"{base}/api/public/traces",
                params={"name": name, "limit": 10},
                auth=auth,
                timeout=10.0,
                trust_env=False,
            )
            last_status = resp.status_code
            if resp.status_code == 200:
                for trace in resp.json().get("data", []):
                    if trace.get("name") == name:
                        return trace
        except httpx.HTTPError:
            pass
        time.sleep(1.5)
    pytest.fail(f"Langfuse 中未找到 trace {name!r}（最后 HTTP 状态: {last_status}）")


class TestMockLlmTrace:
    async def test_mock_llm_call_produces_full_trace(self):
        mode = resolve_observability_mode()
        answer = await mock_agent_turn("系统报错 500 应该如何排查？")
        assert "mock answer" in answer
        flush_observability()

        if mode == "jsonl":
            records = _read_jsonl_tail(JSONL_LOG_PATH, limit=6)
            names = [record["name"] for record in records]
            for expected in ("mock_agent_turn", "mock_router", "mock_llm_completion"):
                assert expected in names, f"JSONL 中缺少 Span: {expected}，实际: {names}"
            recent = records[-3:]
            for record in recent:
                assert record["status"] == "ok"
                assert record["duration_ms"] > 0
        else:
            trace = _find_trace_in_langfuse("mock_agent_turn")
            assert trace["name"] == "mock_agent_turn"
            # 查询 Trace 详情：observations 应包含完整的三级 Span（父 + 路由 + LLM 生成）
            settings = get_settings()
            base = settings.langfuse_host.rstrip("/")
            auth = (settings.langfuse_public_key, settings.langfuse_secret_key)
            detail = httpx.get(
                f"{base}/api/public/traces/{trace['id']}",
                auth=auth,
                timeout=10.0,
                trust_env=False,
            )
            assert detail.status_code == 200, f"Trace 详情查询失败: {detail.status_code}"
            span_names = {
                obs["name"] for obs in detail.json().get("observations", [])
            }
            assert {"mock_router", "mock_llm_completion"} <= span_names, (
                f"Trace Span 不完整，实际: {span_names}"
            )

    async def test_jsonl_mode_records_duration(self):
        """jsonl 模式下额外校验耗时字段数值合理性（LLM 模拟耗时 >= 50ms）。"""
        if resolve_observability_mode() != "jsonl":
            pytest.skip("当前为 langfuse 模式，JSONL 分支不适用")

        await mock_llm_completion(prompt="timing-check", route="wiki")
        records = _read_jsonl_tail(JSONL_LOG_PATH, limit=3)
        llm_records = [r for r in records if r["name"] == "mock_llm_completion"]
        assert llm_records, "未记录到 mock_llm_completion Span"
        assert llm_records[-1]["duration_ms"] >= 50.0


def test_mode_resolution_is_valid():
    assert resolve_observability_mode() in {"langfuse", "jsonl"}


def test_observability_init_returns_mode():
    mode = observability.init_observability()
    assert mode in {"langfuse", "jsonl"}


# ---------------------------------------------------------------------------
# v1.1：span 属性 mark(**attrs)
# ---------------------------------------------------------------------------


def _records_since(path, offset: int) -> list[dict]:
    """读取 ``offset`` 字节之后新追加的 JSONL 记录（只看本次调用写入的，不受历史记录干扰）。"""
    with path.open("rb") as f:
        f.seek(offset)
        return [json.loads(line) for line in f.read().decode("utf-8").splitlines() if line.strip()]


def _log_offset() -> int:
    return JSONL_LOG_PATH.stat().st_size if JSONL_LOG_PATH.exists() else 0


async def _inner_async() -> None:
    await asyncio.sleep(0)
    mark(inner_b=2)
    await asyncio.sleep(0)
    mark(inner_d=4)


async def _outer_async(inner) -> str:
    mark(outer_a=1)
    await inner()
    await asyncio.sleep(0)
    mark(outer_c=3)  # 内层 span 已结束：必须落回外层
    return "done"


async def _plain_async() -> None:
    return None


async def _failing_async() -> None:
    mark(stage="before-boom")
    raise RuntimeError("boom")


async def _tagged_async(tag: str, first_sleep: float, second_sleep: float) -> None:
    mark(tag=tag, step=1)
    await asyncio.sleep(first_sleep)
    mark(step=2)
    await asyncio.sleep(second_sleep)


class _FakeLangfuse:
    """记录 update_current_span 调用的假 Langfuse 客户端（离线）。"""

    def __init__(self, fail: bool = False):
        self.metadata_calls: list[dict] = []
        self.fail = fail

    def update_current_span(self, *, metadata=None, **_kw):
        if self.fail:
            raise RuntimeError("langfuse down")
        self.metadata_calls.append(metadata)


class TestSpanAttrs:
    """DoD：jsonl 记录带 attrs；嵌套 span 属性不串扰。"""

    def _jsonl(self, name: str):
        # 直接用 jsonl 装饰器，断言不依赖进程当前的可观测模式
        return observability._build_jsonl_decorator(name)

    async def test_mark_written_to_attrs_and_nested_spans_isolated(self):
        offset = _log_offset()
        inner = self._jsonl("attrs_inner")(_inner_async)
        outer = self._jsonl("attrs_outer")(_outer_async)
        plain = self._jsonl("attrs_plain")(_plain_async)

        assert await outer(inner) == "done"
        await plain()

        by_name = {r["name"]: r for r in _records_since(JSONL_LOG_PATH, offset)}
        assert by_name["attrs_inner"]["attrs"] == {"inner_b": 2, "inner_d": 4}
        assert by_name["attrs_outer"]["attrs"] == {"outer_a": 1, "outer_c": 3}
        assert by_name["attrs_plain"]["attrs"] == {}  # 未调用 mark 的 span 仍带空 attrs，字段形状稳定
        assert all(r["status"] == "ok" for r in by_name.values())

    async def test_sync_nested_span_also_isolated(self):
        offset = _log_offset()

        def inner_sync() -> None:
            mark(inner_only=True)

        async def outer_sync_nested() -> None:
            mark(before=True)
            self._jsonl("attrs_sync_inner")(inner_sync)()
            mark(after=True)

        await self._jsonl("attrs_sync_outer")(outer_sync_nested)()

        by_name = {r["name"]: r for r in _records_since(JSONL_LOG_PATH, offset)}
        assert by_name["attrs_sync_inner"]["attrs"] == {"inner_only": True}
        assert by_name["attrs_sync_outer"]["attrs"] == {"before": True, "after": True}

    async def test_error_span_keeps_attrs_and_reraises(self):
        offset = _log_offset()
        with pytest.raises(RuntimeError, match="boom"):
            await self._jsonl("attrs_failing")(_failing_async)()

        (record,) = [r for r in _records_since(JSONL_LOG_PATH, offset) if r["name"] == "attrs_failing"]
        assert record["status"] == "error" and "boom" in record["error"]
        assert record["attrs"] == {"stage": "before-boom"}

    async def test_concurrent_spans_do_not_share_attrs(self):
        offset = _log_offset()
        run = self._jsonl("attrs_concurrent")(_tagged_async)
        await asyncio.gather(run("A", 0.02, 0.0), run("B", 0.0, 0.02), run("C", 0.01, 0.01))

        attrs = sorted(r["attrs"]["tag"] for r in _records_since(JSONL_LOG_PATH, offset) if r["name"] == "attrs_concurrent")
        assert attrs == ["A", "B", "C"]  # 每条记录只含自己那次的属性
        for r in _records_since(JSONL_LOG_PATH, offset):
            if r["name"] == "attrs_concurrent":
                assert r["attrs"] == {"tag": r["attrs"]["tag"], "step": 2}

    async def test_attrs_are_json_safe(self):
        offset = _log_offset()

        async def with_models() -> None:
            mark(usage=LLMUsage(prompt_tokens=7, completion_tokens=3, total_tokens=10), tags={"b", "a"})

        await self._jsonl("attrs_models")(with_models)()

        (record,) = [r for r in _records_since(JSONL_LOG_PATH, offset) if r["name"] == "attrs_models"]
        assert record["attrs"]["usage"] == {
            "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10, "cached_tokens": None, "reasoning_tokens": None,
        }
        assert sorted(record["attrs"]["tags"]) == ["a", "b"]

    def test_mark_outside_any_span_is_noop(self):
        assert observability._ACTIVE_SPANS.get() == []
        mark(orphan=1)  # 不在任何 span 内：静默忽略，不抛异常
        assert observability._ACTIVE_SPANS.get() == []

    async def test_langfuse_mode_mark_merges_into_current_span_metadata(self, monkeypatch):
        """Langfuse 分支：mark -> update_current_span(metadata=合并结果)；嵌套 span 各写各的。"""
        fake = _FakeLangfuse()
        monkeypatch.setattr(observability, "resolve_observability_mode", lambda: "langfuse")
        monkeypatch.setattr(observability, "_ensure_langfuse_env", lambda: None)
        monkeypatch.setattr(observability, "get_langfuse_client", lambda: fake)
        monkeypatch.setattr(observability, "_langfuse_observe", lambda name=None, **kw: (lambda f: f))

        def inner_sync() -> None:
            mark(inner_only=True)

        @observability.observe(name="lf_outer")
        async def outer() -> str:
            mark(a=1)
            observability.observe(name="lf_inner")(inner_sync)()
            mark(b=3)
            return "ok"

        assert await outer() == "ok"
        assert fake.metadata_calls == [{"a": 1}, {"inner_only": True}, {"a": 1, "b": 3}]

    async def test_langfuse_metadata_failure_never_breaks_business(self, monkeypatch):
        fake = _FakeLangfuse(fail=True)
        monkeypatch.setattr(observability, "resolve_observability_mode", lambda: "langfuse")
        monkeypatch.setattr(observability, "_ensure_langfuse_env", lambda: None)
        monkeypatch.setattr(observability, "get_langfuse_client", lambda: fake)
        monkeypatch.setattr(observability, "_langfuse_observe", lambda name=None, **kw: (lambda f: f))

        @observability.observe(name="lf_degraded")
        async def business() -> str:
            mark(a=1)
            return "result"

        assert await business() == "result"  # 上报异常被吞掉，返回值不受影响

    async def test_node_spans_carry_v11_attrs(self, monkeypatch):
        """DoD：jsonl 模式下 agent.router 含 domains，agent.assemble 含 profile 与 session_prefix_ratio。"""
        if resolve_observability_mode() != "jsonl":
            pytest.skip("当前为 langfuse 模式，JSONL 断言不适用")
        _patch_defaults(monkeypatch, plan={
            "route": "wiki", "wiki_topics": ["sop_logistics_delay"], "rag_query": "", "reason": "宏观规则",
        })
        offset = _log_offset()

        result = await EvoSopAgent(graph=build_graph()).run("延迟发货赔付比例是多少？")

        assert result.answer.startswith("结论：")
        by_name = {r["name"]: r for r in _records_since(JSONL_LOG_PATH, offset)}
        router = by_name["agent.router"]["attrs"]
        assert isinstance(router["domains"], list) and router["route"] == "wiki"
        assert router["domain_source"] in ("question", "history") and router["fallback"] in ("", "no_domain")
        audit = result.context_audit
        assemble = by_name["agent.assemble"]["attrs"]
        assert assemble["profile"] == audit.profile == "16k"
        assert 0.0 <= assemble["session_prefix_ratio"] <= 1.0
        assert assemble["total_tokens"] == audit.total_tokens and assemble["effective_budget"] == audit.effective_budget
        generate = by_name["agent.generate"]["attrs"]
        assert generate["attempt"] == 1 and generate["ttft_ms"] >= 0
        assert generate["output_tokens"] == result.metrics.output_tokens and generate["cached_tokens"] is None
