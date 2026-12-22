"""EvoSOP-Agent 可观测性模块。

统一封装 ``@observe`` 追踪装饰器，供核心链路（Router / Tools / Assembler /
Generator / CitationGuard）埋点使用：

- **langfuse 模式**：挂载 Langfuse SDK 的 ``@observe``，Trace/Span 上报本地
  Langfuse 服务（由 docker-compose.yml 部署，默认 http://localhost:3000）；
- **jsonl 模式**：无 Langfuse 服务或显式强制时，平滑降级为本地 JSONL Trace
  日志（backend/observability_logs/trace.jsonl），逐行记录
  ``{ts, name, status, duration_ms, attrs}``，保证"无 Docker 也可调测"。

span 属性（v1.1）：节点内调用 ``mark(**attrs)`` 把属性挂到当前（最内层）span——
jsonl 模式写入记录的 ``attrs``，Langfuse 模式写入当前 observation 的 metadata。

模式解析规则（配置项 observability_mode）：

- ``auto``    ：Langfuse 密钥齐备且本地服务 TCP 探测通过 -> langfuse，否则 jsonl；
- ``langfuse``：强制 Langfuse（服务暂不可用时 SDK 在后台重试，不阻塞业务）；
- ``jsonl``   ：强制本地 JSONL 日志。

本模块遵循"可观测性故障永不阻塞业务"原则：任何 Langfuse 初始化/上报异常
均被吞掉并回退为无追踪执行。
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, TypeVar
from urllib.parse import urlparse

from pydantic import BaseModel

from app.core.config import BACKEND_DIR, get_settings

# Langfuse SDK v3；导入失败不影响业务（自动降级 jsonl）
try:  # pragma: no cover
    from langfuse import get_client as _langfuse_get_client
    from langfuse import observe as _langfuse_observe

    _LANGFUSE_SDK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _LANGFUSE_SDK_AVAILABLE = False

settings = get_settings()

JSONL_LOG_DIR = BACKEND_DIR / "observability_logs"
JSONL_LOG_PATH = JSONL_LOG_DIR / "trace.jsonl"

F = TypeVar("F", bound=Callable[..., Any])


# ---------------------------------------------------------------------------
# 模式解析与初始化
# ---------------------------------------------------------------------------


def _probe_langfuse_host(host: str, timeout: float = 2.0) -> bool:
    """对 Langfuse Host 做一次轻量 TCP 连通性探测（auto 模式专用）。"""
    parsed = urlparse(host)
    hostname = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((hostname, port), timeout=timeout):
            return True
    except OSError:
        return False


@lru_cache(maxsize=1)
def resolve_observability_mode() -> str:
    """解析并缓存当前进程生效的可观测模式：langfuse | jsonl。"""
    mode = settings.observability_mode
    keys_ready = bool(settings.langfuse_public_key and settings.langfuse_secret_key)
    if mode == "jsonl" or not (keys_ready and _LANGFUSE_SDK_AVAILABLE):
        return "jsonl"
    if mode == "langfuse":
        return "langfuse"
    # auto：密钥齐备且本地服务可达才走 Langfuse
    return "langfuse" if _probe_langfuse_host(settings.langfuse_host) else "jsonl"


def _ensure_langfuse_env() -> None:
    """Langfuse SDK 从环境变量读取凭据，此处把 .env 配置同步到进程环境。"""
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)


def init_observability() -> str:
    """应用启动时调用：解析模式并预热 Langfuse 客户端（如启用）。

    返回实际生效的模式，便于启动日志打印。
    """
    mode = resolve_observability_mode()
    if mode == "langfuse":
        _ensure_langfuse_env()
        try:  # 可观测性初始化失败不阻塞业务
            _langfuse_get_client()
        except Exception:  # noqa: BLE001
            pass
    return mode


def get_langfuse_client():
    """返回 Langfuse 客户端单例；jsonl 模式下返回 None。"""
    if resolve_observability_mode() != "langfuse":
        return None
    _ensure_langfuse_env()
    try:
        return _langfuse_get_client()
    except Exception:  # noqa: BLE001
        return None


def flush_observability() -> None:
    """刷新未上报的 Trace（脚本/测试结束前调用，确保数据落盘）。"""
    if resolve_observability_mode() == "langfuse":
        client = get_langfuse_client()
        if client is not None:
            try:
                client.flush()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# JSONL 降级实现
# ---------------------------------------------------------------------------


def _append_jsonl_record(record: dict[str, Any]) -> None:
    JSONL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    with JSONL_LOG_PATH.open("a", encoding="utf-8") as f:
        # default=str：属性里混入不可序列化对象时降级为字符串，不让日志写入打断业务
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _jsonl_span(
    name: str, start: float, status: str, error: str | None = None, attrs: dict[str, Any] | None = None
) -> None:
    _append_jsonl_record(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "name": name,
            "status": status,
            "duration_ms": round((time.perf_counter() - start) * 1000, 2),
            "attrs": _jsonable(attrs or {}),
            **({"error": error} if error else {}),
        }
    )


def _build_jsonl_decorator(name: str | None, **_kwargs: Any) -> Callable[[F], F]:
    """本地 JSONL 降级装饰器：同时支持同步与异步函数。"""

    def decorator(func: F) -> F:
        span_name = name or getattr(func, "__qualname__", func.__name__)
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                start = time.perf_counter()
                with _span_scope() as attrs:
                    try:
                        result = await func(*args, **kwargs)
                    except Exception as exc:
                        _jsonl_span(span_name, start, "error", error=repr(exc), attrs=attrs)
                        raise
                    _jsonl_span(span_name, start, "ok", attrs=attrs)
                    return result

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            with _span_scope() as attrs:
                try:
                    result = func(*args, **kwargs)
                except Exception as exc:
                    _jsonl_span(span_name, start, "error", error=repr(exc), attrs=attrs)
                    raise
                _jsonl_span(span_name, start, "ok", attrs=attrs)
                return result

        return sync_wrapper  # type: ignore[return-value]

    return decorator


# ---------------------------------------------------------------------------
# span 属性（v1.1）：mark(**attrs) 挂到当前（最内层）@observe span
# ---------------------------------------------------------------------------

# 每个被 @observe 包装的调用在进入时压入一个属性字典，mark 写栈顶，所以嵌套 span 互不串扰。
# 用 ContextVar 而非模块级栈：并发请求各在自己的 asyncio 任务上下文里，互不可见。
_ACTIVE_SPANS: ContextVar[list[dict[str, Any]]] = ContextVar("evosop_active_spans", default=[])


@contextmanager
def _span_scope() -> Iterator[dict[str, Any]]:
    """进入一个 span 的属性作用域：压入空字典，退出（含异常）时弹出。"""
    holder: dict[str, Any] = {}
    token = _ACTIVE_SPANS.set([*_ACTIVE_SPANS.get(), holder])
    try:
        yield holder
    finally:
        _ACTIVE_SPANS.reset(token)


def _jsonable(value: Any) -> Any:
    """转为可 JSON 序列化的结构（Pydantic 模型走 model_dump，容器递归处理）。"""
    if isinstance(value, BaseModel):
        return _jsonable(value.model_dump())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    return value


def mark(**attrs: Any) -> None:
    """把属性挂到当前（最内层）``@observe`` span。

    - jsonl 模式：随 span 结束写入该条记录的 ``attrs``（同一 span 多次调用合并，后者覆盖同名键）；
    - Langfuse 模式：合并结果写入当前 observation 的 metadata；
    - 不在任何 span 内调用时静默忽略；任何异常都被吞掉（可观测性故障永不阻塞业务）。
    """
    try:
        stack = _ACTIVE_SPANS.get()
        if not stack:
            return
        stack[-1].update(_jsonable(attrs))
        if resolve_observability_mode() == "langfuse":
            client = get_langfuse_client()
            if client is not None:
                client.update_current_span(metadata=dict(stack[-1]))
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# 统一 @observe 入口
# ---------------------------------------------------------------------------


def observe(func_or_name: Callable[..., Any] | str | None = None, **kwargs: Any):
    """统一追踪装饰器：核心链路节点（路由/检索/组装/生成/守卫）均用它埋点。

    支持两种用法：

    - 裸用：``@observe``（函数名作为 Span 名）；
    - 带参：``@observe(name="router")``（显式 Span 名，可透传 Langfuse 参数）。

    Langfuse 模式下透传 Langfuse ``observe`` 的全部参数；jsonl 模式下记录
    ``{ts, name, status, duration_ms, attrs}``（``attrs`` 来自函数体内的 ``mark`` 调用）。
    """
    if callable(func_or_name):  # 裸用 @observe
        return _build_decorator(None, **kwargs)(func_or_name)

    # 带参用法：位置参数仅在未显式传 name= 时作为 Span 名
    if func_or_name is not None:
        if "name" in kwargs:
            raise TypeError("observe() 同时收到位置形式的名称与 name= 关键字参数")
        kwargs["name"] = func_or_name

    def decorator(func: F) -> F:
        span_name = kwargs.pop("name", None)
        return _build_decorator(span_name, **kwargs)(func)

    return decorator


def _build_decorator(name: str | None, **kwargs: Any) -> Callable[[F], F]:
    if resolve_observability_mode() == "langfuse":
        _ensure_langfuse_env()
        return _with_span_scope(_langfuse_observe(name=name, **kwargs))
    return _build_jsonl_decorator(name, **kwargs)


def _with_span_scope(backend: Callable[[F], F]) -> Callable[[F], F]:
    """Langfuse 模式：上报由 SDK 的 observe 负责，这里只补一层属性作用域供 ``mark`` 定位当前 span。

    SDK 的包装器在同一上下文里直接调用函数体，所以 ``mark`` 在函数体内能看到这层作用域，
    ``update_current_span`` 指向的也正是 SDK 刚创建的 observation。
    """

    def decorator(func: F) -> F:
        observed = backend(func)
        if inspect.iscoroutinefunction(func):

            @functools.wraps(observed)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with _span_scope():
                    return await observed(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(observed)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with _span_scope():
                return observed(*args, **kwargs)

        return sync_wrapper  # type: ignore[return-value]

    return decorator
