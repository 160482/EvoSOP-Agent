"""评测样本运行器（/5.2 共用）。

- ``build_history(case)``  ：组装对话记忆层素材。噪音维度（回放工单对话）额外执行
  **真实检索工具**为前 3 个业务追问沉淀 search_rag 观测（不调 LLM 生成），模拟
  真实多轮会话中累积的工具轨迹——这是观测掩码/预算治理发挥作用的前提，
  否则单轮评测里掩码永远触发不了，长对话 Token 节省指标无从谈起；
- ``run_sample(case)``     ：完整版 EvoSOP 状态机实跑（Router → Tools → Assemble →
  Generate → Guard），收集评估所需素材（SampleRun，含温/冷层加载与热层索引）；
- ``run_sample_nocomp(case)``：无压缩对照组——同一状态机，但通过环境变量覆写关闭
  观测掩码（阈值放大到永不触发）并放大预算到不裁剪（总预算 100k）。复用
  get_settings 单例，臂级切换时缓存清除后自动生效；
- ``arm_settings(env)``（v1.1）：``no_compression_settings`` 的泛化——任意臂级
  环境覆写（如 ``full@32k`` 臂的 ``CONTEXT_PROFILE=32k``）的进出，附带 get_settings
  与检索器缓存清理（档位变化时 RAG Top-K 随之变化，检索器必须按臂重建）。
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from evals.golden_schema import GoldenCase

NO_COMP_ENV: dict[str, str] = {
    # 关闭观测掩码：轮距阈值放大 -> distance >= 永假；Token 阈值放大 -> 长度条件永假
    "MASK_TURN_DISTANCE": "1000",
    "MASK_TOKEN_THRESHOLD": "1000000",
    # 不裁剪预算：总预算放大到远超任何真实输入（显式预算键 -> custom 档，各层按 v1.0 比例同步放大）
    "CONTEXT_TOTAL_BUDGET": "100000",
    # v1.1 启动校验要求"预算 <= 模型窗口余量"：对照组的虚拟大预算需要同样虚拟的大窗口
    "LLM_CONTEXT_WINDOW": "200000",
}


def _clear_process_caches() -> None:
    """臂级切换的进程缓存清理：get_settings 单例与检索器（按臂重建）。

    检索器缓存清空**之前**必须显式 ``close()`` 旧实例：``atexit`` 的关闭注册持有强引用，
    仅靠 ``lru_cache.cache_clear()`` 不会触发回收，Qdrant 本地模式的路径锁就会一直被
    旧实例占着，下一个臂重建检索器时全部 ``search_rag`` 报"already accessed by another
    instance"（首跑翻车的根因）。
    """
    from app.core.config import get_settings

    get_settings.cache_clear()
    from app.retrieval import hybrid as hybrid_mod

    if hybrid_mod._build_and_load.cache_info().currsize:
        retriever = hybrid_mod._build_and_load()
        hybrid_mod._build_and_load.cache_clear()
        retriever.close()  # 释放 Qdrant 路径锁；新档位下按需重建
        return
    hybrid_mod._build_and_load.cache_clear()


@contextmanager
def arm_settings(env: dict[str, str]):
    """臂级配置切换：设置环境覆写 + 清配置/检索器缓存，进出时恢复（v1.1）。

    二维消融的臂名形如 ``full@32k``：档位键 ``CONTEXT_PROFILE`` 由臂名解析后同样经
    本上下文管理器进出。
    """
    saved: dict[str, str | None] = {}
    for key, value in env.items():
        saved[key] = os.environ.get(key)
        os.environ[key] = value
    _clear_process_caches()
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        _clear_process_caches()


def no_compression_settings():
    """无压缩对照组的臂级配置切换（``arm_settings(NO_COMP_ENV)`` 的具名别名）。"""
    return arm_settings(NO_COMP_ENV)


# ---------------------------------------------------------------------------
# 对话记忆层素材组装（含噪音维度多轮工具轨迹重建）
# ---------------------------------------------------------------------------

_WARMUP_CACHE: dict[str, list[BaseMessage]] = {}  # qid -> 重建好的历史（跨臂共享，保证公平）

# v1.1：噪音维度重建历史的落盘目录（run_ablation 开头设置；None = 不落盘）。
# 前缀稳定率评测（evals/prefix_stability.py）离线加载检查点回放，不额外产生 LLM 调用。
_HISTORY_CHECKPOINT_DIR: Path | None = None


def set_history_checkpoint_dir(path: Path | None) -> None:
    """设置噪音维度重建历史的落盘目录（``run_ablation`` 开头调用；None = 不落盘）。"""
    global _HISTORY_CHECKPOINT_DIR
    _HISTORY_CHECKPOINT_DIR = path


def _message_to_record(m: BaseMessage) -> dict:
    """一条消息 -> 可回放的 JSON 记录（含工具观测的来源与调用 id；角色用 API 命名）。"""
    role = {"human": "user", "ai": "assistant", "tool": "tool"}.get(m.type, m.type)
    record: dict = {"role": role, "content": str(m.content)}
    name = getattr(m, "name", "")
    if name:
        record["name"] = name
    call_id = getattr(m, "tool_call_id", "")
    if call_id:
        record["tool_call_id"] = call_id
    source_ids = (m.additional_kwargs or {}).get("source_ids") or []
    if source_ids:
        record["source_ids"] = list(source_ids)
    return record


def _record_to_message(record: dict) -> BaseMessage:
    """JSON 记录 -> 消息（回放：类型、内容、来源与调用 id 与落盘前等价）。"""
    role = record.get("role", "user")
    if role == "tool":
        return ToolMessage(
            content=record.get("content", ""),
            tool_call_id=record.get("tool_call_id", ""),
            name=record.get("name") or "unknown_tool",
            additional_kwargs={"source_ids": list(record.get("source_ids") or [])},
        )
    if role == "assistant":
        return AIMessage(content=record.get("content", ""))
    return HumanMessage(content=record.get("content", ""))


def _checkpoint_path(qid: str) -> Path:
    assert _HISTORY_CHECKPOINT_DIR is not None
    return _HISTORY_CHECKPOINT_DIR / f"{qid}.json"


def _load_history_checkpoint(qid: str) -> list[BaseMessage] | None:
    """读取某 qid 的重建历史检查点；目录未设置或文件缺失返回 None。"""
    if _HISTORY_CHECKPOINT_DIR is None:
        return None
    path = _checkpoint_path(qid)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return [_record_to_message(r) for r in data.get("messages", [])]


def _dump_history_checkpoint(qid: str, history: list[BaseMessage], question: str = "") -> None:
    """把重建后的历史落盘为检查点（含最终追问，供前缀稳定率评测离线回放）。"""
    if _HISTORY_CHECKPOINT_DIR is None:
        return
    _HISTORY_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    _checkpoint_path(qid).write_text(
        json.dumps({"qid": qid, "question": question,
                    "messages": [_message_to_record(m) for m in history]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


async def _enrich_dialog_with_tools(history: list[BaseMessage]) -> None:
    """在回放对话的每个商家提问轮后插入真实工具观测（模拟真实会话轨迹）。

    与真实多轮会话一致：商家每提一轮，坐席侧都会触发 Router 决策的工具调用
    （read_wiki / search_rag），观测原文沉淀进对话记忆层。仅在构建历史时执行
    （跨臂缓存），LLM 调用只有路由（快模型），不产生生成成本。工具观测插入在
    该轮提问与坐席答复之间，轮次归属与掩码轮距计算均与真实轨迹同构。
    """
    from app.agent.nodes import router_node, tools_node

    enriched: list[BaseMessage] = []
    for seq, msg in enumerate(history, start=1):
        enriched.append(msg)
        if not isinstance(msg, HumanMessage):
            continue
        state = {"question": msg.content, "chat_history": []}
        router_out = await router_node(state)
        tools_out = await tools_node({
            "plan": router_out["plan"], "question": msg.content, "chat_history": [],
        })
        tool_msgs = list(tools_out.get("chat_history", []))
        for j, tm in enumerate(tool_msgs, start=1):
            tm.tool_call_id = f"replay_turn_{seq}_{j}"
            enriched.append(tm)
    history[:] = enriched


async def build_history(
    case: GoldenCase, *, cache: dict[str, list[BaseMessage]] | None = None
) -> list[BaseMessage]:
    """对话记忆层素材：工单对话回放 + 噪音维度的真实历史工具轨迹重建。

    ``cache`` 传入时（消融流程）按 qid 复用：三臂必须共享同一份重建历史，
    保证 Token 对比的公平性（重建含路由 LLM 调用，逐臂重跑会有随机漂移）。

    v1.1：噪音维度的重建结果经 ``set_history_checkpoint_dir`` 设置的目录落盘
    （检查点）；已有检查点时直接回放，不再触发路由 LLM 调用。
    """
    if case.dimension.value != "noise_robustness":
        return [
            HumanMessage(content=t.content) if t.role == "user" else AIMessage(content=t.content)
            for t in case.chat_history
        ]

    if cache is not None and case.qid in cache:
        return list(cache[case.qid])

    replayed = _load_history_checkpoint(case.qid)
    if replayed is not None:
        if cache is not None:
            cache[case.qid] = list(replayed)
        return replayed

    history: list[BaseMessage] = [
        HumanMessage(content=t.content) if t.role == "user" else AIMessage(content=t.content)
        for t in case.chat_history
    ]
    await _enrich_dialog_with_tools(history)
    _dump_history_checkpoint(case.qid, history, question=case.question)
    if cache is not None:
        cache[case.qid] = list(history)
    return history


# ---------------------------------------------------------------------------
# EvoSOP 状态机实跑（完整版 / 无压缩对照组共用）
# ---------------------------------------------------------------------------


def _history_material(history: list[BaseMessage], *, limit_chars: int = 6000) -> str:
    """对话记忆层摘要（裁判上下文）：对话轮全量 + 历史工具观测来源与开头摘录。"""
    lines: list[str] = []
    for m in history:
        if isinstance(m, HumanMessage):
            lines.append(f"商家：{m.content}")
        elif m.type == "tool":
            sources = (m.additional_kwargs or {}).get("source_ids") or []
            joined = ",".join(str(s) for s in sources)[:80]
            lines.append(f"[历史工具观测 | 来源: {joined}] {str(m.content)[:200]}")
        else:
            lines.append(f"坐席：{m.content}")
    return "\n".join(lines)[:limit_chars]


async def _run_graph(case: GoldenCase, history: list[BaseMessage], *, show_stream: bool):
    """跑一次 EvoSOP 状态机，收集 SampleRun（镜像 graph.astream_events 事件流）。"""
    from app.agent.graph import get_graph
    from app.core.tokens import count_tokens
    from evals.evaluator import SampleRun

    run = SampleRun(
        question=case.question,
        history_input_tokens=count_tokens("\n".join(str(m.content) for m in history)),
        history_material=_history_material(history),
    )
    graph = get_graph()
    start = time.perf_counter()
    try:
        async for mode, payload in graph.astream(
            {"question": case.question, "chat_history": history},
            stream_mode=["updates", "custom"],
        ):
            if mode == "custom":
                if show_stream and isinstance(payload, dict) and payload.get("type") == "token":
                    print(payload.get("content", ""), end="", flush=True)
                continue
            for node, delta in payload.items():
                if node == "router" and delta.get("plan") is not None:
                    run.plan = delta["plan"]
                    run.wiki_index = str(delta.get("wiki_index", ""))
                    print(f"\n[routing] {run.plan.route}｜topics={run.plan.wiki_topics}｜"
                          f"rag={run.plan.rag_query!r}", flush=True)
                elif node == "tools":
                    run.tool_events = list(delta.get("tool_events", []))
                    run.loaded_wikis = list(delta.get("loaded_wikis", []))
                    run.rag_chunks = list(delta.get("rag_chunks", []))
                    for ev in run.tool_events:
                        status = "ok" if ev.ok else f"失败：{ev.error}"
                        print(f"[tool] {ev.tool}({ev.args}) {ev.duration_ms}ms {status}", flush=True)
                    print(f"[tools] 温层 {len(run.loaded_wikis)} 词条｜冷层 {len(run.rag_chunks)} 切片", flush=True)
                elif node == "assemble" and delta.get("context_audit") is not None:
                    run.context_audit = delta["context_audit"]
                    audit = run.context_audit
                    b = audit.layer_breakdown
                    print(f"[audit] total={audit.total_tokens}/{audit.budget} "
                          f"(hot={b.hot} warm={b.warm} cold={b.cold} history={b.history})｜"
                          f"掩码节省={audit.saved_by_masking}", flush=True)
                elif node == "generate" and delta.get("answer") is not None:
                    run.answer = delta["answer"]
                if node == "generate" and delta.get("generation_metrics") is not None:
                    run.metrics = delta["generation_metrics"]  # v1.1：末次生成的指标
                elif node == "guard" and delta.get("guard_report") is not None:
                    report = delta["guard_report"]
                    run.guard_report = report.model_dump()
                    print(f"[guard] verdict={report.verdict}｜{report.reason}", flush=True)
                    if delta.get("answer") is not None:  # 守卫安全拒答直接产出
                        run.answer = delta["answer"]
    except Exception as exc:  # noqa: BLE001 —— 运行异常不阻断评估，降级记录
        run.run_error = f"{type(exc).__name__}: {exc}"

    if show_stream and run.answer:
        print(flush=True)
    run.duration_ms = round((time.perf_counter() - start) * 1000, 1)
    return run


async def run_sample(
    case: GoldenCase, *, show_stream: bool = False,
    cache: dict[str, list[BaseMessage]] | None = None,
):
    """完整版 EvoSOP：单条样本实跑（--sample 与 full 臂共用）。"""
    history = await build_history(case, cache=cache)
    return await _run_graph(case, history, show_stream=show_stream)


async def run_sample_nocomp(
    case: GoldenCase, *, show_stream: bool = False,
    cache: dict[str, list[BaseMessage]] | None = None,
):
    """无压缩对照组：同一状态机，掩码与预算治理被配置关闭。

    环境覆写由调用方以臂级作用域管理（见 ablation.run_arm 中的
    ``arm_settings``；无压缩臂为 ``no_compression_settings()``）——进程级 env +
    get_settings 缓存不能按
    样本进出切换，并发样本会互相覆盖。
    """
    history = await build_history(case, cache=cache)
    return await _run_graph(case, history, show_stream=show_stream)
