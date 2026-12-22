"""端到端 CLI：三类问题跑通排障推理状态机 + 每跳 Span 校验。

用法（在 backend/ 目录下）：

    python -m app.agent.cli                # 依次运行内置三类问题（宏观/报错/多跳）
    python -m app.agent.cli "自定义问题"     # 运行单个自定义问题（不校验工具路径）
    python -m app.agent.cli --no-stream    # 关闭逐 token 打印

验证内容：

1. 三类问题（宏观规则 / 具体报错 / 多跳推理）各自跑通
   Router -> Tools -> Assemble -> Generator 全链路；
2. 路由分支正确：宏观问题命中 read_wiki、报错问题命中 search_rag、
   多跳问题双引擎协同（以实际执行的工具路径为硬断言；路由标签作参考展示）；
3. 每一跳均上报可观测 Span：langfuse 模式上报 Langfuse 服务，jsonl 降级模式下
   从 backend/observability_logs/trace.jsonl 校验四个节点 Span 是否落盘。

退出码：全部通过 0；任一断言失败 1。
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone

from app.agent.graph import EvoSopAgent
from app.agent.state import RouterPlan, ToolEvent
from app.context_engine.assembler import ContextAuditReport
from app.core.observability import (
    JSONL_LOG_PATH,
    flush_observability,
    resolve_observability_mode,
)

SPAN_NAMES = ("agent.router", "agent.tools", "agent.assemble", "agent.generate")

# (场景名, 问题, 必须实际执行的工具集合) —— 路由分支正确性的硬断言口径
CASES: list[tuple[str, str, set[str]]] = [
    (
        "宏观规则",
        "平台对延迟发货的商家有什么处罚和赔付要求？",
        {"read_wiki"},
    ),
    (
        "具体报错",
        "商家在后台申诉延迟发货赔付时，系统提示「申诉单不存在」报错，该怎么处理？",
        {"search_rag"},
    ),
    (
        "多跳推理",
        "买家订单超时72小时未发货，但买家填错了收货地址导致包裹无法揽收，"
        "这种情况商家要按什么比例赔付？申诉该走什么流程？",
        {"read_wiki", "search_rag"},
    ),
]

# 路由标签参考预期（LLM 决策，仅展示对比；硬断言以实际执行的工具路径为准）
ROUTE_HINTS = {"宏观规则": "wiki", "具体报错": "rag", "多跳推理": "both"}


def _load_recent_spans(minutes: float = 10.0) -> set[str]:
    """读取 jsonl 降级日志中最近几分钟出现过的节点 Span 名。"""
    if not JSONL_LOG_PATH.exists():
        return set()
    names: set[str] = set()
    with JSONL_LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                stamp = datetime.fromisoformat(rec["ts"]).timestamp()
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
            if datetime.now(timezone.utc).timestamp() - stamp > minutes * 60:
                continue
            if rec.get("name") in SPAN_NAMES:
                names.add(rec["name"])
    return names


def _p(prefix: str, text: str) -> None:
    print(f"{prefix} {text}", flush=True)


def _check_case(
    name: str,
    plan: RouterPlan | None,
    tool_events: list[ToolEvent],
    audit: ContextAuditReport | None,
    answer: str,
    required_tools: set[str],
    domain_scores: list[dict] | None = None,
    domain_source: str = "question",
) -> bool:
    """DoD 断言：路由产物齐备、工具路径正确、预算不超、回复非空。返回是否通过。"""
    ok = True

    if plan is None:
        print("  ✗ 未收到 routing 事件")
        ok = False
    else:
        hint = ROUTE_HINTS.get(name, "-")
        match = "✓" if plan.route == hint else f"（参考预期 {hint}）"
        # v1.1：预选域与得分（确定性预选，<= 2 个；无域过阈值时为空）
        preselected = ", ".join(f"{d['domain_id']}({d['score']:.2f})" for d in domain_scores or []) or "（无）"
        _p("[routing]", (
            f"route={plan.route} {match}｜topics={plan.wiki_topics}｜"
            f"rag_query={plan.rag_query!r}｜adjusted={plan.adjusted}\n"
            f"          预选域：{preselected}｜来源：{domain_source}｜"
            f"fallback={plan.fallback or '-'}\n"
            f"          理由：{plan.reason}"
        ))

    for ev in tool_events:
        status = "✓" if ev.ok else f"✗ {ev.error}"
        _p("[tool]", f"{ev.tool}({ev.args}) {ev.duration_ms}ms {status}")
        if not ev.ok:
            ok = False

    executed = {ev.tool for ev in tool_events if ev.ok}
    if required_tools and not required_tools.issubset(executed):
        print(f"  ✗ 路由分支不完整：预期执行 {sorted(required_tools)}，"
              f"实际执行 {sorted(executed)}（缺失 {sorted(required_tools - executed)}）")
        ok = False
    elif required_tools:
        print(f"  ✓ 路由分支校验通过：实际执行 {sorted(executed)}")

    if audit is None:
        print("  ✗ 未收到 context_audit 事件")
        ok = False
    else:
        b = audit.layer_breakdown
        # v1.1：档位、有效预算与会话前缀占比（L0 + L1 占本轮提示的比例，前缀锁定效果的直观口径）
        ratio = audit.session_prefix_ratio if audit.total_tokens else 0.0
        _p("[audit]", (
            f"total={audit.total_tokens}/{audit.budget} tokens "
            f"(hot={b.hot}, warm={b.warm}, cold={b.cold}, history={b.history})｜"
            f"截断 {len(audit.truncated_items)} 项｜掩码节省 {audit.saved_by_masking} tokens\n"
            f"          档位 {audit.profile}｜有效预算 {audit.effective_budget}｜"
            f"会话前缀 {audit.session_prefix_tokens} tokens（{ratio:.1%}，其中 L0 {audit.static_prefix_tokens}）｜"
            f"待掩码 {audit.mask_pending_tokens} tokens"
        ))
        if audit.total_tokens > audit.budget:
            print(f"  ✗ 总 Token 超预算：{audit.total_tokens} > {audit.budget}")
            ok = False

    if not answer.strip():
        print("  ✗ 最终回复为空（未收到 token 流）")
        ok = False
    return ok


async def run_case(
    name: str, question: str, required_tools: set[str], *, show_stream: bool = True
) -> bool:
    """完整运行一个场景：实时打印事件流，结束后执行 DoD 断言。"""
    print(f"\n{'=' * 72}\n[场景 {name}] {question}\n{'=' * 72}")
    agent = EvoSopAgent()
    plan: RouterPlan | None = None
    tool_events: list[ToolEvent] = []
    audit: ContextAuditReport | None = None
    final_answer: str | None = None  # 以 answer 事件（最后一次生成/拒答模板）为准
    answer_parts: list[str] = []  # 仅用于流式展示
    metrics: dict | None = None  # v1.1：done 事件附带的末次生成指标
    domain_scores: list[dict] = []  # v1.1：确定性域预选得分
    domain_source = "question"

    async for event in agent.astream_events(question):
        etype = event["type"]
        if etype == "routing":
            plan = RouterPlan.model_validate(event["plan"])
            domain_scores = list(event.get("domains", []))
            domain_source = event.get("domain_source", "question")
        elif etype == "tool_call":
            tool_events.append(ToolEvent.model_validate(event["event"]))
        elif etype == "context_audit":
            audit = ContextAuditReport.model_validate(event["audit"])
        elif etype == "guard":
            report = event["report"]
            _p("[guard]", (
                f"verdict={report['verdict']}｜attempt={report['attempt']}｜"
                f"invalid={report['invalid_citations']}｜"
                f"max_rerank={report['max_rerank_score']}\n"
                f"          理由：{report['reason']}"
            ))
            if report["verdict"] == "retry" and show_stream:
                print("\n[守卫] 触发修正重试，重新生成：", flush=True)
        elif etype == "token":
            answer_parts.append(event["content"])
            if show_stream:
                print(event["content"], end="", flush=True)
        elif etype == "answer":
            final_answer = event["answer"]  # retry 场景以最后一次为准
        elif etype == "done":
            metrics = event.get("metrics")
            print()

    answer = final_answer if final_answer is not None else "".join(answer_parts)
    ok = _check_case(
        name, plan, tool_events, audit, answer, required_tools,
        domain_scores=domain_scores, domain_source=domain_source,
    )
    if answer.strip():
        print(f"\n--- 回复（{len(answer)} 字符）---\n{answer}")
    if metrics is not None:
        usage = metrics.get("usage") or {}
        cached = usage.get("cached_tokens")
        reasoning = usage.get("reasoning_tokens")
        print(
            f"--- 指标 --- 首 token {metrics.get('first_token_ms')} ms｜"
            f"首正文 token {metrics.get('ttft_ms')} ms｜生成尝试 {metrics.get('attempts')} 次\n"
            f"            输出 {metrics.get('output_tokens')} tokens"
            f"（其中推理 {reasoning if reasoning is not None else '未报告'}，累计 {metrics.get('output_tokens_total')}）｜"
            f"usage: prompt={usage.get('prompt_tokens', '-')} completion={usage.get('completion_tokens', '-')} "
            f"cached={'未报告' if cached is None else cached}"
        )
    print(f"--- [场景 {name}] {'通过 ✓' if ok else '失败 ✗'} ---")
    return ok


def main() -> int:
    show_stream = "--no-stream" not in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    mode = resolve_observability_mode()
    _p("[observability]", f"mode={mode}" + (
        f"（Langfuse {__import__('app.core.config', fromlist=['get_settings']).get_settings().langfuse_host}）"
        if mode == "langfuse" else f"（降级日志 {JSONL_LOG_PATH}）"
    ))

    cases = CASES if not args else [("自定义", " ".join(args), set())]
    results = {
        name: asyncio.run(run_case(name, question, required, show_stream=show_stream))
        for name, question, required in cases
    }

    flush_observability()

    # ---- Span 覆盖校验（每一跳均上报）----
    if mode == "jsonl":
        seen = _load_recent_spans()
        for span in SPAN_NAMES:
            _p("[span]", f"{span} {'✓ 已上报' if span in seen else '✗ 未发现'}")
        missing = [s for s in SPAN_NAMES if s not in seen]
        if missing:
            _p("[span]", f"缺失 Span：{missing}")
            return 1
    else:
        _p("[span]", "langfuse 模式：四跳 Span 经 @observe 上报 Langfuse（Trace 可于控制台查看）")

    passed = all(results.values())
    print(f"\n{'=' * 72}\n验证结果：{'全部通过 ✓' if passed else '存在失败 ✗'}"
          f"（{sum(results.values())}/{len(results)} 场景）\n{'=' * 72}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 控制台安全输出
    raise SystemExit(main())
