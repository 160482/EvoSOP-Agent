"""端到端 CLI：排障闭环反哺（Self-Evolving Loop）全流程验证。

用法（在 backend/ 目录下）：

    python -m app.feedback.cli            # 完整闭环演示（真实 LLM）
    python -m app.feedback.cli --dry-qa   # 只复问已沉淀判例（不重复提交）

流程（工单闭环验证）：

1. 提交一次新排障闭环（会话轨迹 + 补充备注，含唯一工单号标记）；
2. 验证对应 Wiki 词条 ## 实战判例 新增该判例（.history 备份、索引刷新）；
3. 再次询问相同场景问题 -> Agent 命中判例作答：
   硬断言 = read_wiki 路径执行 + 回复带 [Wiki:topic_id] 角标 + 守卫放行；
   软校验 = 回复复述判例关键内容（工单标记出现与否仅展示）。

可重复执行：重复提交由判例去重吸收（duplicate），不会刷屏写坏词条。

退出码：全部通过 0；任一断言失败 1。
"""

from __future__ import annotations

import asyncio
import sys

from app.agent.graph import EvoSopAgent
from app.agent.state import ToolEvent
from app.core.config import get_settings
from app.core.observability import flush_observability, resolve_observability_mode
from app.feedback.worker import FeedbackSubmission, FeedbackWorker
from app.ingestion.wiki_store import WikiStore

TOPIC_ID = "sop_logistics_delay"
TICKET_MARKER = "TK-20261217-777"  # 唯一标记：用于观察判例沉淀与召回链路

SUBMISSION = FeedbackSubmission(
    question="延迟发货申诉被平台驳回了，其实那几天是台风红色预警，商家该怎么拿回赔付？",
    answer=(
        "结论：该情形属不可抗力延迟，商家应在事件发生后 24 小时内在商家后台完成报备；"
        "未报备导致申诉被驳回的，可补报不可抗力并上传红色预警凭证，审核通过后赔付申诉原路退回"
        " [Wiki:sop_logistics_delay][Doc:TK-20261102-101#summary]。"
    ),
    messages=[
        {"role": "user", "content": "延迟发货申诉被驳回怎么办？说台风红色预警那几天。"},
        {"role": "assistant", "content": "先确认是否完成不可抗力报备，未报备会被驳回。"},
        {"role": "tool", "content": "[search_rag] 命中《不可抗力报备与免责规则》与台风预警赔付争议工单。"},
        {"role": "assistant", "content": "补报不可抗力并上传红色预警凭证后原路退回。"},
    ],
    note=f"工单 {TICKET_MARKER} 确认解决：商家补报不可抗力并上传红色预警截图，赔付申诉原路退回到账。",
    topic_id=TOPIC_ID,
)

FOLLOW_UP_QUESTION = "台风红色预警导致的延迟发货申诉被驳回了，现在还能怎么拿回赔付？"


def _p(prefix: str, text: str) -> None:
    print(f"{prefix} {text}", flush=True)


async def submit_closure(worker: FeedbackWorker) -> bool:
    """第一步：提交闭环并验证判例写入词条。"""
    settings = get_settings()
    store = worker.store
    before = len(store.read(TOPIC_ID).cases)
    _p("[before]", f"词条 {TOPIC_ID} 既有判例 {before} 条")

    report = await worker.process(SUBMISSION)
    _p("[report]", (
        f"ok={report.ok}｜action={report.action}｜topic={report.topic_id}\n"
        f"          判例：{report.case_text or '（无）'}\n"
        f"          说明：{report.reason}"
    ))
    if not report.ok:
        print(f"  ✗ 闭环处理失败：{report.reason}")
        return False

    entry = store.read(TOPIC_ID)
    has_case = any(report.case_text and report.case_text in c for c in entry.cases)
    if not has_case:
        print("  ✗ 词条 ## 实战判例 未包含新判例")
        return False
    print(f"  ✓ 判例已写入词条（现有 {len(entry.cases)} 条，历史备份 "
          f"{len(store.history_versions(TOPIC_ID))} 份）")
    if report.action == "duplicate":
        print("  ✓ 重复提交被去重吸收（判例已存在，未重复写入）")
    assert len(store.read_index()) > 0
    _p("[index]", f"Wiki_Index 已刷新（上限 {settings.wiki_index_token_limit} tokens）")
    return True


async def recall_case() -> bool:
    """第二步：再次询问相同场景 -> Agent 命中判例作答。"""
    store = WikiStore(get_settings().wiki_store_dir)
    agent = EvoSopAgent()
    plan = None
    tools: list[ToolEvent] = []
    guard = None
    answer_parts: list[str] = []
    answer_final: str | None = None

    async for event in agent.astream_events(FOLLOW_UP_QUESTION):
        etype = event["type"]
        if etype == "routing":
            plan = event["plan"]
        elif etype == "tool_call":
            tools.append(event["event"])
        elif etype == "context_audit":
            audit = event["audit"]
            _p("[audit]", (
                f"total={audit['total_tokens']}/{audit['budget']} tokens｜"
                f"warm={audit['layer_breakdown']['warm']}（含判例词条正文）"
            ))
        elif etype == "guard":
            guard = event["report"]
        elif etype == "token":
            answer_parts.append(event["content"])
        elif etype == "answer":
            answer_final = event["answer"]

    answer = answer_final if answer_final is not None else "".join(answer_parts)
    _p("[routing]", f"route={plan['route']}｜topics={plan['wiki_topics']}" if plan else "（无路由事件）")
    for ev in tools:
        _p("[tool]", f"{ev['tool']}({ev['args']}) {'✓' if ev['ok'] else '✗ ' + ev['error']}")

    ok = True
    if not any(ev["tool"] == "read_wiki" and ev["ok"] for ev in tools):
        print("  ✗ 未执行 read_wiki：判例词条未被加载")
        ok = False
    if guard is None or guard["verdict"] != "pass":
        print(f"  ✗ 守卫未放行：{guard}")
        ok = False
    if "[Wiki:" not in answer:
        print("  ✗ 回复缺少 [Wiki:] 角标")
        ok = False
    if ok:
        print("  ✓ read_wiki 加载词条（含新判例）+ 回复带合法角标 + 守卫放行")
    marker_hit = TICKET_MARKER in answer or "红色预警" in answer
    print(f"  {'✓' if marker_hit else '～'} 判例内容命中（标记/关键信息出现在回复：{marker_hit}，软校验）")

    print(f"\n--- 复问回复（{len(answer)} 字符）---\n{answer}")
    return ok


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    dry_qa = "--dry-qa" in sys.argv

    mode = resolve_observability_mode()
    _p("[observability]", f"mode={mode}")
    settings = get_settings()
    store = WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)

    ok = True
    if not dry_qa:
        worker = FeedbackWorker(store=store)
        ok = asyncio.run(submit_closure(worker))
        flush_observability()
    ok = asyncio.run(recall_case()) and ok
    flush_observability()

    print(f"\n{'=' * 72}\n验证结果：{'全部通过 ✓' if ok else '存在失败 ✗'}\n{'=' * 72}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
