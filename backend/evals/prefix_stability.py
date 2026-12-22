"""前缀稳定率评测（v1.1，不调 LLM）：用真实组装器回放相邻轮次提示，量化锁定布局的跨轮可复用性。

数据来源：``python evals/run_eval.py --ablation`` 产出的噪音会话历史检查点
（``<results>/history_checkpoints/<qid>.json``）。对每个检查点：

1. 把回放消息按 HumanMessage 边界切分成轮次；每轮的 L2 动态区取该轮的真实工具观测
   （read_wiki 观测映射为温层词条、search_rag 观测映射为冷层切片——观测原文即当时温/
   冷层素材的同源内容，体积与形态一致，全程零 LLM、零检索调用）；最后一轮为评测追问，
   该轮不执行工具，L2 为空（如实计入，不作填补）；
2. 用真实 ContextAssembler（现行观测掩码 + 阶梯淘汰 + 预算治理）逐轮组装出锁定布局的
   最终消息序列；再按同一素材重排 legacy（v1.0）布局序列（L0 -> 动态区 -> 历史区 -> 问题，
   等 L0 口径，见 技术方案 §5）；
3. 序列化后按相邻轮次计算三个指标：最长公共前缀 tokens（LCP）、前缀稳定率
   （LCP / 上一轮 tokens）、掩码过渡 tokens（上一轮仍是原文、本轮被折叠的原始观测
   tokens = 上一轮审计的 ``mask_pending_tokens``）。

产出（默认写到检查点所在的结果目录）：
- ``prefix_stability.json``：逐检查点与聚合指标 + 报告项（验收读取）；
- ``prefix_stability.md``：人读报告。

运行：cd backend && python -m evals.prefix_stability [--results evals/ablation_results/<tag>]
缺检查点时给出提示并以退出码 1 结束（不抛栈）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.agent.nodes import SYSTEM_PROMPT
from app.context_engine.assembler import ContextAssembler
from app.context_engine.prefix_metrics import (
    legacy_layout,
    mean_stability,
    stability_series,
)
from app.core.config import get_settings
from app.core.tokens import count_tokens
from app.retrieval.hybrid_types import RetrievalHit

RESULTS_ROOT = Path(__file__).resolve().parent / "ablation_results"

_WIKI_TOPIC_RE = re.compile(r"topic=([a-z0-9_]+)")
_CHUNK_ID_RE = re.compile(r"\d+\.\s*`?([A-Za-z0-9_#:.]+)`?\s*（")


class TurnPrompt(BaseModel):
    """一轮回放提示（锁定 / legacy 两种布局）与其审计摘要。"""

    index: int  # 0-based 轮次序号
    question: str
    locked: list  # v1.1 锁定布局的最终消息序列（BaseMessage）
    legacy: list  # 同一素材的 v1.0 布局序列
    mask_pending_tokens: int  # 本轮审计：下一轮将被折叠的原始观测 tokens
    total_tokens: int


class PairMetrics(BaseModel):
    """相邻两轮的前缀比较（锁定与 legacy 同对同框）。"""

    index: int  # 第 index 轮 -> 第 index+1 轮
    lcp_tokens: int
    prev_tokens: int
    cur_tokens: int
    stability: float
    legacy_lcp_tokens: int
    legacy_stability: float
    mask_transition_tokens: int


class CaseStability(BaseModel):
    """单个检查点（一条噪音样本）的前缀稳定率。"""

    qid: str
    turns: int
    pairs: list[PairMetrics] = Field(default_factory=list)
    mean_locked: float = 0.0
    mean_legacy: float = 0.0
    mean_locked_from_turn6: float | None = None  # 第 6 轮起的相邻对均值（不足 7 轮为 None）
    mask_transition_total: int = 0
    mean_prompt_tokens: float = 0.0


# ---------------------------------------------------------------------------
# 检查点回放与逐轮提示生成
# ---------------------------------------------------------------------------


def split_turns(messages: list) -> list[list]:
    """按 HumanMessage 边界切分轮次；每轮以 HumanMessage 开始（工具观测与答复随本轮）。"""
    turns: list[list] = []
    current: list = []
    for m in messages:
        if m.type == "human" and current:
            turns.append(current)
            current = []
        current.append(m)
    if current:
        turns.append(current)
    return turns


def _l2_from_turn(turn_msgs: list) -> tuple[list, list]:
    """把一轮的工具观测还原为温/冷层素材（read_wiki -> 温层词条，search_rag -> 冷层切片）。"""
    warm: list = []
    cold: list = []
    for m in turn_msgs:
        if m.type != "tool":
            continue
        text = str(m.content)
        if getattr(m, "name", "") == "read_wiki" or text.startswith("[read_wiki]"):
            found = _WIKI_TOPIC_RE.search(text)
            from app.context_engine.assembler import WarmWikiItem

            warm.append(WarmWikiItem(
                topic_id=found.group(1) if found else "replayed_wiki",
                title="回放观测", text=text, date="",
            ))
        else:
            found = _CHUNK_ID_RE.search(text)
            chunk_id = found.group(1) if found else "replayed_chunk"
            cold.append(RetrievalHit(
                chunk_id=chunk_id, doc_id=chunk_id.split("#", 1)[0], doc_type="sop",
                title="回放观测", category="", effective_date="",
                text=text, token_count=count_tokens(text), score=0.0, rrf_score=0.0,
            ))
    return warm, cold


def _decompose_locked(messages: list) -> tuple:
    """拆出锁定布局的四段：L0 系统 / L1 历史区 / L2 动态区（温冷系统消息）/ 当前问题。"""
    hot = messages[0]
    query = messages[-1]
    dynamic_start = len(messages) - 1
    for i, m in enumerate(messages[1:-1], start=1):
        content = str(m.content)
        if "<wiki_knowledge>" in content or "<retrieved_evidence" in content:
            dynamic_start = i
            break
    history = messages[1:dynamic_start]
    dynamic = messages[dynamic_start:-1]
    return hot, history, dynamic, query


def build_case_series(checkpoint: dict, *, settings=None) -> list[TurnPrompt]:
    """把一个检查点回放为逐轮提示：真实组装器生成锁定布局，同一素材重排 legacy 布局。"""
    from langchain_core.messages import HumanMessage

    settings = settings or get_settings()
    assembler = ContextAssembler(settings)
    try:
        from app.ingestion.wiki_store import WikiStore

        root_index = WikiStore(settings.wiki_store_dir).read_index()
    except FileNotFoundError:
        root_index = ""  # 知识库未初始化：热层只有系统提示（如实计量）

    from evals.sample_runner import _record_to_message

    raw = checkpoint.get("messages") or []
    messages = [_record_to_message(r) if isinstance(r, dict) else r for r in raw]
    # 最终追问：检查点自带 question（落盘）；旧格式缺失时回落为最后一条用户消息
    final_question = checkpoint.get("question") or next(
        (str(m["content"]) for m in reversed(messages) if m.type == "human"), "")
    turns = split_turns([*messages, HumanMessage(content=final_question)])
    prompts: list[TurnPrompt] = []
    prior: list = []
    for index, turn in enumerate(turns):
        question = str(turn[0].content)
        warm, cold = _l2_from_turn(turn)
        locked, audit = assembler.assemble(
            system_prompt=SYSTEM_PROMPT, wiki_index=root_index,
            loaded_wikis=warm, rag_chunks=cold,
            chat_history=list(prior), current_query=question,
        )
        hot, history_msgs, dynamic_msgs, query = _decompose_locked(locked)
        legacy = legacy_layout([hot], history_msgs, dynamic_msgs, [query])
        prompts.append(TurnPrompt(
            index=index, question=question, locked=locked, legacy=legacy,
            mask_pending_tokens=audit.mask_pending_tokens, total_tokens=audit.total_tokens,
        ))
        prior = [*prior, *turn]  # 本轮的问答与工具观测进入下一轮历史
    return prompts


def evaluate_case(qid: str, prompts: list[TurnPrompt]) -> CaseStability:
    """相邻轮次三指标（锁定与 legacy 同对同框）+ 聚合。"""
    locked_series = stability_series([p.locked for p in prompts])
    legacy_series = stability_series([p.legacy for p in prompts])
    pairs = [
        PairMetrics(
            index=i,
            lcp_tokens=locked.lcp_tokens, prev_tokens=locked.prev_tokens,
            cur_tokens=locked.cur_tokens, stability=locked.stability,
            legacy_lcp_tokens=g.lcp_tokens, legacy_stability=g.stability,
            mask_transition_tokens=prompts[i].mask_pending_tokens,
        )
        for i, (locked, g) in enumerate(zip(locked_series, legacy_series))
    ]
    enough_turns = len(pairs) >= 6  # 第 6 轮起：pairs[5:]（第 5 对 -> 末对）
    return CaseStability(
        qid=qid,
        turns=len(prompts),
        pairs=pairs,
        mean_locked=mean_stability(locked_series),
        mean_legacy=mean_stability(legacy_series),
        mean_locked_from_turn6=(mean_stability(locked_series, last=len(pairs) - 5)
                                if enough_turns else None),
        mask_transition_total=sum(p.mask_transition_tokens for p in pairs),
        mean_prompt_tokens=(sum(p.total_tokens for p in prompts) / len(prompts)
                            if prompts else 0.0),
    )


# ---------------------------------------------------------------------------
# 聚合与报告
# ---------------------------------------------------------------------------


def aggregate(cases: list[CaseStability]) -> dict[str, Any]:
    """跨检查点聚合（/c 报告项）：等 L0 口径的均值对比与掩码过渡 tokens。

    v1.1 口径修订（v1.1 修订）：评测形态门禁为双断言——全部对均值高于 legacy，且**非掩码过渡对**
    （mask_transition_tokens=0）均值不低于 legacy；故聚合同时给出非过渡/过渡对的分层均值。
    """
    all_pairs = [p for c in cases for p in c.pairs]
    non_transition = [p for p in all_pairs if p.mask_transition_tokens == 0]
    transition = [p for p in all_pairs if p.mask_transition_tokens > 0]
    from_turn6 = [p.stability for c in cases for p in c.pairs[5:]]
    locked = [p.stability for p in all_pairs]
    legacy = [p.legacy_stability for p in all_pairs]

    def _mean(items: list, key: str) -> float | None:
        vals = [getattr(p, key) for p in items]
        return sum(vals) / len(vals) if vals else None

    return {
        "checkpoints": len(cases),
        "pairs": len(all_pairs),
        "mean_locked": sum(locked) / len(locked) if locked else 0.0,
        "mean_legacy": sum(legacy) / len(legacy) if legacy else 0.0,
        "mean_locked_from_turn6": (sum(from_turn6) / len(from_turn6) if from_turn6 else None),
        "mean_locked_non_transition": _mean(non_transition, "stability"),
        "mean_legacy_non_transition": _mean(non_transition, "legacy_stability"),
        "non_transition_pairs": len(non_transition),
        "mean_locked_transition": _mean(transition, "stability"),
        "mean_legacy_transition": _mean(transition, "legacy_stability"),
        "mask_transition_tokens_total": sum(p.mask_transition_tokens for p in all_pairs),
        "mean_prompt_tokens": (sum(p.cur_tokens for p in all_pairs) / len(all_pairs)
                               if all_pairs else 0.0),
    }


def render_markdown(report: dict[str, Any]) -> str:
    """前缀稳定率报告（/c 报告项）。"""
    lines = ["# 前缀稳定率评测（v1.1）", ""]
    lines.append(f"- 检查点 {report['summary']['checkpoints']} 个｜相邻对 {report['summary']['pairs']} 对｜"
                 "口径：真实组装器回放检查点，等 L0 对比锁定 vs legacy 布局（技术方案 §5）")
    s = report["summary"]
    lines.append(f"- 平均稳定率：锁定 {_fmt(s['mean_locked'])} vs legacy {_fmt(s['mean_legacy'])}")
    if s.get("mean_locked_from_turn6") is not None:
        lines.append(f"- 第 6 轮起均值（锁定）：{_fmt(s['mean_locked_from_turn6'])}（在线门槛为 ≥ 60%，"
                     "评测形态仅作报告项）")
    lines.append(f"- 掩码过渡 tokens 合计：{s['mask_transition_tokens_total']}"
                 f"｜平均提示体积：{s['mean_prompt_tokens']:.0f} tokens")
    lines.append("")
    lines.append("## 逐检查点")
    lines.append("")
    lines.append("| qid | 轮次 | 相邻对 | 锁定均值 | legacy 均值 | 第6轮起(锁定) | 掩码过渡 tokens |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in report["cases"]:
        t6 = _fmt(c["mean_locked_from_turn6"]) if c["mean_locked_from_turn6"] is not None else "-"
        lines.append(
            f"| {c['qid']} | {c['turns']} | {len(c['pairs'])} | {_fmt(c['mean_locked'])} | "
            f"{_fmt(c['mean_legacy'])} | {t6} | {c['mask_transition_total']} |"
        )
    lines.append("")
    lines.append("## 逐对明细（锁定 vs legacy）")
    lines.append("")
    lines.append("| qid | 对 | LCP(锁定) | 上一轮 tokens | 稳定率(锁定) | LCP(legacy) | 稳定率(legacy) | 掩码过渡 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for c in report["cases"]:
        for p in c["pairs"]:
            lines.append(
                f"| {c['qid']} | {p['index']}->{p['index'] + 1} | {p['lcp_tokens']} | "
                f"{p['prev_tokens']} | {_fmt(p['stability'])} | {p['legacy_lcp_tokens']} | "
                f"{_fmt(p['legacy_stability'])} | {p['mask_transition_tokens']} |"
            )
    return "\n".join(lines) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def find_checkpoints_dir(results_dir: Path) -> Path | None:
    """结果目录下的 history_checkpoints；缺省时取 ablation_results 下最新的含检查点子目录。"""
    if results_dir.exists():
        candidate = results_dir / "history_checkpoints"
        if candidate.is_dir():
            return candidate
    tagged = sorted(
        (d for d in RESULTS_ROOT.glob("*/history_checkpoints") if d.is_dir()),
        key=lambda p: p.parent.stat().st_mtime, reverse=True,
    )
    return tagged[0] if tagged else None


def run(results_dir: Path, out_dir: Path | None = None) -> int:
    """主流程：读检查点 -> 逐案回放评测 -> 写 JSON/MD 报告。缺检查点时给出提示。"""
    ckpt_dir = find_checkpoints_dir(results_dir)
    if ckpt_dir is None:
        print("[prefix_stability] 未找到噪音会话历史检查点。请先生成：")
        print("  cd backend && python evals/run_eval.py --ablation --limit 2 --tag smoke")
        print("（检查点位于 <结果目录>/history_checkpoints/，由 --ablation 运行写出）")
        return 1

    cases: list[CaseStability] = []
    for path in sorted(ckpt_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        prompts = build_case_series(data)
        cases.append(evaluate_case(data.get("qid", path.stem), prompts))

    report = {
        "checkpoints_dir": str(ckpt_dir),
        "summary": aggregate(cases),
        "cases": [c.model_dump() for c in cases],
    }
    out = out_dir or ckpt_dir.parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "prefix_stability.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "prefix_stability.md").write_text(render_markdown(report), encoding="utf-8")
    s = report["summary"]
    print(f"[prefix_stability] 检查点 {s['checkpoints']} 个｜相邻对 {s['pairs']} 对｜"
          f"锁定 {_fmt(s['mean_locked'])} vs legacy {_fmt(s['mean_legacy'])}")
    print(f"[报告] {out / 'prefix_stability.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EvoSOP-Agent 前缀稳定率评测（不调 LLM）")
    parser.add_argument("--results", default=str(RESULTS_ROOT / "default"),
                        help="消融结果目录（其下 history_checkpoints/ 为历史检查点）")
    parser.add_argument("--out", default=None, help="报告输出目录（缺省与检查点同级）")
    args = parser.parse_args(argv)
    return run(Path(args.results), Path(args.out) if args.out else None)


if __name__ == "__main__":
    sys.exit(main())
