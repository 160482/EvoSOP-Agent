"""评测运行器：单样本流水线 + 全量三臂消融实验。

用法（在 backend/ 目录下）：

    python evals/run_eval.py                      # 数据集统计 + 用法提示
    python evals/run_eval.py --list               # 分维度题量与题号清单
    python evals/run_eval.py --sample RC-01       # 实跑单条样本并评估
    python evals/run_eval.py --sample RC-01 --strict      # 样本未通过时退出码 1
    python evals/run_eval.py --ablation           # 三臂全量消融 + 报告
    python evals/run_eval.py --ablation --limit 2 --tag smoke   # 冒烟（每维度 2 题）
    python evals/run_eval.py --ablation --force --tag rerun    # 忽略检查点重跑

单样本流程：golden_dataset.json 取样本 → EvoSopAgent 状态机实跑 → evaluator 打分
（确定性引用校验 + Token 成本统计 + LLM-as-a-Judge）→ evals/results/<qid>.json。

消融流程（evals/ablation.py）：naive / nocomp / full 三臂逐臂执行（臂内并发，
逐样本检查点续跑）→ 聚合 → evals/ablation_results/<tag>/report.md + report.json，
并对照验收规格 §4 标准输出达标结论。

退出码：完成 0（--strict/--ablation 模式下未达标为 1）；运行崩溃 1。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # backend/ 入 sys.path

from evals.golden_schema import DIMENSION_LABELS, Dimension, GoldenCase, GoldenDataset  # noqa: E402

DEFAULT_DATASET = Path(__file__).resolve().parent / "golden_dataset.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
ABLATION_ROOT = Path(__file__).resolve().parent / "ablation_results"


def load_dataset(path: Path) -> GoldenDataset:
    """加载并校验评测集 JSON。"""
    return GoldenDataset.model_validate_json(path.read_text(encoding="utf-8"))


def print_dataset_stats(dataset: GoldenDataset) -> None:
    print(f"评测集版本：{dataset.version}｜共 {len(dataset.cases)} 题")
    for dim in Dimension:
        qids = dataset.qids(dim)
        print(f"  [{DIMENSION_LABELS[dim]}] {dim.value:<16} {len(qids):>3} 题：{' '.join(qids)}")


def _print_result(result) -> None:
    failed = [k for k, v in result.checks.items() if not v]
    j = result.judge
    print("\n" + "=" * 72)
    print(f"[评估结果 {result.qid}] {'通过 ✓' if result.passed else '未通过 ✗'}"
          f"（耗时 {result.duration_ms}ms）")
    t = result.tokens
    print(f"  Token：上下文 {t.context_tokens}/{t.context_budget}"
          f"｜输出 {t.output_tokens}｜掩码节省 {t.saved_by_masking}"
          f"｜历史基线 {t.history_input_tokens}")
    c = result.citation
    print(f"  引用：{c.total_citations} 条（有效率 {c.valid_rate:.2f}）｜"
          f"守卫 {c.guard_verdict or '-'}｜最高 rerank="
          f"{c.max_rerank_score if c.max_rerank_score is not None else '-'}")
    if j.degraded:
        reason = j.degrade_reason
        print(f"  裁判：降级（{reason[:60]}…）" if len(reason) > 60 else f"  裁判：降级（{reason}）")
    else:
        print(f"  裁判：忠实度={j.faithfulness}｜准确率={j.accuracy}"
              + (f"｜编造={j.fabrications}" if j.fabrications else ""))
    if failed:
        print(f"  未通过检查项：{failed}")
    if result.error:
        print(f"  运行异常：{result.error}")
    print(f"  回复摘要：{result.answer[:120]}…")
    print("=" * 72)


# ---------------------------------------------------------------------------
# 单样本流水线
# ---------------------------------------------------------------------------


async def _single_pipeline(case: GoldenCase, *, show_stream: bool):
    from app.core.llm import build_llm_client
    from app.core.observability import flush_observability
    from evals.evaluator import evaluate_case
    from evals.sample_runner import run_sample

    run = await run_sample(case, show_stream=show_stream)
    result = await evaluate_case(case, run, build_llm_client())
    flush_observability()
    return result


def _run_single(args) -> int:
    dataset = load_dataset(Path(args.dataset))
    case = dataset.get(args.sample)
    if case is None:
        print(f"[错误] 评测集中不存在样本 {args.sample}；可用 --list 查看题号", file=sys.stderr)
        return 1
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    try:
        result = asyncio.run(_single_pipeline(case, show_stream=not args.no_stream))
    except Exception as exc:  # noqa: BLE001 —— 流水线崩溃
        print(f"[错误] 评估流水线崩溃：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    result.duration_ms = round(result.duration_ms + (time.perf_counter() - t0) * 1000, 1)

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{result.qid}.json"
    out_path.write_text(
        json.dumps(
            {
                "task": "5.1",
                "dataset": Path(args.dataset).name,
                "dataset_version": dataset.version,
                "started_at": started,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "result": result.model_dump(mode="json"),
            },
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    _print_result(result)
    print(f"[落盘] {out_path}")
    if args.strict and not result.passed:
        return 1
    return 0


# ---------------------------------------------------------------------------
# 全量消融
# ---------------------------------------------------------------------------


def _run_ablation(args) -> int:
    from evals.ablation import _DIM_ORDER, parse_arm, run_ablation

    dataset = load_dataset(Path(args.dataset))
    dimensions = None
    if args.dimensions:
        dimensions = [Dimension(d.strip()) for d in args.dimensions.split(",") if d.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    try:
        for arm in arms:
            parse_arm(arm)
    except ValueError as exc:
        print(f"[ablation] {exc}")
        return 1
    out_dir = ABLATION_ROOT / (args.tag or "default")

    baseline = None
    if args.baseline:
        base_path = Path(args.baseline)
        if not base_path.exists():
            print(f"[ablation] ✗ v1.0 基线报告不存在：{base_path}")
            return 1
        try:
            body = json.loads(base_path.read_text(encoding="utf-8"))["arms"]["full"]
            baseline = {
                # 速率：验收摘要用；rows：逐题配对（16k 不回归门禁）
                "rates": {
                    dim.value: body[dim.value]["passed_rate"]
                    for dim in _DIM_ORDER
                    if body.get(dim.value, {}).get("passed_rate") is not None
                },
                "rows": {
                    dim.value: {r["qid"]: r["passed"] for r in body[dim.value].get("rows", [])}
                    for dim in _DIM_ORDER
                },
            }
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            print(f"[ablation] ✗ 基线报告缺少 arms.full 的维度通过率：{exc!r}")
            return 1

    report = asyncio.run(run_ablation(
        dataset, out_dir,
        arms=arms, dimensions=dimensions, limit=args.limit,
        concurrency=args.concurrency, force=args.force, baseline=baseline,
    ))
    ok = (all(c["passed"] for c in report["acceptance"] if not c.get("target"))
          and all(c["passed"] for c in report["acceptance_v11"]))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="EvoSOP-Agent 评测运行器（单样本 / 消融）")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="评测集 JSON 路径")
    parser.add_argument("--sample", help="要实跑评估的样本 qid")
    parser.add_argument("--list", action="store_true", help="仅打印数据集统计")
    parser.add_argument("--no-stream", action="store_true", help="关闭生成过程逐 token 打印")
    parser.add_argument("--strict", action="store_true", help="样本未通过时退出码置 1")
    # ---- 消融 ----
    parser.add_argument("--ablation", action="store_true", help="三臂全量消融实验")
    parser.add_argument("--arms", default="naive,nocomp,full",
                        help="逗号分隔的实验臂（v1.1 支持 full@16k|32k|64k|128k）")
    parser.add_argument("--baseline", default=None,
                        help="v1.0 基线报告 JSON（arms.full 的维度通过率，供 16k 不回归对照）")
    parser.add_argument("--dimensions", help="逗号分隔的维度过滤（默认全部）")
    parser.add_argument("--limit", type=int, help="每维度抽样题量上限（冒烟用）")
    parser.add_argument("--concurrency", type=int, default=4, help="臂内样本并发数")
    parser.add_argument("--force", action="store_true", help="忽略检查点强制重跑")
    parser.add_argument("--tag", help="消融输出子目录名（默认 default）")
    args = parser.parse_args()

    if args.ablation:
        return _run_ablation(args)
    if args.list or not args.sample:
        print_dataset_stats(load_dataset(Path(args.dataset)))
        if not args.sample:
            print("\n用法：python evals/run_eval.py --sample <qid>   # 单样本")
            print("      python evals/run_eval.py --ablation        # 三臂消融")
        return 0
    return _run_single(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 控制台安全输出
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
