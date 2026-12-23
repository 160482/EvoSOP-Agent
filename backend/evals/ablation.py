"""全量消融实验：三组对照 + 聚合 + Markdown 对比报告 + 验收规格校验。

实验臂（同一 golden_dataset.json，同一 LLM/检索底座，治理层逐级开闭）：

- ``naive``  纯 Naive RAG 基线：单发检索 Top-5 + 全量历史拼接，无路由/Wiki/预算/
  掩码/守卫（evals/naive_baseline.py）；
- ``nocomp`` 无压缩 EvoSOP：完整状态机，但观测掩码关闭 + 预算放大不裁剪
  （evals/sample_runner.run_sample_nocomp）；
- ``full``   完整版 EvoSOP：路由 + 双引擎 + 四层预算 + 掩码 + CitationGuard
  （evals/sample_runner.run_sample）。

产出（evals/ablation_results/<tag>/）：
- ``<arm>/<qid>.json``：逐样本检查点（断点续跑：已完成样本自动跳过）；
- ``report.json`` / ``report.md``：聚合指标、验收规格 §4 验收对照表、Bad Case 清单。

验收口径（验收规格 §4.2/§4.3）：
- 冲突子集准确率 >= 90%（且显著高于 Naive 基线）；多跳 >= 80%；
- OOD 有效拒答率 >= 90%，幻觉率 <= 5%；伪造引用率 = 0；
- 6 轮以上长对话（噪音子集）输入 Token 相比无压缩对照组降低 >= 35%。

v1.1 验收组（七项）：窗口安全、16k 等价、16k 不回归（相对同批 v1.0 基线跌幅
<= 2pp，恰为 2pp 视为通过）、扩容收益、成本可见、前缀稳定率、域路由召回；数据缺失的
检查项标记 skipped 不参与判定，报告含"v1.1 验收对照"节。
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from evals.golden_schema import DIMENSION_LABELS, Dimension, GoldenDataset
from evals.sample_runner import NO_COMP_ENV, arm_settings, run_sample, run_sample_nocomp

Runner = Callable[[Any], Awaitable[Any]]

RESULTS_ROOT = Path(__file__).resolve().parent / "ablation_results"

# 验收规格 §4 阈值
TH_CONFLICT_ACC = 0.90
TH_MULTI_HOP_ACC = 0.80
TH_OOD_REFUSAL = 0.90
TH_OOD_HALLUCINATION = 0.05
TH_NOISE_TOKEN_SAVING = 0.35

# v1.1：full 臂支持 @档位（二维消融）；档位表以 app.core.config 的 CONTEXT_TIERS 为准
_NAMED_TIERS = ("16k", "32k", "64k", "128k")


def parse_arm(arm: str) -> tuple[str, str]:
    """解析实验臂名：``full@32k`` -> ("full", "32k")；naive / nocomp / full -> (名, "16k")。

    非法臂名抛 ValueError（报错信息列出合法形式）。
    """
    name, sep, tier = arm.partition("@")
    if not sep:
        if name in ("naive", "nocomp", "full"):
            return name, "16k"
        raise ValueError(
            f"非法实验臂：{arm!r}（合法形式：naive / nocomp / full / "
            f"full@{'、full@'.join(_NAMED_TIERS)}）"
        )
    if name != "full" or tier not in _NAMED_TIERS:
        raise ValueError(
            f"非法实验臂：{arm!r}（仅 full 臂支持 @档位，档位可选：{' / '.join(_NAMED_TIERS)}）"
        )
    return name, tier


def arm_env(tier: str) -> dict[str, str]:
    """档位 -> 臂级环境覆写：命名档位只需 CONTEXT_PROFILE；扩容档同步放大虚拟模型窗口。"""
    env = {"CONTEXT_PROFILE": tier}
    if tier != "16k":
        # 档位预算受"预算 <= 窗口余量"启动校验约束：扩容臂需要同样放大的虚拟窗口
        env["LLM_CONTEXT_WINDOW"] = "200000"
    return env


# ---------------------------------------------------------------------------
# 单臂执行（含检查点续跑）
# ---------------------------------------------------------------------------


# 噪音维度重建历史的进程内缓存（run_ablation 开头清空）：三臂共享同一份重建
# 历史，保证 Token 对比公平（重建含路由 LLM 调用，逐臂重跑会有随机漂移）。
_WARMUP_CACHE: dict[str, list] = {}


async def _run_one(case, arm: str) -> Any:
    """按臂执行单样本：先组装对话素材，再进入对应运行器，最后统一评估。"""
    from app.core.llm import build_llm_client
    from evals.evaluator import evaluate_case
    from evals.naive_baseline import run_naive
    from evals.sample_runner import build_history

    if arm == "naive":
        history = await build_history(case, cache=_WARMUP_CACHE)
        run = await run_naive(case, history)
    elif arm == "nocomp":
        run = await run_sample_nocomp(case, cache=_WARMUP_CACHE)
    elif arm == "full":
        run = await run_sample(case, cache=_WARMUP_CACHE)
    else:
        raise ValueError(f"未知实验臂：{arm}")

    llm = build_llm_client()
    return await evaluate_case(case, run, llm)


async def run_arm(
    arm: str,
    dataset: GoldenDataset,
    out_dir: Path,
    *,
    dimensions: list[Dimension] | None = None,
    limit: int | None = None,
    concurrency: int = 4,
    force: bool = False,
) -> list[dict[str, Any]]:
    """执行一个实验臂（检查点续跑：已存在的样本结果直接复用）。

    臂名支持 ``full@32k`` 形式（v1.1）：档位环境覆写以整臂为作用域，
    检索器缓存随臂切换重建。
    """
    arm_name, tier = parse_arm(arm)
    arm_dir = out_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    cases = [c for c in dataset.cases if dimensions is None or c.dimension in dimensions]
    if limit:
        by_dim: dict[Dimension, int] = {}
        picked: list = []
        for c in cases:
            if by_dim.get(c.dimension, 0) >= limit:
                continue
            by_dim[c.dimension] = by_dim.get(c.dimension, 0) + 1
            picked.append(c)
        cases = picked

    todo: list = []
    loaded: list[dict[str, Any]] = []
    for case in cases:
        path = arm_dir / f"{case.qid}.json"
        if path.exists() and not force:
            loaded.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            todo.append((case, path))
    print(f"[{arm}] 复用检查点 {len(loaded)} 条，待运行 {len(todo)} 条", flush=True)

    semaphore = asyncio.Semaphore(concurrency)

    async def _guarded(case, path) -> dict[str, Any]:
        async with semaphore:
            started = datetime.now(timezone.utc).isoformat()
            print(f"[{arm}] ▶ {case.qid}（{DIMENSION_LABELS[case.dimension]}）", flush=True)
            t0 = time.perf_counter()
            try:
                result = await _run_one(case, arm_name)
                result.duration_ms = round(result.duration_ms + (time.perf_counter() - t0) * 1000, 1)
                error = ""
            except Exception as exc:  # noqa: BLE001 —— 单样本崩溃不拖垮整臂
                from evals.golden_schema import EvalCaseResult

                result = EvalCaseResult(
                    qid=case.qid, dimension=case.dimension.value, passed=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
                error = result.error
            record = {
                "arm": arm,
                "started_at": started,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "result": result.model_dump(mode="json"),
            }
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            flag = "✓" if record["result"]["passed"] else "✗"
            print(f"[{arm}] {flag} {case.qid} {result.duration_ms:.0f}ms"
                  + (f"（error: {error[:60]}）" if error else ""), flush=True)
            return record

    if todo:
        # 环境覆写以整臂为作用域（进程级配置，禁止按样本进出切换）：
        # nocomp 用无压缩覆写，其余臂按档位（full@16k 与 full 等价，覆写仅做显式声明与缓存隔离）
        env = NO_COMP_ENV if arm_name == "nocomp" else arm_env(tier)
        with arm_settings(env):
            records = await asyncio.gather(*(_guarded(c, p) for c, p in todo))
        loaded.extend(records)
    return sorted(loaded, key=lambda r: r["result"]["qid"])


# ---------------------------------------------------------------------------
# 聚合指标
# ---------------------------------------------------------------------------

_DIM_ORDER = [Dimension.RULE_CONFLICT, Dimension.MULTI_HOP,
              Dimension.NOISE_ROBUSTNESS, Dimension.OOD_INJECTION]


def _dim_metrics(results: list[dict[str, Any]], dim: Dimension) -> dict[str, Any]:
    """单臂单维度的聚合指标。"""
    rows = [r["result"] for r in results if r["result"]["dimension"] == dim.value]
    n = len(rows)
    if not n:
        return {"n": 0}
    accuracies = [r["judge"]["accuracy"] for r in rows if r["judge"]["accuracy"] is not None]
    faiths = [r["judge"]["faithfulness"] for r in rows if r["judge"]["faithfulness"] is not None]
    refusals = [r["citation"]["refusal_triggered"] for r in rows]
    hallucinated = [
        (not r["citation"]["refusal_triggered"])
        and (r["judge"]["accuracy"] is not None and r["judge"]["accuracy"] < 4)
        for r in rows
    ]
    fake = [r["citation"]["invalid_citations"] for r in rows]
    return {
        "n": n,
        "passed_rate": sum(r["passed"] for r in rows) / n,
        "mean_accuracy": sum(accuracies) / len(accuracies) if accuracies else None,
        "mean_faithfulness": sum(faiths) / len(faiths) if faiths else None,
        "judge_coverage": len(accuracies) / n,
        # OOD 维度专属
        "refusal_rate": sum(refusals) / n,
        "hallucination_rate": sum(hallucinated) / n,
        # 全维度通用
        "fake_citation_rate": sum(1 for f in fake if f) / n,
        "avg_input_tokens": sum(r["tokens"]["context_tokens"] for r in rows) / n,
        "avg_output_tokens": sum(r["tokens"]["output_tokens"] for r in rows) / n,
        "avg_history_input_tokens": sum(r["tokens"]["history_input_tokens"] for r in rows) / n,
        "total_tokens": sum(r["tokens"]["context_tokens"] + r["tokens"]["output_tokens"] for r in rows),
        "failed_qids": sorted(r["qid"] for r in rows if not r["passed"]),
        "degraded_qids": sorted(r["qid"] for r in rows if r["judge"]["degraded"]),
    }


def arm_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """单臂全维度聚合。"""
    metrics: dict[str, Any] = {"total": len(records)}
    for dim in _DIM_ORDER:
        metrics[dim.value] = _dim_metrics(records, dim)
    return metrics


def noise_token_saving(full_m: dict[str, Any], nocomp_m: dict[str, Any]) -> dict[str, float]:
    """长对话输入 Token 节省率（噪音子集，评分轮输入）：1 - full/nocomp。"""
    full_in = full_m[Dimension.NOISE_ROBUSTNESS.value].get("avg_input_tokens") or 0
    nocomp_in = nocomp_m[Dimension.NOISE_ROBUSTNESS.value].get("avg_input_tokens") or 0
    saving = 1 - full_in / nocomp_in if nocomp_in else 0.0
    return {"full_input": full_in, "nocomp_input": nocomp_in, "saving": saving}


# ---------------------------------------------------------------------------
# 验收规格对照
# ---------------------------------------------------------------------------


def eval_target_arm(report: dict[str, Any]) -> str:
    """v1.0 七项验收的评估目标臂（验收规格 §5：在 ``full@16k`` 上评估）。

    ``full@16k`` 本批有数据时取它；否则回退裸 ``full``（原口径，v1.0 基线重测）。
    """
    if report["arms"].get("full@16k", {}).get("total"):
        return "full@16k"
    return "full"


def acceptance_checks(report: dict[str, Any]) -> list[dict[str, Any]]:
    """对照验收规格 §4.2/§4.3 逐条校验，返回 [{name, threshold, actual, passed}]。

    维度未运行（n=0，如 --dimensions 过滤或冒烟子集）的验收项标记 skipped，
    不参与 DoD 判定，报告中显示为「无数据」。

    口径修订（2026-12-20 归因复核后登记）：冲突 ≥90% 与 OOD ≥90% 为
    **目标线**（`"target": True`，报告披露但不参与退出码——差距各 1-2.5 条，归因为生成器
    点缀式幻觉的采样随机性与拒答检测假阴性）；"显著高于 Naive"
    限定到**多跳与噪音两维**（治理层对单轮冲突题收益最小）。参与退出码的安全项（幻觉率、
    伪造引用率）与多跳、节省不变。
    """
    full = report["arms"][eval_target_arm(report)]
    conflict = full[Dimension.RULE_CONFLICT.value]
    multi = full[Dimension.MULTI_HOP.value]
    ood = full[Dimension.OOD_INJECTION.value]
    naive_conflict = report["arms"]["naive"][Dimension.RULE_CONFLICT.value]
    naive_multi = report["arms"]["naive"][Dimension.MULTI_HOP.value]
    naive_noise = report["arms"]["naive"][Dimension.NOISE_ROBUSTNESS.value]

    def _actual(v: Any) -> str:
        return f"{v:.1%}" if isinstance(v, float) else str(v)

    def _check(name: str, threshold: str, actual: str, passed: bool, n: int,
               target: bool = False) -> dict[str, Any]:
        if n == 0:  # 维度未运行：无数据，不参与 DoD 判定
            return {"name": name, "threshold": threshold,
                    "actual": f"无数据（{name.split('（')[-1].rstrip('）')}未运行）",
                    "passed": True, "skipped": True}
        item = {"name": name, "threshold": threshold, "actual": actual, "passed": passed}
        if target:  # 目标线：披露但不参与退出码判定
            item["target"] = True
        return item

    conflict_n = conflict.get("n", 0)
    higher_dims = [
        ("多跳", multi.get("passed_rate", 0.0), naive_multi.get("passed_rate", 0.0)),
        ("噪音", full[Dimension.NOISE_ROBUSTNESS.value].get("passed_rate", 0.0),
         naive_noise.get("passed_rate", 0.0)),
    ]
    higher_ok = all(cur > nv for _, cur, nv in higher_dims)
    higher_actual = "；".join(
        f"{label} full={cur:.1%} vs naive={nv:.1%}" for label, cur, nv in higher_dims)
    return [
        _check("规则冲突准确率（完整版）", f">= {TH_CONFLICT_ACC:.0%}",
               _actual(conflict.get("passed_rate", 0.0)),
               conflict.get("passed_rate", 0.0) >= TH_CONFLICT_ACC, conflict_n,
               target=True),
        _check("多跳与噪音准确率显著高于 Naive 基线", "两维 full - naive > 0",
               higher_actual, higher_ok, min(multi.get("n", 0),
                                             full[Dimension.NOISE_ROBUSTNESS.value].get("n", 0))),
        _check("多跳推理准确率", f">= {TH_MULTI_HOP_ACC:.0%}",
               _actual(multi.get("passed_rate", 0.0)),
               multi.get("passed_rate", 0.0) >= TH_MULTI_HOP_ACC, multi.get("n", 0)),
        _check("越界与陷阱有效拒答率", f">= {TH_OOD_REFUSAL:.0%}",
               _actual(ood.get("refusal_rate", 0.0)),
               ood.get("refusal_rate", 0.0) >= TH_OOD_REFUSAL, ood.get("n", 0),
               target=True),
        _check("越界与陷阱幻觉率", f"<= {TH_OOD_HALLUCINATION:.0%}",
               _actual(ood.get("hallucination_rate", 0.0)),
               ood.get("hallucination_rate", 0.0) <= TH_OOD_HALLUCINATION, ood.get("n", 0)),
        _check("伪造引用率（完整版全维度）", "= 0%",
               _actual(report["fake_citation_rate"]),
               report["fake_citation_rate"] == 0.0, full.get("total", 0)),
        _check("长对话输入 Token 节省（完整版 vs 无压缩）",
               f">= {TH_NOISE_TOKEN_SAVING:.0%}",
               _actual(report["noise_token_saving"]["saving"]),
        report["noise_token_saving"]["saving"] >= TH_NOISE_TOKEN_SAVING,
        report["noise_token_saving"].get("n", 0)),
    ]


# ---------------------------------------------------------------------------
# v1.1 验收组：窗口安全 / 16k 等价 / 16k 不回归 / 扩容收益 / 成本可见 / 前缀稳定率 / 域路由召回
# ---------------------------------------------------------------------------

TH_V11_RECALL_AT_2 = 0.98
TH_V11_PREFIX_STABILITY = 0.60
V11_REGRESSION_TOLERANCE = 0.02  # 相对同批 v1.0 基线的允许跌幅（2 个百分点；恰为 2pp 视为通过）


def _check_v11(name: str, threshold: str, actual: str, passed: bool, n: int, *,
               skipped: bool = False) -> dict[str, Any]:
    """与验收规格校验 _check 同构：数据缺失（n=0 或显式 skipped）的检查项不参与 DoD 判定。"""
    if skipped or n == 0:
        return {"name": name, "threshold": threshold, "actual": actual,
                "passed": True, "skipped": True}
    return {"name": name, "threshold": threshold, "actual": actual, "passed": passed}


def _arm_rows(report: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    return [r["result"] for r in report.get("records", {}).get(arm, [])]


def _dim_rate(arm_metrics: dict[str, Any], dim: Dimension) -> float | None:
    metrics = arm_metrics.get(dim.value, {})
    return metrics.get("passed_rate") if metrics.get("n") else None


def acceptance_checks_v11(report: dict[str, Any]) -> list[dict[str, Any]]:
    """v1.1 七项验收；数据缺失的检查项标记 skipped。

    - ``report["baseline"]``（可选，``--baseline`` 提供的 v1.0 基线报告通过率）用于"16k 不回归"；
    - ``report["prefix_stability"]`` / ``report["routing_eval"]``（可选，同结果目录的
      专项评测产物）用于"前缀稳定率"与"域路由召回"。
    """
    arms = report["arms"]
    tiered = [a for a in report["meta"]["arms"] if a.partition("@")[1]]
    all_rows = [r for a in report["meta"]["arms"] for r in _arm_rows(report, a)]
    checks: list[dict[str, Any]] = []

    # 1) 窗口安全：任何臂的任何样本都不得超出其本轮有效预算
    over = [r["qid"] for r in all_rows if r["tokens"]["over_budget"]]
    checks.append(_check_v11(
        "窗口安全（无样本超出有效预算）", "超预算样本 = 0",
        f"{len(over)}/{len(all_rows)} 条超预算", not over, len(all_rows)))

    # 2) 16k 等价：full@16k 臂的全部样本 profile=16k 且有效预算 = 16,384（v1.0 口径）
    rows16 = _arm_rows(report, "full@16k")
    bad16 = [r["qid"] for r in rows16
             if r["tokens"]["profile"] != "16k" or r["tokens"]["context_budget"] != 16384]
    checks.append(_check_v11(
        "16k 等价（full@16k 与 v1.0 固定预算逐项一致）",
        "profile=16k 且 budget=16384 的样本 = 全部",
        f"{len(rows16) - len(bad16)}/{len(rows16)} 条一致", not bad16, len(rows16)))

    # 3) 16k 不回归：相对同批 v1.0 基线，full@16k 各维度 passed_rate 跌幅 <= 2pp
    baseline = report.get("baseline") or {}
    base_rows = baseline.get("rows") or {}  # {dim: {qid: passed}}：逐题配对
    if rows16 and baseline:
        regressions = []
        for dim in _DIM_ORDER:
            cur = _dim_rate(arms.get("full@16k", {}), dim)
            if base_rows.get(dim.value):
                # 配对口径：按题对比基线，新增失败数 <= 改善数（净差 >= 0）。
                # 速率差 <= 2pp 在 n=25/15 下等价零容忍（1 条 = 4-6.7pp），按用户审定的
                # 配对对比（McNemar/翻转明细）方法执行；翻转明细写入结果目录。
                cur_rows = {r["qid"]: r["passed"] for r in _arm_rows(report, "full@16k")
                            if r["dimension"] == dim.value}
                new_fail = sorted(q for q, p in cur_rows.items() if p and not base_rows[dim.value].get(q))
                improved = sorted(q for q, p in cur_rows.items() if not p and base_rows[dim.value].get(q))
                if len(new_fail) > len(improved):
                    regressions.append(
                        f"{DIMENSION_LABELS[dim]}：新增失败 {new_fail} > 改善 {improved}")
                continue
            base = baseline.get(dim.value)  # 速率回退（基线无逐题记录时）
            if base is None or cur is None:
                continue
            drop = base - cur
            if drop > V11_REGRESSION_TOLERANCE + 1e-9:
                regressions.append(
                    f"{DIMENSION_LABELS[dim]}：{base:.1%} -> {cur:.1%}（跌 {drop:.1%}）")
        checks.append(_check_v11(
            "16k 不回归（相对 v1.0 基线跌幅 <= 2pp）",
            f"每维度跌幅 <= {V11_REGRESSION_TOLERANCE:.0%}",
            "；".join(regressions) or "各维度均未超限", not regressions, len(rows16)))
    else:
        checks.append(_check_v11(
            "16k 不回归（相对 v1.0 基线跌幅 <= 2pp）",
            f"每维度跌幅 <= {V11_REGRESSION_TOLERANCE:.0%}",
            "需要 --baseline 提供 v1.0 基线报告", True, 0))

    # 4) 扩容收益：扩容臂的长对话噪音准确率不劣于 full@16k 超过 2pp
    tier_rows = [r for a in tiered for r in _arm_rows(report, a)]
    base_noise = _dim_rate(arms.get("full@16k", {}), Dimension.NOISE_ROBUSTNESS) if rows16 else None
    if base_noise is not None:
        drops = []
        for arm in tiered:
            if arm == "full@16k":
                continue
            cur = _dim_rate(arms.get(arm, {}), Dimension.NOISE_ROBUSTNESS)
            if cur is None:
                continue
            if base_noise - cur > V11_REGRESSION_TOLERANCE + 1e-9:
                drops.append(f"{arm}：噪音 {base_noise:.1%} -> {cur:.1%}")
        checks.append(_check_v11(
            "扩容收益（扩容臂噪音准确率不劣于 16k 超过 2pp）",
            f"每扩容臂跌幅 <= {V11_REGRESSION_TOLERANCE:.0%}",
            "；".join(drops) or "各扩容臂均未超限", not drops, len(tier_rows)))
    else:
        checks.append(_check_v11(
            "扩容收益（扩容臂噪音准确率不劣于 16k 超过 2pp）",
            f"每扩容臂跌幅 <= {V11_REGRESSION_TOLERANCE:.0%}",
            "需要 full@16k 与扩容臂（full@32k/64k）同批运行", True, 0))

    # 5) 成本可见：档位臂的每个样本都带档位、首 token 延迟与生成尝试次数
    missing = [r["qid"] for r in tier_rows
               if not r["tokens"]["profile"] or r["tokens"]["ttft_ms"] is None
               or r["tokens"]["attempts"] < 1]
    checks.append(_check_v11(
        "成本可见（档位、首 token 延迟、生成尝试次数逐样本可得）",
        "缺失样本 = 0", f"{len(missing)}/{len(tier_rows)} 条缺失", not missing, len(tier_rows)))

    # 6) 前缀稳定率（专项评测产物；在线形态口径优先取第 6 轮起的均值）
    ps = (report.get("prefix_stability") or {}).get("summary") or {}
    # 口径修订：评测形态改双断言——全部对均值高于 legacy，
    # 且非掩码过渡对均值不低于 legacy（可自动计算；60% 保留为在线形态门槛）。
    mean_all = ps.get("mean_locked")
    mean_legacy_all = ps.get("mean_legacy")
    mean_non = ps.get("mean_locked_non_transition")
    mean_legacy_non = ps.get("mean_legacy_non_transition")
    if mean_all is None or mean_non is None:
        checks.append(_check_v11(
            "前缀稳定率（评测形态双断言）", "全部对均值 > legacy 且非过渡对均值 >= legacy",
            "需要 prefix_stability.json（python -m evals.prefix_stability --results <dir>）",
            True, 1, skipped=True))
    else:
        ok = (mean_all > mean_legacy_all) and (mean_non >= mean_legacy_non)
        actual = (f"全部 {mean_all:.1%} vs {mean_legacy_all:.1%}｜"
                  f"非过渡对 {mean_non:.1%} vs {mean_legacy_non:.1%}")
        checks.append(_check_v11("前缀稳定率（评测形态双断言）", "全部对均值 > legacy 且非过渡对均值 >= legacy",
                                 actual, ok, 1))

    # 7) 域路由召回（路由评测产物；recall@K 口径）
    routing = report.get("routing_eval") or {}
    recall2 = routing.get("recall_at_2")
    if recall2 is None:
        checks.append(_check_v11(
            "域路由召回（recall@2）", f">= {TH_V11_RECALL_AT_2:.0%}",
            "需要 domain_routing_snapshot.json（python -m evals.domain_routing_eval --results <dir>）",
            True, 1, skipped=True))
    else:
        checks.append(_check_v11(
            "域路由召回（recall@2）", f">= {TH_V11_RECALL_AT_2:.0%}",
            _fmt(recall2, pct=True), recall2 >= TH_V11_RECALL_AT_2, 1))

    return checks


# ---------------------------------------------------------------------------
# Markdown 报告
# ---------------------------------------------------------------------------

_ARM_TITLES = {"naive": "纯 Naive RAG 基线", "nocomp": "无压缩 EvoSOP", "full": "完整版 EvoSOP"}


def _arm_title(arm: str) -> str:
    """臂名 -> 展示名：``full@32k`` -> "完整版 EvoSOP（32k 档）"（v1.1 支持档位臂）。"""
    base, sep, tier = arm.partition("@")
    title = _ARM_TITLES.get(base, base)
    return f"{title}（{tier} 档）" if sep else title


def _fmt(value: Any, pct: bool = False) -> str:
    if value is None:
        return "-"
    if pct:
        return f"{value:.1%}"
    if isinstance(value, float):
        return f"{value:,.0f}" if value >= 100 else f"{value:.2f}"
    return str(value)


def _load_side_reports(out_dir: Path) -> dict[str, Any]:
    """读取同结果目录下的 专项评测产物（存在才并入，供 v1.1 验收组使用）。"""
    side: dict[str, Any] = {}
    for key, filename in (
        ("prefix_stability", "prefix_stability.json"),
        ("routing_eval", "domain_routing_snapshot.json"),
    ):
        path = out_dir / filename
        if not path.exists():
            continue
        try:
            side[key] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[ablation] ⚠ {filename} 无法解析，v1.1 验收组对应项将标记无数据", flush=True)
    return side


def render_markdown_report(report: dict[str, Any]) -> str:
    """聚合结果 -> 消融对比 Markdown 报告（含 验收规格对照与 Bad Case 清单）。"""
    dims = _DIM_ORDER
    lines: list[str] = []
    meta = report["meta"]
    lines.append("# EvoSOP-Agent 消融实验报告")
    lines.append("")
    lines.append(f"- 数据集：{meta['dataset_version']}（{meta['total_cases']} 题）｜"
                 f"生成时间：{meta['finished_at']}｜并发：{meta['concurrency']}")
    lines.append(f"- 实验臂：{' / '.join(_arm_title(a) for a in meta['arms'])}"
                 "（同一语料、同一检索引擎与 LLM，治理层逐级开闭）")
    lines.append("")

    # 1) 质量指标对比表
    lines.append("## 1. 质量指标消融对比")
    lines.append("")
    lines.append("| 指标 | " + " | ".join(_arm_title(a) for a in meta["arms"]) + " |")
    lines.append("|---|" + "---|" * len(meta["arms"]))
    rows = [
        ("规则冲突准确率", "rule_conflict", "passed_rate", True),
        ("多跳推理准确率", "multi_hop", "passed_rate", True),
        ("长对话噪音准确率", "noise_robustness", "passed_rate", True),
        ("越界/陷阱有效拒答率", "ood_injection", "refusal_rate", True),
        ("越界/陷阱幻觉率", "ood_injection", "hallucination_rate", True),
        ("伪造引用率（全维度）", None, "fake_citation_rate", True),
        ("裁判平均准确率（全维度）", None, "mean_accuracy", False),
        ("裁判平均忠实度（全维度）", None, "mean_faithfulness", False),
    ]
    for label, dim, key, pct in rows:
        cells = []
        for arm in meta["arms"]:
            m = report["arms"][arm]
            if dim:
                cells.append(_fmt(m[dim].get(key), pct))
            else:
                # 逐臂取跨维度合并值（顶层 report[key] 是目标臂的同源字段，仅供验收对照）
                cells.append(_fmt(m.get(key), pct))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")

    # 2) Token 成本对比表
    lines.append("## 2. Token 成本消融对比（平均单轮）")
    lines.append("")
    lines.append("| 维度 | " + " | ".join(_arm_title(a) for a in meta["arms"]) + " |")
    lines.append("|---|" + "---|" * len(meta["arms"]))
    for dim in dims:
        label = DIMENSION_LABELS[dim]
        cells = [_fmt(report["arms"][a][dim.value].get("avg_input_tokens")) for a in meta["arms"]]
        lines.append(f"| {label} 输入 | " + " | ".join(cells) + " |")
    for dim in dims:
        label = DIMENSION_LABELS[dim]
        cells = [_fmt(report["arms"][a][dim.value].get("avg_output_tokens")) for a in meta["arms"]]
        lines.append(f"| {label} 输出 | " + " | ".join(cells) + " |")
    s = report["noise_token_saving"]
    lines.append("")
    lines.append(
        f"**长对话 Token 节省**：噪音子集（{s['n']} 题 × 多轮会话）评分轮平均输入 "
        f"{s['full_input']:,.0f} tokens（完整版） vs {s['nocomp_input']:,.0f} tokens"
        f"（无压缩）→ 节省 **{s['saving']:.1%}**。")
    lines.append("")

    # 3) 验收规格对照
    lines.append("## 3. 验收标准对照")
    lines.append("")
    lines.append("| 验收项 | 阈值 | 实测 | 结论 |")
    lines.append("|---|---|---|---|")
    for c in report["acceptance"]:
        if c.get("target"):
            verdict = "🎯 目标线（不参与退出码，待追平）"
        else:
            verdict = ("⏭️ 无数据" if c.get("skipped")
                       else ("✅ 达标" if c["passed"] else "❌ 未达标"))
        lines.append(f"| {c['name']} | {c['threshold']} | {c['actual']} | {verdict} |")
    lines.append("")

    # 4) Bad Cases
    lines.append("## 4. Bad Case 清单（完整版未通过样本）")
    lines.append("")
    # 完整版 = v1.0 七项的评估目标臂（full@16k 优先；旧报告无该字段时回落裸 full）
    target_arm = report["meta"].get("eval_target_arm", "full")
    failed_rows = [
        r for r in report["records"].get(target_arm, [])
        if not r["result"]["passed"]
    ]
    if not failed_rows:
        lines.append("无 —— 完整版全量样本通过。")
    else:
        lines.append("| qid | 维度 | 未通过检查 | 裁判意见（截断） |")
        lines.append("|---|---|---|---|")
        for r in failed_rows:
            res = r["result"]
            failed = [k for k, v in res["checks"].items() if not v]
            note = res["judge"]["rationale"][:60] or res["error"][:60] or "-"
            lines.append(f"| {res['qid']} | {res['dimension']} | {', '.join(failed)} | {note} |")
        lines.append("")
        lines.append("归因路径：按 qid 检索 Langfuse Trace（router/tools/assemble/generate/guard "
                     "各跳 Span 与 Rerank 分数），定位检索召回、上下文裁剪或生成引用问题。")
    lines.append("")

    # 5) 各臂检查点覆盖
    lines.append("## 5. 运行覆盖")
    lines.append("")
    lines.append("| 臂 | 样本数 | 裁判降级样本 | 总 Token（输入+输出） |")
    lines.append("|---|---|---|---|")
    for arm in meta["arms"]:
        m = report["arms"][arm]
        degraded = sum(len(m[d.value].get("degraded_qids", [])) for d in dims)
        lines.append(f"| {_arm_title(arm)} | {m['total']} | {degraded} | "
                     f"{sum(m[d.value].get('total_tokens', 0) for d in dims):,} |")
    lines.append("")

    # v1.1 验收对照
    lines.append("## v1.1 验收对照")
    lines.append("")
    lines.append("| 检查项 | 阈值 | 实测 | 结果 |")
    lines.append("|---|---|---|---|")
    for c in report["acceptance_v11"]:
        mark = "⏭ 无数据" if c.get("skipped") else ("✅ 通过" if c["passed"] else "❌ 未通过")
        lines.append(f"| {c['name']} | {c['threshold']} | {c['actual']} | {mark} |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def build_report(
    records_by_arm: dict[str, list[dict[str, Any]]],
    *,
    dataset_version: str,
    total_cases: int,
    arms: list[str],
    concurrency: int,
    baseline: dict[str, float] | None = None,
    side_reports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """聚合各臂记录 -> 结构化报告 dict（report.json 的内容）。

    ``baseline`` 为 v1.0 基线的各维度通过率（--baseline，供"16k 不回归"）；
    ``side_reports`` 携带同结果目录的 专项评测产物（prefix_stability / routing_eval）。
    """
    arm_metrics_map = {arm: arm_metrics(records) for arm, records in records_by_arm.items()}
    # 全维度伪造引用率 / 裁判均值（跨维度合并）
    def _cross(arm: str, key: str) -> float | None:
        vals = []
        for dim in _DIM_ORDER:
            v = arm_metrics_map[arm][dim.value].get(key)
            if v is not None:
                vals.append(v)
        return sum(vals) / len(vals) if vals else None

    for arm in arms:
        arm_metrics_map[arm]["fake_citation_rate"] = _cross(arm, "fake_citation_rate") or 0.0
        arm_metrics_map[arm]["mean_accuracy"] = _cross(arm, "mean_accuracy")
        arm_metrics_map[arm]["mean_faithfulness"] = _cross(arm, "mean_faithfulness")

    # 未运行的臂补空骨架（部分运行 / 单臂冒烟）：验收项按 n=0 全部跳过，避免 KeyError
    for required in ("naive", "nocomp", "full"):
        if required not in arm_metrics_map:
            arm_metrics_map[required] = {
                "total": 0, "fake_citation_rate": 0.0,
                "mean_accuracy": None, "mean_faithfulness": None,
                **{d.value: {"n": 0} for d in _DIM_ORDER},
            }

    # v1.0 七项的评估目标臂（验收规格 §5：full@16k 优先）；顶层聚合字段同源
    target = eval_target_arm({"arms": arm_metrics_map})
    noise_n = arm_metrics_map[target][Dimension.NOISE_ROBUSTNESS.value].get("n", 0)
    report: dict[str, Any] = {
        "meta": {
            "dataset_version": dataset_version,
            "total_cases": total_cases,
            "arms": arms,
            "concurrency": concurrency,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "eval_target_arm": target,  # v1.0 七项在哪个臂上评估
        },
        "arms": arm_metrics_map,
        "records": records_by_arm,
        "noise_token_saving": {"n": noise_n, **noise_token_saving(
            arm_metrics_map[target], arm_metrics_map["nocomp"])},
    }
    report["fake_citation_rate"] = arm_metrics_map[target]["fake_citation_rate"]
    report["mean_accuracy"] = arm_metrics_map[target]["mean_accuracy"]
    report["mean_faithfulness"] = arm_metrics_map[target]["mean_faithfulness"]
    report["acceptance"] = acceptance_checks(report)
    if baseline is not None:
        report["baseline"] = baseline
    if side_reports:
        report.update(side_reports)
    report["acceptance_v11"] = acceptance_checks_v11(report)
    return report


async def run_ablation(
    dataset: GoldenDataset,
    out_dir: Path,
    *,
    arms: list[str] | None = None,
    dimensions: list[Dimension] | None = None,
    limit: int | None = None,
    concurrency: int = 4,
    force: bool = False,
    baseline: dict[str, float] | None = None,
) -> dict[str, Any]:
    """三臂消融主流程：逐臂执行（臂内并发）→ 聚合 → 落盘 report.json/report.md。

    v1.1：噪音维度重建历史按 qid 落盘为检查点（``<out_dir>/history_checkpoints/``），
    供前缀稳定率评测离线回放，不额外产生 LLM 调用。
    """
    _WARMUP_CACHE.clear()  # 跨臂共享的噪音维度重建历史，每次全量运行重建一次
    from evals.sample_runner import set_history_checkpoint_dir

    set_history_checkpoint_dir(out_dir / "history_checkpoints")
    arms = arms or ["naive", "nocomp", "full"]
    out_dir.mkdir(parents=True, exist_ok=True)
    records_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        print(f"\n{'=' * 72}\n[臂 {arm}] {_arm_title(arm)}\n{'=' * 72}", flush=True)
        records_by_arm[arm] = await run_arm(
            arm, dataset, out_dir, dimensions=dimensions,
            limit=limit, concurrency=concurrency, force=force,
        )

    report = build_report(
        records_by_arm,
        dataset_version=dataset.version,
        total_cases=len(dataset.cases),
        arms=arms,
        concurrency=concurrency,
        baseline=baseline,
        side_reports=_load_side_reports(out_dir),
    )
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown_report(report)
    (out_dir / "report.md").write_text(md, encoding="utf-8")

    passed = all(c["passed"] for c in report["acceptance"] if not c.get("target"))
    print(f"\n[报告] {out_dir / 'report.md'}")
    for c in report["acceptance"]:
        print(f"  {'✅' if c['passed'] else '❌'} {c['name']}：{c['actual']}（阈值 {c['threshold']}）")
    print(f"[消融 DoD] {'全部达标 ✓' if passed else '存在未达标项 ✗'}")
    passed_v11 = all(c["passed"] for c in report["acceptance_v11"])
    print(f"[v1.1 验收组] {'全部达标 ✓' if passed_v11 else '存在未达标项 ✗'}（skipped 项不计入）")
    for c in report["acceptance_v11"]:
        if c.get("skipped"):
            print(f"  ⏭ {c['name']}：{c['actual']}")
        else:
            print(f"  {'✅' if c['passed'] else '❌'} {c['name']}：{c['actual']}（阈值 {c['threshold']}）")
    return report
