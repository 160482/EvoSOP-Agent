"""域路由召回评测（v1.1，不调 LLM）：确定性域预选在黄金集上的 recall@K 与快照对比。

gold 域映射（技术方案 §5）：``expected_doc_ids`` 经公告 supersedes 映射得到——

- SOP 文档 id（``sop_xxx_v2``）去版本后缀得到主题，按主题所在域归域；
- 公告 id（``notice_*``）经其正文 supersedes 引用的 SOP 主题归域（公告本身不是词条）；
- 工单 id（``TK-*``）不参与归域；无法归域的样本（如 OOD 维度，无锚点）不参与召回统计、
  单独计数。

recall@k 口径：样本的全部 gold 域都出现在确定性预选 Top-k 内记为命中（多域题要求全覆盖，
Top-k 取 3，与在线 Router 的 domain_top_k=2 无关——这里评的是预选器的上限能力）。

快照（``<results>/domain_routing_snapshot.json``）键：数据集版本、注册表版本、停用词表
哈希、各域子索引 sha256、recall@1/2/3、逐样本（qid -> gold/pred/score/hit@k）。
``--strict``：recall@2 >= 98% 且相对既有快照零新增失败（此前 hit@2 的样本不得转为未命中），
否则退出码 1（合成数据上人为制造的误过滤由此触发退出码 1）。

运行：cd backend && python -m evals.domain_routing_eval [--strict] [--results <dir>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.ingestion.wiki_compiler import topic_id_of_doc
from app.ingestion.wiki_store import WikiStore
from app.retrieval.domain_router import DomainRouter, load_stopwords

RESULTS_ROOT = Path(__file__).resolve().parent / "ablation_results"
DEFAULT_DATASET = Path(__file__).resolve().parent / "golden_dataset.json"

SNAPSHOT_FILE = "domain_routing_snapshot.json"
TH_RECALL_AT_2 = 0.98
_EVAL_TOP_K = 3  # 评测预选深度（固定；在线 Router 只取 domain_top_k=2）

_SUPERSEDES_REF_RE = re.compile(r'"([a-z_0-9]+)#([\d.]+)"')


# ---------------------------------------------------------------------------
# gold 域映射
# ---------------------------------------------------------------------------


def topic_domain_map(store: WikiStore) -> dict[str, str]:
    """主题 id -> 域（按域目录扫描）；同一主题出现在多个域属于存储损坏，显式报错。"""
    mapping: dict[str, str] = {}
    for domain in store.registry().ordered:
        for topic in sorted(store.topic_ids_of_domain(domain.domain_id)):
            owner = mapping.get(topic)
            if owner is not None and owner != domain.domain_id:
                raise ValueError(f"主题 {topic} 同时存在于域 {owner} 与 {domain.domain_id}")
            mapping[topic] = domain.domain_id
    return mapping


def notice_topics(raw_docs_dir: Path) -> dict[str, set[str]]:
    """公告 id -> 其 supersedes 引用的 SOP 主题集合（公告经被改写条款归域）。"""
    out: dict[str, set[str]] = {}
    notice_dir = raw_docs_dir / "notices"
    if not notice_dir.is_dir():
        return out
    for path in sorted(notice_dir.glob("*.md")):
        refs = _SUPERSEDES_REF_RE.findall(path.read_text(encoding="utf-8"))
        out[path.stem] = {topic_id_of_doc(sop_id) for sop_id, _ in refs}
    return out


def gold_domains(case, topic_domain: dict[str, str], notices: dict[str, set[str]]) -> set[str]:
    """一条样本的 gold 域集合（SOP 去版本后缀直接归域；公告经 supersedes 归域；工单跳过）。"""
    domains: set[str] = set()
    for doc_id in case.expected_doc_ids:
        base = doc_id.split("#", 1)[0]
        topic = topic_id_of_doc(base) if base.startswith("sop_") else base
        if topic in topic_domain:
            domains.add(topic_domain[topic])
        elif topic.startswith("notice_"):
            domains |= {topic_domain[t] for t in notices.get(topic, set()) if t in topic_domain}
    return domains


# ---------------------------------------------------------------------------
# 评测与快照
# ---------------------------------------------------------------------------


def evaluate_dataset(dataset, store: WikiStore, raw_docs_dir: Path, *, settings=None) -> dict[str, Any]:
    """确定性预选逐样本评估：recall@1/2/3、逐样本行、快照元数据。"""
    settings = settings or get_settings()
    router = DomainRouter(settings)
    stopwords = load_stopwords(settings)
    topic_domain = topic_domain_map(store)
    notices = notice_topics(raw_docs_dir)
    registry = store.registry()

    rows: list[dict[str, Any]] = []
    excluded = 0
    for case in dataset.cases:
        gold = gold_domains(case, topic_domain, notices)
        if not gold:
            excluded += 1
            continue
        ranked = router.preselect(case.question, store, top_k=_EVAL_TOP_K)
        pred = [r.domain_id for r in ranked]
        scores = {r.domain_id: round(r.score, 4) for r in ranked}
        row = {
            "qid": case.qid,
            "dimension": case.dimension.value,
            "gold": sorted(gold),
            "pred": pred,
            "scores": scores,
            "hit_at_1": gold <= set(pred[:1]),
            "hit_at_2": gold <= set(pred[:2]),
            "hit_at_3": gold <= set(pred[:3]),
        }
        rows.append(row)

    n = len(rows)
    recalls = {
        f"recall_at_{k}": (sum(r[f"hit_at_{k}"] for r in rows) / n if n else 0.0)
        for k in (1, 2, 3)
    }
    sub_index_hashes = {
        d.domain_id: _sha256_file(store.domain_index_path(d.domain_id))
        for d in registry.ordered
    }
    return {
        "dataset_version": dataset.version,
        "registry_version": registry.version,
        "stopwords_fingerprint": _sha256_text("\n".join(sorted(stopwords.words))) + f"（{len(stopwords.words)} 词，{stopwords.source}）",
        "sub_index_sha256": sub_index_hashes,
        "evaluated": n,
        "excluded_no_gold": excluded,
        **recalls,
        "rows": rows,
    }


def compare_snapshots(report: dict[str, Any], snapshot: dict[str, Any]) -> list[str]:
    """相对既有快照的回归清单：此前 hit@2 的样本本次未命中。"""
    prev = {r["qid"]: r for r in snapshot.get("rows", [])}
    regressions = []
    for row in report["rows"]:
        before = prev.get(row["qid"])
        if before and before.get("hit_at_2") and not row["hit_at_2"]:
            regressions.append(
                f"{row['qid']}：上次命中（pred={before['pred']}），本次未命中（pred={row['pred']}，gold={row['gold']}）"
            )
    return regressions


def run(dataset_path: Path, results_dir: Path, *, strict: bool = False) -> int:
    """主流程：评测 -> （strict 时）对照快照与门槛 -> 写快照。"""
    from evals.golden_schema import GoldenDataset

    settings = get_settings()
    store = WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)
    dataset = GoldenDataset.model_validate_json(dataset_path.read_text(encoding="utf-8"))
    report = evaluate_dataset(dataset, store, settings.raw_docs_dir)

    snapshot_path = results_dir / SNAPSHOT_FILE
    previous = None
    if snapshot_path.exists():
        try:
            previous = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[routing_eval] ⚠ 既有快照无法解析（忽略对比）：{snapshot_path}")

    regressions = compare_snapshots(report, previous) if previous else []
    below_gate = report["recall_at_2"] < TH_RECALL_AT_2

    print(
        f"[routing_eval] 评估 {report['evaluated']} 条（无 gold 锚点排除 {report['excluded_no_gold']} 条）｜"
        f"recall@1={report['recall_at_1']:.1%} recall@2={report['recall_at_2']:.1%} "
        f"recall@3={report['recall_at_3']:.1%}（门槛 @2 >= {TH_RECALL_AT_2:.0%}）"
    )
    print(f"[routing_eval] 快照键：数据集 {report['dataset_version']}｜注册表 v{report['registry_version']}｜"
          f"{report['stopwords_fingerprint']}")

    failed = strict and (below_gate or bool(regressions))
    if strict:
        if below_gate:
            print(f"[routing_eval] ✗ recall@2 {report['recall_at_2']:.1%} 低于门槛 {TH_RECALL_AT_2:.0%}")
        for r in regressions:
            print(f"[routing_eval] ✗ 相对快照新增失败：{r}")
        if not failed:
            print("[routing_eval] strict 通过 ✓（门槛达标且零新增失败）")

    results_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps({k: v for k, v in report.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[routing_eval] 快照已写入 {snapshot_path}")
    return 1 if failed else 0


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EvoSOP-Agent 域路由召回评测（不调 LLM）")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="黄金评测集 JSON 路径")
    parser.add_argument("--results", default=str(RESULTS_ROOT / "default"), help="快照目录")
    parser.add_argument("--strict", action="store_true",
                        help="recall@2 门槛与零新增失败不满足时退出码 1")
    args = parser.parse_args(argv)
    return run(Path(args.dataset), Path(args.results), strict=args.strict)


if __name__ == "__main__":
    sys.exit(main())
