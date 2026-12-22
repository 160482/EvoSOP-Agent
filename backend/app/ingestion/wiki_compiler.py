"""异步知识编译 Worker：CREATE / UPDATE / SUPERSEDE 规则覆写。

数据流（对应 技术方案 §2 摄入管道轨 B）：
1. 新文档（SOP / 变更公告）进入 asyncio.Queue；
2. Worker 读取 Wiki_Index.md + 当前受影响词条，调用 LLM 结构化输出决策与合稿；
3. Python 侧确定性地拼装最终 YAML Frontmatter 与修订历史（不让模型重写整个文件）：
   被废止条款的折叠文本由代码依据公告 supersedes 元数据 + 原始 SOP 条款原文生成，
   保证"被废止的旧条款准确折叠进 ## 修订历史"；
4. WikiStore 写入（更新前自动备份）并刷新 Wiki_Index.md（硬限 <= 1000 tokens）。

主题（topic_id）映射规则：SOP 的 `sop_xxx_v2` -> 主题 `sop_xxx`（去版本后缀）；
公告依据 frontmatter supersedes 元数据定位目标主题。

v1.1：词条按业务域分目录（域注册表是唯一事实源）。编译时的域解析：已有词条沿用其域；
新词条依次取文档 frontmatter 的 `domain_id`、LLM 选择（校验注册表）、域预选 Top-1，
仍无法确定则编译失败且不落盘（不产生孤儿词条）。规划提示为"根索引 + 目标域子索引 + 词条"，
LLM 调用数不变。
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.llm import LLMClient, LLMError, build_llm_client
from app.core.observability import observe
from app.ingestion.wiki_store import WikiEntry, WikiStore
from app.retrieval.chunker import _FM_KEY_RE
from app.retrieval.domain_router import DomainRouter

_VERSION_SUFFIX_RE = re.compile(r"_v\d+$")
_FM_LIST_RE = re.compile(r'"([a-z_0-9]+)#([\d.]+)"')

COMPILER_SYSTEM_PROMPT = """你是企业规则知识库（Wiki）的编译器，负责把新文档合并进主题词条。

输出一个 JSON 对象，字段：
{
  "action": "create" | "update" | "supersede",
  "domain_id": "新词条所属业务域（仅 create 时必填；必须逐字取自根索引【业务域】列表中的 domain_id，其余情况留空）",
  "title": "词条标题（create 时必填，其余保持现标题）",
  "category": "词条类目（create 时必填，其余保持现类目）",
  "current_rules_md": "该主题【当前生效规则】的完整正文（Markdown，使用 ### 编号条款，编号递进；只包含现在生效的规则，严禁包含任何已废止内容）",
  "note": "一句话编译说明"
}

判定规则：
- 主题词条不存在 -> create，并依据文档内容从根索引的业务域中选择最贴切的 domain_id；
- 新文档补充信息且与现行规则不冲突 -> update（把新内容融入 current_rules_md）；
- 新文档废止/修改了现行条款 -> supersede（current_rules_md 只写新规则；被废止旧条款由系统自动折叠留档，你无需输出）。

注意：
- 【Wiki_Index.md】是根索引：域路由表（每个业务域一行）与全局红线；全局红线是跨域硬约束，合稿时不得写出与之冲突的条款；
- 【目标域子索引】列出该域现有词条，供判断主题归属与命名；它不含规则正文，规则正文以【当前主题词条】为准；
- current_rules_md 中条款编号从所在主题的实际结构出发、保持连贯；
- 语言使用简体中文，语气与现行条款一致；
- 只输出 JSON 对象，不要输出任何其他文本或代码围栏。
"""


class CompilerPlan(BaseModel):
    action: Literal["create", "update", "supersede"]
    domain_id: str = ""  # create 时模型选定的业务域（须经注册表校验；未注册则回退域预选）
    title: str = ""
    category: str = ""
    current_rules_md: str
    note: str = ""


class CompileReport(BaseModel):
    doc_id: str
    doc_type: str
    topic_id: str
    domain_id: str = ""  # 词条所属业务域（编译失败时可能为空）
    action: str
    folded_revisions: list[str] = Field(default_factory=list)
    index_tokens: int = 0
    ok: bool = True
    error: str = ""


def get_domain_router() -> DomainRouter:
    """域预选器（确定性、零 LLM；测试可替换）。"""
    return DomainRouter(get_settings())


def topic_id_of_doc(doc_id: str) -> str:
    """SOP 文档 id -> 主题 id：去掉版本后缀（sop_xxx_v2 -> sop_xxx）。"""
    return _VERSION_SUFFIX_RE.sub("", doc_id)


def _parse_doc_frontmatter(raw: str) -> tuple[dict[str, str], list[tuple[str, str]], str]:
    """解析 raw_docs 文档的 frontmatter：返回 (单值字段, supersedes 列表, 正文)。"""
    if not raw.startswith("---"):
        raise ValueError("文档缺少 frontmatter")
    parts = raw.split("---", 2)
    fm_block, body = parts[1], parts[2]
    fm: dict[str, str] = {}
    in_list = False
    for line in fm_block.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            continue
        in_list = False
        m = _FM_KEY_RE.match(stripped)
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip().strip('"')
        if value == "":
            in_list = True
            continue
        fm[key] = value
    supersedes = _FM_LIST_RE.findall(fm_block)
    return fm, supersedes, body.strip()


def _extract_clause_text(sop_raw: str, clause_no: str) -> str:
    m = re.search(rf"^###\s*{re.escape(clause_no)}\s+(.+)$", sop_raw, re.MULTILINE)
    if not m:
        raise ValueError(f"原文 SOP 中未找到条款 {clause_no}")
    return m.group(1).strip()


class WikiCompiler:
    def __init__(
        self,
        store: WikiStore,
        llm: LLMClient | Any,
        raw_docs_dir: Path | None = None,
    ):
        self.store = store
        self.llm = llm
        self.raw_docs_dir = raw_docs_dir or get_settings().raw_docs_dir

    # ---- 主题定位 ----

    def _resolve_topic(self, fm: dict[str, str], supersedes: list[tuple[str, str]]) -> str:
        if supersedes:
            return topic_id_of_doc(supersedes[0][0])
        return topic_id_of_doc(fm["doc_id"])

    # ---- 确定性折叠：被废止条款 -> 修订历史 ----

    def _fold_superseded(self, supersedes: list[tuple[str, str]], notice_date: str,
                         notice_id: str) -> list[str]:
        folded: list[str] = []
        for sop_id, clause in supersedes:
            sop_path = self.raw_docs_dir / "sop" / f"{sop_id}.md"
            if not sop_path.exists():
                continue
            sop_raw = sop_path.read_text(encoding="utf-8")
            sop_title = re.search(r"^title:\s*(.+)$", sop_raw.split("---", 2)[1], re.MULTILINE)
            title = sop_title.group(1).strip() if sop_title else sop_id
            old_text = _extract_clause_text(sop_raw, clause)
            folded.append(
                f"~~[{notice_date} 废止] 原《{title}》第 {clause} 条：{old_text}（依据：{notice_id}）~~"
            )
        return folded

    # ---- 域解析 ----

    def _preselect_domain(self, fm: dict[str, str], body: str) -> str:
        """域预选 Top-1（确定性、零 LLM）：用文档标题 + 正文开头做词面匹配；无命中返回空串。"""
        ranked = get_domain_router().preselect(f"{fm.get('title', '')}\n{body[:2000]}", self.store, top_k=1)
        return ranked[0].domain_id if ranked else ""

    @staticmethod
    def _failed(doc_id: str, doc_type: str, topic_id: str, error: str, domain_id: str = "") -> CompileReport:
        return CompileReport(
            doc_id=doc_id, doc_type=doc_type, topic_id=topic_id, domain_id=domain_id,
            action="failed", ok=False, error=error,
        )

    # ---- LLM 决策 ----

    async def _plan(self, *, index_text: str, entry_markdown: str | None,
                    doc_type: str, doc_body: str, target_domain: str = "",
                    domain_index_text: str = "") -> CompilerPlan:
        """单次规划调用：提示 = 根索引 + 目标域子索引（若有）+ 当前主题词条 + 新文档。"""
        sections = [f"【Wiki_Index.md（根索引：域路由表与全局红线）】\n{index_text}"]
        if domain_index_text:
            sections.append(f"【目标域子索引（{target_domain}）】\n{domain_index_text}")
        sections.append(f"【当前主题词条】\n{entry_markdown or '（主题词条不存在，需 create）'}")
        sections.append(f"【新文档（doc_type={doc_type}）】\n{doc_body}")
        data = await self.llm.chat_json(
            [
                {"role": "system", "content": COMPILER_SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(sections)},
            ],
            model=self.llm.fast_model if hasattr(self.llm, "fast_model") else None,
            max_tokens=8192,
        )
        return CompilerPlan.model_validate(data)

    # ---- 单文档编译 ----

    @observe(name="wiki_compile")
    async def compile_document(self, doc_path: Path) -> CompileReport:
        raw = await asyncio.to_thread(doc_path.read_text, "utf-8")
        fm, supersedes, body = _parse_doc_frontmatter(raw)
        doc_id, doc_type = fm["doc_id"], fm["doc_type"]
        topic_id = self._resolve_topic(fm, supersedes)

        existing: WikiEntry | None = None
        entry_markdown: str | None = None
        if self.store.exists(topic_id):
            existing = self.store.read(topic_id)
            entry_markdown = existing.to_markdown()

        # ---- 域解析：已有词条沿用其域；新词条的"暂定域"取 frontmatter 声明，否则取域预选 Top-1 ----
        try:
            registry = self.store.registry()
        except FileNotFoundError:
            return self._failed(
                doc_id, doc_type, topic_id,
                "域注册表不存在（知识库未初始化）：v1.0 平铺库请先运行 "
                "python -m app.ingestion.migrate_v11 --apply；未写入任何内容",
            )
        index_text = self.store.read_index() if self.store.index_path.exists() else self.store.render_root_index()
        domain_id = provisional = ""
        if existing is not None:
            domain_id = existing.domain_id or self.store.entry_path(topic_id).parent.name
            if not registry.has(domain_id):
                return self._failed(
                    doc_id, doc_type, topic_id,
                    f"词条 {topic_id} 所属域 {domain_id!r} 未在注册表中登记，无法编译",
                    domain_id=domain_id,
                )
            provisional = domain_id  # 已有词条：目标域子索引即其所在域
        else:
            declared = fm.get("domain_id", "").strip()
            if declared:
                if not registry.has(declared):
                    return self._failed(
                        doc_id, doc_type, topic_id,
                        f"文档 frontmatter 声明的 domain_id 未注册：{declared!r}"
                        f"（已注册：{[d.domain_id for d in registry.ordered]}）",
                    )
                domain_id = provisional = declared
            else:
                provisional = self._preselect_domain(fm, body)
        domain_index_text = ""
        if provisional:
            try:
                domain_index_text = self.store.read_domain_index(provisional)
            except FileNotFoundError:
                domain_index_text = ""  # 该域还没有子索引（尚无词条）

        try:
            plan = await self._plan(
                index_text=index_text, entry_markdown=entry_markdown,
                doc_type=doc_type, doc_body=body,
                target_domain=provisional, domain_index_text=domain_index_text,
            )
        except LLMError as exc:
            return CompileReport(
                doc_id=doc_id, doc_type=doc_type, topic_id=topic_id, domain_id=domain_id,
                action="failed", ok=False, error=str(exc),
            )

        # 动作纠偏：结构性约束优先于模型输出
        action = plan.action
        if existing is None:
            action = "create"
        elif doc_type == "notice" and supersedes:
            action = "supersede"

        folded = self._fold_superseded(supersedes, fm["effective_date"], doc_id) if doc_type == "notice" else []

        if existing is None and not domain_id:
            chosen = plan.domain_id.strip()
            if chosen and registry.has(chosen):
                domain_id = chosen  # 模型选择（已注册）
            elif provisional:
                domain_id = provisional  # 模型未给出或给出未注册的域：回退预选 Top-1
            else:
                return self._failed(
                    doc_id, doc_type, topic_id,
                    "无法确定新词条所属业务域：文档未声明 domain_id，模型未给出已注册的域，域预选也无命中；未写入任何内容",
                )

        if action == "create":
            spec = registry.get(domain_id)
            entry = WikiEntry(
                topic_id=topic_id,
                title=plan.title or fm["title"],
                # category 保留为展示字段：新建词条取域名
                category=spec.name if spec is not None else (plan.category or fm["category"]),
                domain_id=domain_id,
                tenant_id=self.store.tenant_id,
                last_updated=fm["effective_date"],
                active_sources=[doc_id],
                current_rules=plan.current_rules_md.strip(),
                cases=[], revisions=[],
            )
            self.store.create(entry)
        else:
            entry = existing  # type: ignore[assignment]
            entry.domain_id = domain_id  # 旧文档缺 domain_id 时随本次更新补齐
            entry.current_rules = plan.current_rules_md.strip()
            entry.last_updated = fm["effective_date"]
            if doc_id not in entry.active_sources:
                entry.active_sources.append(doc_id)
            if doc_type == "notice":
                known = set(entry.revisions)
                entry.revisions.extend([f for f in folded if f not in known])
            self.store.update(entry)

        # 词条写入后只重建所在域的子索引（根索引不变）
        report = self.store.index_after_write(topic_id)
        return CompileReport(
            doc_id=doc_id, doc_type=doc_type, topic_id=topic_id, domain_id=domain_id, action=action,
            folded_revisions=folded, index_tokens=report.tokens,
        )


class WikiCompilerWorker:
    """asyncio.Queue 消费 Worker：按提交顺序串行编译，结果与异常都进 results。"""

    def __init__(self, compiler: WikiCompiler):
        self.compiler = compiler
        self.queue: asyncio.Queue[Path] = asyncio.Queue()
        self.results: list[CompileReport] = []
        self._task: asyncio.Task | None = None

    def submit(self, doc_path: Path) -> None:
        self.queue.put_nowait(doc_path)

    async def run(self) -> None:
        while True:
            doc_path = await self.queue.get()
            try:
                report = await self.compiler.compile_document(doc_path)
            except Exception as exc:  # noqa: BLE001 —— 单任务失败不拖垮 Worker
                report = CompileReport(
                    doc_id=doc_path.stem, doc_type="unknown", topic_id="",
                    action="failed", ok=False, error=repr(exc),
                )
            self.results.append(report)
            self.queue.task_done()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.run())

    async def wait_idle(self) -> None:
        await self.queue.join()

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None


async def _bulk_compile() -> int:
    """全量编译：25 篇 SOP 先行（create/merge），10 篇公告按生效日升序重放（supersede）。

    顺序保证每个主题的最终态 = 新规生效 + 被废止旧条款折叠留档；
    已编译过的主题重放 SOP 后由对应公告确定性覆写，不会停留在旧规则。
    """
    settings = get_settings()
    store = WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)
    compiler = WikiCompiler(store, build_llm_client(), raw_docs_dir=settings.raw_docs_dir)

    sop_paths = sorted((settings.raw_docs_dir / "sop").glob("*.md"))
    notice_paths = sorted(
        (settings.raw_docs_dir / "notices").glob("*.md"),
        key=lambda p: _parse_doc_frontmatter(p.read_text("utf-8"))[0].get("effective_date", ""),
    )
    total = len(sop_paths) + len(notice_paths)
    print(f"[bulk] 待编译：SOP={len(sop_paths)} 公告={len(notice_paths)}（共 {total} 篇）", flush=True)

    done = failed = 0
    for i, path in enumerate([*sop_paths, *notice_paths], start=1):
        report = await compiler.compile_document(path)
        done += 1 if report.ok else 0
        failed += 0 if report.ok else 1
        fold_note = f"｜折叠 {len(report.folded_revisions)} 条" if report.folded_revisions else ""
        mark = "✓" if report.ok else "✗"
        print(
            f"[{i:>2}/{total}] {mark} {report.doc_id} -> {report.action} "
            f"主题={report.topic_id} index={report.index_tokens}tok{fold_note}"
            + (f"｜error={report.error[:80]}" if report.error else ""),
            flush=True,
        )

    # 收尾重建索引：根索引 + 各域子索引
    report_index = store.build_root_index()
    domain_tokens = [store.build_domain_index(d).tokens for d in store.domains()]
    entries = store.list_topics()
    domain_note = f"｜域子索引 max={max(domain_tokens)} tokens" if domain_tokens else ""
    print(f"\n[bulk 完成] ok={done} failed={failed}｜主题 {len(entries)} 个｜"
          f"Wiki_Index={report_index.tokens} tokens（上限 {settings.wiki_index_token_limit}）{domain_note}",
          flush=True)
    within_limit = report_index.tokens <= settings.wiki_index_token_limit and all(
        t <= settings.wiki_index_token_limit for t in domain_tokens
    )
    return 0 if failed == 0 and within_limit else 1


async def _demo(fresh: bool) -> int:
    """DoD 演示：喂入基础 SOP，再喂入冲突公告，验收覆写与折叠。"""
    settings = get_settings()
    store = WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)
    compiler = WikiCompiler(store, build_llm_client())
    if fresh:
        for tid in ("sop_logistics_delay", "sop_payment_withdraw"):
            p = store.entry_path(tid)
            if p.exists():
                p.unlink()

    sop_path = settings.raw_docs_dir / "sop" / "sop_logistics_delay_v2.md"
    notice_path = settings.raw_docs_dir / "notices" / "notice_20261101_logistics_delay.md"

    r1 = await compiler.compile_document(sop_path)
    print(f"[1/2] {r1.doc_id} -> {r1.action} 主题={r1.topic_id} index={r1.index_tokens}tok")
    entry = store.read(r1.topic_id)
    assert "5% 支付违约赔付" in entry.current_rules, "SOP 编译后正文应含旧标准（当前生效）"
    assert r1.action == "create", f"首篇应为 create，实际 {r1.action}"

    r2 = await compiler.compile_document(notice_path)
    print(f"[2/2] {r2.doc_id} -> {r2.action} 主题={r2.topic_id} 折叠={len(r2.folded_revisions)}条 index={r2.index_tokens}tok")
    entry = store.read(r2.topic_id)
    assert entry.current_rules != "", "公告覆写后正文不得为空"
    assert r2.folded_revisions and any("5%" in f for f in r2.folded_revisions), (
        "被废止的旧条款（5% 无上限）应折叠进修订历史"
    )
    assert any("5%" in f and f.startswith("~~") for f in entry.revisions), "修订历史区块应含删除线折叠条目"
    assert entry.active_sources and r2.doc_id in entry.active_sources, "active_sources 应登记公告来源"
    assert r2.index_tokens <= settings.wiki_index_token_limit, "Wiki_Index 必须 <= 1000 tokens"

    print("[DoD 通过] SOP 编译为词条 -> 公告 SUPERSEDE 覆写正文，旧条款已折叠进 ## 修订历史")
    print(f"  主题: {entry.topic_id} | 来源: {entry.active_sources} | 修订历史 {len(entry.revisions)} 条")
    return 0


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="EvoSOP Wiki 编译器")
    parser.add_argument("--demo", action="store_true", help="运行演示（真实 LLM）")
    parser.add_argument("--fresh", action="store_true", help="演示前删除受影响主题的现有词条")
    parser.add_argument("--bulk", action="store_true", help="全量编译 raw_docs 下全部 SOP+公告")
    args = parser.parse_args()
    if args.demo:
        raise SystemExit(asyncio.run(_demo(fresh=args.fresh)))
    if args.bulk:
        raise SystemExit(asyncio.run(_bulk_compile()))
    parser.print_help()


if __name__ == "__main__":
    main()
