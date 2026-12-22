"""结构化 Wiki 存储管理与全局索引器。

架构契约（AGENTS.md §3.1）：
- 词条 = Markdown + YAML Frontmatter（topic_id/title/category/last_updated/active_sources）；
- 固定章节：`## 当前生效规则`、`## 实战判例`、`## 修订历史（已废止条款留档）`；
- 更新前自动备份到 `.history/{topic_id}/`（时间戳命名，Git 友好可 Diff）；
- 全局精简目录 `Wiki_Index.md` 经 tiktoken 计数严格 <= 1000 Tokens，超出时逐级收缩
  摘要，仍无法满足则抛错（硬上限绝不突破）。

本模块只负责存储与索引；词条内容的编译逻辑（CREATE/UPDATE/SUPERSEDE）在 WikiCompiler 中实现，通过本模块的读写/备份/追加原语完成。

v1.1：域注册表 ``domains/_registry.json`` 是目录结构的唯一事实源——词条按域分目录
（``domains/<domain_id>/<topic_id>.md``）、备份随域、根索引由注册表渲染。v1.0 的平铺布局已不再
被读写原语支持（v1.1 收口）：旧库必须先运行 ``python -m app.ingestion.migrate_v11 --apply``。
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.core.tokens import count_tokens

INDEX_FILE = "Wiki_Index.md"
WIKI_INDEX_TOKEN_LIMIT = 1000

# ---- v1.1 分层目录 ----
DOMAINS_DIRNAME = "domains"        # 域根目录：wiki_store/domains/<domain_id>/
REGISTRY_FILE = "_registry.json"   # 域注册表（唯一事实源）；不存在 = 知识库未初始化
DOMAIN_INDEX_FILE = "_index.md"    # 域子索引（只供 Router 使用）

SECTION_RULES = "当前生效规则"
SECTION_CASES = "实战判例"
SECTION_REVISIONS = "修订历史（已废止条款留档）"
_FIXED_SECTIONS = (SECTION_RULES, SECTION_CASES, SECTION_REVISIONS)

_TOPIC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DOMAIN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


class WikiFormatError(RuntimeError):
    """Wiki 文档格式不合法（frontmatter 缺字段 / 固定章节缺失等）。"""


class DomainSpec(BaseModel):
    """域注册表中的一个域（v1.1）。

    ``name`` / ``scope`` / ``keywords`` 参与根索引渲染与域预选的词面匹配；
    ``sort_order`` 决定根索引的行序，也是域预选并列时的稳定次序。
    """

    domain_id: str
    name: str
    scope: str = ""
    keywords: list[str] = Field(default_factory=list)
    sort_order: int = 0

    @field_validator("domain_id")
    @classmethod
    def _valid_domain_id(cls, value: str) -> str:
        if not _DOMAIN_ID_RE.match(value):
            raise ValueError(f"domain_id 仅允许小写字母/数字/下划线：{value!r}")
        return value

    @field_validator("name")
    @classmethod
    def _name_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("域名称不能为空白")
        return value.strip()


class DomainRegistry(BaseModel):
    """域注册表：v1.1 目录结构的唯一事实源（域定义 + 全局红线）。

    存储为 ``wiki_store/domains/_registry.json``；根索引 ``Wiki_Index.md`` 由它确定性渲染，
    注册表本身不进入任何提示。``version`` 随人工修订递增，供召回快照区分注册表版本。
    """

    version: int = 1
    domains: list[DomainSpec] = Field(default_factory=list)
    redlines: list[str] = Field(default_factory=list)
    redlines_updated: str = ""  # 仅元信息，不渲染进根索引（避免扰动静态前缀）

    @field_validator("domains")
    @classmethod
    def _unique_domain_ids(cls, domains: list[DomainSpec]) -> list[DomainSpec]:
        seen = [d.domain_id for d in domains]
        dupes = sorted({i for i in seen if seen.count(i) > 1})
        if dupes:
            raise ValueError(f"域注册表中 domain_id 重复：{dupes}")
        return domains

    @property
    def ordered(self) -> list[DomainSpec]:
        """按 (sort_order, domain_id) 排序的域列表（根索引行序 / 预选并列次序）。"""
        return sorted(self.domains, key=lambda d: (d.sort_order, d.domain_id))

    def get(self, domain_id: str) -> DomainSpec | None:
        return next((d for d in self.domains if d.domain_id == domain_id), None)

    def has(self, domain_id: str) -> bool:
        return self.get(domain_id) is not None

    @classmethod
    def load(cls, path: Path) -> "DomainRegistry":
        """从注册表文件加载。文件不存在抛 FileNotFoundError：知识库未初始化
        （v1.0 平铺库需先运行 ``python -m app.ingestion.migrate_v11 --apply``）。"""
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> Path:
        """写回注册表文件（UTF-8，保持键序，便于 Git Diff）。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return path


class WikiEntry(BaseModel):
    """一个 Wiki 词条的完整结构（frontmatter + 三固定章节）。"""

    topic_id: str
    title: str
    category: str
    # v1.1：所属域（新建词条必填，受域注册表校验；迁移前的旧文档缺失时为空串）
    domain_id: str = ""
    # v1.1：租户命名空间（恒为 default，只做字段入库、不做隔离）
    tenant_id: str = "default"
    last_updated: str
    active_sources: list[str] = Field(default_factory=list)
    current_rules: str = ""
    cases: list[str] = Field(default_factory=list)
    revisions: list[str] = Field(default_factory=list)

    @field_validator("topic_id")
    @classmethod
    def _valid_topic_id(cls, value: str) -> str:
        if not _TOPIC_ID_RE.match(value):
            raise ValueError(f"topic_id 仅允许小写字母/数字/下划线：{value!r}")
        return value

    @field_validator("domain_id")
    @classmethod
    def _valid_domain_id(cls, value: str) -> str:
        # 空串 = 旧文档（迁移前）；非空时必须满足 id 规则
        if value and not _DOMAIN_ID_RE.match(value):
            raise ValueError(f"domain_id 仅允许小写字母/数字/下划线：{value!r}")
        return value

    @field_validator("tenant_id")
    @classmethod
    def _valid_tenant_id(cls, value: str) -> str:
        if not _DOMAIN_ID_RE.match(value):
            raise ValueError(f"tenant_id 仅允许小写字母/数字/下划线：{value!r}")
        return value

    @field_validator("last_updated")
    @classmethod
    def _valid_date(cls, value: str) -> str:
        if not _DATE_RE.match(value):
            raise ValueError(f"last_updated 必须为 YYYY-MM-DD：{value!r}")
        return value

    # ---- 序列化：保证固定章节按契约顺序完整存在 ----

    def to_markdown(self) -> str:
        fm_sources = "".join(f'  - "{s}"\n' for s in self.active_sources) or ""
        fm = (
            "---\n"
            f"topic_id: {self.topic_id}\n"
            f"title: {self.title}\n"
            f"category: {self.category}\n"
            f"domain_id: {self.domain_id}\n"
            f"tenant_id: {self.tenant_id}\n"
            f"last_updated: {self.last_updated}\n"
            "active_sources:\n"
            f"{fm_sources}"
            "---\n\n"
        )
        cases = "\n".join(f"- {c}" for c in self.cases) or "- （暂无判例）"
        revisions = "\n".join(f"- {r}" for r in self.revisions) or "- （暂无废止条款）"
        body = (
            f"# {self.title}\n\n"
            f"## {SECTION_RULES}\n{self.current_rules.strip() or '（待编译）'}\n\n"
            f"## {SECTION_CASES}\n{cases}\n\n"
            f"## {SECTION_REVISIONS}\n{revisions}\n"
        )
        return fm + body

    @classmethod
    def from_markdown(cls, text: str, *, expected_topic_id: str | None = None) -> "WikiEntry":
        """解析并严格校验 Wiki 文档；任何结构问题抛 WikiFormatError。"""
        if not text.startswith("---"):
            raise WikiFormatError("缺少 YAML Frontmatter")
        parts = text.split("---", 2)
        if len(parts) < 3:
            raise WikiFormatError("Frontmatter 未正确闭合")
        fm_block, body = parts[1], parts[2]

        fm: dict[str, str] = {}
        active_sources: list[str] = []
        fm_lines = fm_block.splitlines()
        in_sources = False
        for line in fm_lines:
            stripped = line.strip()
            if stripped.startswith("- "):
                if in_sources:
                    active_sources.append(stripped[2:].strip().strip('"'))
                continue
            in_sources = False
            m = re.match(r"^([a-z_]+):\s*(.*)$", stripped)
            if not m:
                continue
            key, value = m.group(1), m.group(2).strip().strip('"')
            if key == "active_sources":
                in_sources = True
                continue
            fm[key] = value

        for required in ("topic_id", "title", "category", "last_updated"):
            if not fm.get(required):
                raise WikiFormatError(f"frontmatter 缺少必填字段：{required}")

        entry = cls(
            topic_id=fm["topic_id"], title=fm["title"], category=fm["category"],
            # v1.1 字段：旧文档缺失时 domain_id 为空串、tenant_id 回落 default
            domain_id=fm.get("domain_id", ""), tenant_id=fm.get("tenant_id") or "default",
            last_updated=fm["last_updated"], active_sources=active_sources,
        )
        if expected_topic_id and entry.topic_id != expected_topic_id:
            raise WikiFormatError(
                f"topic_id 不一致：文件声明 {entry.topic_id!r}，请求 {expected_topic_id!r}"
            )

        # 三固定章节切分
        positions = []
        for name in _FIXED_SECTIONS:
            idx = body.find(f"## {name}")
            if idx < 0:
                raise WikiFormatError(f"缺少固定章节：## {name}")
            positions.append((idx, body.find("\n", idx) + 1, name))
        positions.sort()
        for i, (start, content_start, name) in enumerate(positions):
            end = positions[i + 1][0] if i + 1 < len(positions) else len(body)
            section_text = body[content_start:end].strip()
            if name == SECTION_RULES:
                entry.current_rules = section_text
            else:
                items = [
                    line[2:].strip()
                    for line in section_text.splitlines()
                    if line.startswith("- ") and not line.startswith("- （暂无")
                ]
                if name == SECTION_CASES:
                    entry.cases = items
                else:
                    entry.revisions = items
        return entry


class WikiIndexReport(BaseModel):
    entries: int  # domain = 词条数；root = 域数（根索引不含词条计数）
    tokens: int
    truncated_items: list[str] = Field(default_factory=list)
    # v1.1：索引类型与所属域（root = 根索引；domain = 域子索引）
    scope: Literal["root", "domain"]
    domain_id: str | None = None


class WikiStore:
    """Wiki 词条存储：``domains/<domain_id>/<topic_id>.md``，备份随域放在
    ``domains/<domain_id>/.history/<topic_id>/``。

    域注册表 ``domains/_registry.json`` 是唯一事实源：新建词条的域必须已注册，根索引
    ``Wiki_Index.md`` 由它渲染。注册表不存在时依赖它的操作抛 ``FileNotFoundError``
    （知识库未初始化；v1.0 平铺库需先运行 ``python -m app.ingestion.migrate_v11 --apply``）。
    """

    def __init__(
        self,
        store_dir: Path,
        index_token_limit: int = WIKI_INDEX_TOKEN_LIMIT,
        tenant_id: str = "default",
    ):
        self.store_dir = store_dir
        self.index_token_limit = index_token_limit
        self.tenant_id = tenant_id  # 恒为 default：只做字段入库、不做隔离
        store_dir.mkdir(parents=True, exist_ok=True)

    # ---- 基本路径 ----

    @property
    def domains_dir(self) -> Path:
        return self.store_dir / DOMAINS_DIRNAME

    @property
    def registry_path(self) -> Path:
        return self.domains_dir / REGISTRY_FILE

    def registry(self) -> DomainRegistry:
        """加载域注册表；文件不存在（知识库未初始化）时抛 FileNotFoundError。"""
        return DomainRegistry.load(self.registry_path)

    def entry_path(self, topic_id: str) -> Path:
        """词条文件路径（签名不变）。

        按 ``domains/*/{topic_id}.md`` 定位，调用方无需知道域。词条不存在时回落为根目录下的
        同名路径——根目录不放词条，因此它恒不存在，只用于 ``.exists()`` 判假；新词条落在哪个域
        由 ``create()`` 按 ``entry.domain_id`` 决定。
        """
        return self._locate(topic_id) or self.store_dir / f"{topic_id}.md"

    def _locate(self, topic_id: str) -> Path | None:
        """定位词条文件：找不到返回 None；多域重复属于存储损坏，显式报错。"""
        if not _TOPIC_ID_RE.fullmatch(topic_id) or not self.domains_dir.exists():
            return None
        hits = sorted(self.domains_dir.glob(f"*/{topic_id}.md"), key=lambda p: p.parent.name)
        if len(hits) > 1:
            raise WikiFormatError(
                f"topic_id 在多个域中重复：{topic_id} -> {[p.parent.name for p in hits]}"
            )
        return hits[0] if hits else None

    def _history_dir(self, topic_id: str) -> Path:
        """某词条的备份目录：所在域的 ``.history/<topic_id>/``。"""
        located = self._locate(topic_id)
        return (located.parent if located else self.store_dir) / ".history" / topic_id

    @property
    def index_path(self) -> Path:
        return self.store_dir / INDEX_FILE

    # ---- 域 ----

    def domains(self) -> list[str]:
        """已注册域 id，按 (sort_order, domain_id)。"""
        return [d.domain_id for d in self.registry().ordered]

    def topic_ids_of_domain(self, domain_id: str) -> set[str]:
        """某域目录下的词条 id（按文件位置，不读正文）；域目录不存在返回空集。"""
        domain_dir = self.domains_dir / domain_id
        if not _DOMAIN_ID_RE.fullmatch(domain_id) or not domain_dir.is_dir():
            return set()
        return {p.stem for p in domain_dir.glob("*.md") if p.name != DOMAIN_INDEX_FILE}

    def _require_registered(self, entry: WikiEntry) -> None:
        """新建词条的域必须已注册（不产生孤儿词条）。"""
        if not entry.domain_id:
            raise WikiFormatError(f"新建词条必须指定 domain_id：{entry.topic_id}")
        try:
            registry = self.registry()
        except FileNotFoundError as exc:
            raise WikiFormatError(
                "域注册表不存在（知识库未初始化）：v1.0 平铺库请先运行 "
                "python -m app.ingestion.migrate_v11 --apply，全新部署请先编写 "
                f"{DOMAINS_DIRNAME}/{REGISTRY_FILE}"
            ) from exc
        if not registry.has(entry.domain_id):
            raise WikiFormatError(
                f"domain_id 未注册：{entry.domain_id!r}（已注册：{[d.domain_id for d in registry.ordered]}）"
            )

    # ---- 读写 ----

    def exists(self, topic_id: str) -> bool:
        return self.entry_path(topic_id).exists()

    def read(self, topic_id: str) -> WikiEntry:
        path = self.entry_path(topic_id)
        if not path.exists():
            raise FileNotFoundError(f"Wiki 词条不存在：{topic_id}")
        return WikiEntry.from_markdown(
            path.read_text(encoding="utf-8"), expected_topic_id=topic_id
        )

    def create(self, entry: WikiEntry) -> None:
        if self.exists(entry.topic_id):
            raise FileExistsError(f"Wiki 词条已存在：{entry.topic_id}")
        self._require_registered(entry)
        self._write(entry, self._target_path(entry))

    def update(self, entry: WikiEntry) -> None:
        """更新词条：先把旧版本备份到 .history/，再写新版本（规则覆写留痕）。"""
        if not self.exists(entry.topic_id):
            raise FileNotFoundError(f"Wiki 词条不存在，无法更新：{entry.topic_id}")
        path = self._target_path(entry)  # 先定目标（跨域改写在此拒绝），再备份
        self._backup(entry.topic_id, path)
        self._write(entry, path)

    def _target_path(self, entry: WikiEntry) -> Path:
        """写入目标：已有词条原地覆写；新词条按 domain_id 落到所在域目录。"""
        located = self._locate(entry.topic_id)
        if located is None:
            if not entry.domain_id:
                raise WikiFormatError(f"新建词条必须指定 domain_id：{entry.topic_id}")
            return self.domains_dir / entry.domain_id / f"{entry.topic_id}.md"
        owner = located.parent.name
        if owner != entry.domain_id:
            raise WikiFormatError(
                f"词条 {entry.topic_id} 位于域 {owner}，传入的 domain_id 为 {entry.domain_id!r}："
                "不允许经 create/update 跨域移动或改写 domain_id"
            )
        return located

    def _write(self, entry: WikiEntry, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(entry.to_markdown(), encoding="utf-8")

    def _backup(self, topic_id: str, src: Path) -> Path:
        dest_dir = src.parent / ".history" / topic_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        dest = dest_dir / f"{ts}.md"
        shutil.copy2(src, dest)
        return dest

    def history_versions(self, topic_id: str) -> list[Path]:
        """返回某词条的全部历史备份（时间升序）。"""
        d = self._history_dir(topic_id)
        return sorted(d.glob("*.md")) if d.exists() else []

    def _entry_files(self) -> list[Path]:
        """全部词条文件，按 (domain_id, topic_id) 排序。"""
        files: list[Path] = []
        if self.domains_dir.exists():
            for domain_dir in sorted(p for p in self.domains_dir.iterdir() if p.is_dir()):
                files.extend(
                    p for p in sorted(domain_dir.glob("*.md")) if p.name != DOMAIN_INDEX_FILE
                )
        return files

    def list_topics(self) -> list[WikiEntry]:
        return [
            WikiEntry.from_markdown(
                path.read_text(encoding="utf-8"), expected_topic_id=path.stem
            )
            for path in self._entry_files()
        ]

    # ---- 追加原语（供编译器 / 反馈闭环复用） ----

    def append_case(self, topic_id: str, case_text: str, case_date: str | None = None) -> None:
        """追加实战判例（编译器 / 反馈闭环复用）。

        - ``case_date``：判例沉淀日期（YYYY-MM-DD），缺省沿用词条 last_updated
          （保持既有调用行为不变）；显式传入且晚于词条日期时同步刷新
          ``last_updated``（判例沉淀亦属词条更新，索引"更新"日期随之推进）。
        """
        entry = self.read(topic_id)
        stamp = case_date or entry.last_updated
        if case_date and case_date > entry.last_updated:
            entry.last_updated = case_date
        entry.cases.append(f"[{stamp}] {case_text.strip()}")
        self.update(entry)

    def append_revision(self, topic_id: str, revision_text: str) -> None:
        entry = self.read(topic_id)
        entry.revisions.append(revision_text.strip())
        self.update(entry)

    # ---- 索引：根索引（域路由表）/ 域子索引 ----

    def _write_index_with_shrink(
        self, *, path: Path, title: str, entries: list[WikiEntry],
        domain_id: str, overflow_hint: str = "",
    ) -> WikiIndexReport:
        """逐级收缩摘要写入域子索引；最紧凑仍超限则抛错（硬上限绝不突破）。"""
        truncated: list[str] = []
        content = ""
        for summary_len in (40, 24, 16, 10, 6):
            content = self._render_index(title, entries, summary_len)
            tokens = count_tokens(content)
            if tokens <= self.index_token_limit:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                return WikiIndexReport(
                    entries=len(entries), tokens=tokens, truncated_items=truncated,
                    scope="domain", domain_id=domain_id,
                )
            truncated.append(f"summary_len={summary_len} 轮收缩后仍超限（{tokens} tokens）")
        raise RuntimeError(
            f"域子索引超过 {self.index_token_limit} tokens 硬上限且无法收缩"
            f"（{len(entries)} 词条，最紧凑仍为 {count_tokens(content)} tokens），"
            + (overflow_hint or "请检查是否积累了过多未合并词条")
        )

    def _render_index(self, title: str, entries: list[WikiEntry], summary_len: int) -> str:
        lines = [title, ""]
        by_category: dict[str, list[WikiEntry]] = {}
        for entry in entries:
            by_category.setdefault(entry.category, []).append(entry)
        for category in sorted(by_category):
            lines.append(f"## {category}")
            for entry in by_category[category]:
                summary = self._summary_of(entry, summary_len)
                lines.append(
                    f"- {entry.topic_id}｜{entry.title}｜更新 {entry.last_updated}｜{summary}"
                )
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    @staticmethod
    def _summary_of(entry: WikiEntry, max_chars: int) -> str:
        """取当前生效规则的首句作为摘要（无则用占位），按预算截断。"""
        text = entry.current_rules.strip() or "（待编译）"
        sentence = re.split(r"[。！？\n]", text)[0] if text else "（待编译）"
        sentence = sentence.strip()
        if len(sentence) > max_chars:
            sentence = sentence[: max_chars - 1] + "…"
        return sentence

    def render_root_index(self) -> str:
        """由域注册表确定性渲染根索引（域路由表 + 全局红线）。

        每个域一行 ``domain_id｜名称｜一句话范围｜关键词``，按 (sort_order, domain_id) 排序；
        不含词条日期与词条计数，因此只随域结构与红线变化。
        """
        registry = self.registry()
        lines = ["# Wiki_Index（域路由表）", "", "## 业务域（domain_id｜名称｜一句话范围｜关键词）"]
        for spec in registry.ordered:
            fields = [spec.domain_id, spec.name, spec.scope, "、".join(spec.keywords)]
            lines.append("- " + "｜".join(f for f in fields if f))
        lines += ["", "## 全局红线（跨域硬约束，优先于域内规则；不可作为引用来源）"]
        lines += [f"- {r}" for r in registry.redlines] or ["- （暂无红线）"]
        return "\n".join(lines) + "\n"

    def build_root_index(self) -> WikiIndexReport:
        """写入根索引 Wiki_Index.md；域结构或红线变更时调用，词条写入不触发。"""
        content = self.render_root_index()
        tokens = count_tokens(content)
        if tokens > self.index_token_limit:
            raise RuntimeError(
                f"根索引超过 {self.index_token_limit} tokens 硬上限（{tokens} tokens，"
                f"{len(self.registry().domains)} 个域）：请精简域范围与关键词，或合并域"
            )
        self.index_path.write_text(content, encoding="utf-8")
        return WikiIndexReport(
            entries=len(self.registry().domains), tokens=tokens, scope="root"
        )

    def _require_domain(self, domain_id: str) -> DomainSpec:
        try:
            registry = self.registry()
        except FileNotFoundError as exc:
            raise WikiFormatError(
                "域注册表不存在（知识库未初始化）：v1.0 平铺库请先运行 "
                f"python -m app.ingestion.migrate_v11 --apply，全新部署请先编写 "
                f"{DOMAINS_DIRNAME}/{REGISTRY_FILE}"
            ) from exc
        spec = registry.get(domain_id)
        if spec is None:
            raise WikiFormatError(f"域未注册：{domain_id!r}（已注册：{self.domains()}）")
        return spec

    def domain_index_path(self, domain_id: str) -> Path:
        return self.domains_dir / domain_id / DOMAIN_INDEX_FILE

    def build_domain_index(self, domain_id: str) -> WikiIndexReport:
        """重建某域子索引 ``domains/<domain_id>/_index.md``（只供 Router 使用）。

        行格式含更新日期；摘要按 40/24/16/10/6 字符逐级收缩，超限显式失败并提示拆域。
        """
        spec = self._require_domain(domain_id)
        entries = [self.read(tid) for tid in sorted(self.topic_ids_of_domain(domain_id))]
        path = self.domain_index_path(domain_id)
        title = f"# {spec.name}（{domain_id}，共 {len(entries)} 词条）"
        if not entries:
            content = f"{title}\n\n（本域暂无词条）\n"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return WikiIndexReport(
                entries=0, tokens=count_tokens(content), scope="domain", domain_id=domain_id
            )
        return self._write_index_with_shrink(
            path=path, title=title, entries=entries, domain_id=domain_id,
            overflow_hint=f"请拆分域 {domain_id}（按主题新建域并迁移词条）或合并词条",
        )

    def read_domain_index(self, domain_id: str) -> str:
        """读取域子索引；域未注册抛 WikiFormatError，尚未生成抛 FileNotFoundError。"""
        self._require_domain(domain_id)
        path = self.domain_index_path(domain_id)
        if not path.exists():
            raise FileNotFoundError(
                f"域 {domain_id} 的子索引尚未生成，请先调用 build_domain_index()"
            )
        return path.read_text(encoding="utf-8")

    def index_after_write(self, topic_id: str) -> WikiIndexReport:
        """词条写入后的索引刷新：只重建所在域的子索引（根索引不变）。"""
        located = self._locate(topic_id)
        if located is None:
            raise FileNotFoundError(f"Wiki 词条不存在，无法刷新索引：{topic_id}")
        return self.build_domain_index(located.parent.name)

    def read_index(self) -> str:
        """读取根索引 Wiki_Index.md（域路由表 + 全局红线，由域注册表渲染）。"""
        if not self.index_path.exists():
            raise FileNotFoundError("Wiki_Index.md 尚未生成，请先调用 build_root_index()")
        return self.index_path.read_text(encoding="utf-8")
