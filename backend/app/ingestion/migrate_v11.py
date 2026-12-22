"""v1.0 平铺 Wiki_store -> v1.1 分层目录的确定性迁移。

用法（在 backend/ 下执行）::

    python -m app.ingestion.migrate_v11                        # dry-run：临时副本上完整演练并出校验报告
    python -m app.ingestion.migrate_v11 --apply                # 执行：备份 -> 注册表 -> 搬移 -> 重建索引 -> 校验
    python -m app.ingestion.migrate_v11 --rollback <备份目录>   # 用备份整目录恢复（当前目录挪开保留）

不变量（每条都有对应测试，见 tests/test_migrate_v11.py）：

- **dry-run 零写入**：真实目录的内容指纹（相对路径 + sha256）前后相同。
- **备份先行**：改动任何文件之前生成整目录备份与清单（``_backup_manifest.json``），
  并逐文件对照源目录校验，不一致即中止；续跑与回滚同样先校验清单，损坏即中止。
- **字节保真**：词条正文（frontmatter 之后）逐字节不变，frontmatter 只多出
  ``domain_id`` / ``tenant_id`` 两行；历史版本逐文件搬移，内容与数量不变。
- **幂等**：已迁移的目录再次 ``--apply`` 报告"跳过 N、写入 0"，内容指纹不变。
- **可回滚**：``--rollback`` 恢复后，目录内容指纹与清单一致。
- **可续跑**：中途崩溃后重跑只处理仍在根目录的词条；续跑结果与一次跑完逐字节相同。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel

from app.core.config import get_settings
from app.core.tokens import count_tokens
from app.ingestion.wiki_store import (
    DOMAIN_INDEX_FILE,
    DOMAINS_DIRNAME,
    INDEX_FILE,
    REGISTRY_FILE,
    DomainRegistry,
    DomainSpec,
    WikiStore,
)

BACKUP_MANIFEST_FILE = "_backup_manifest.json"
BACKUP_SUFFIX = ".bak-"
ROLLBACK_ASIDE_SUFFIX = ".pre-rollback-"
FLAT_HISTORY_DIRNAME = ".history"
DEFAULT_TENANT_ID = "default"

# ---- 内置映射：v1.0 的 25 个词条按 topic_id 确定性归入 7 个域 ----
LEGACY_TOPIC_DOMAINS: dict[str, tuple[str, ...]] = {
    "logistics": (
        "sop_logistics_address", "sop_logistics_delay", "sop_logistics_force",
        "sop_logistics_lost", "sop_logistics_return",
    ),
    "aftersales": (
        "sop_aftersales_7days", "sop_aftersales_freight",
        "sop_aftersales_refund_only", "sop_aftersales_resale",
    ),
    "marketing": (
        "sop_marketing_coupon", "sop_marketing_fullreduce",
        "sop_marketing_presale", "sop_marketing_priceprotect",
    ),
    "payment": ("sop_payment_invoice", "sop_payment_split", "sop_payment_withdraw"),
    "compliance": (
        "sop_compliance_ads", "sop_compliance_deposit",
        "sop_compliance_fakesales", "sop_compliance_license",
    ),
    "account": ("sop_account_2fa", "sop_account_subaccount"),
    "open_platform": ("sop_api_gateway", "sop_it_dashboard", "sop_it_webhook"),
}
TOPIC_TO_DOMAIN: dict[str, str] = {
    topic: domain for domain, topics in LEGACY_TOPIC_DOMAINS.items() for topic in topics
}

# ---- 域注册表初值：迁移时写入 domains/_registry.json，之后归管理员维护（重跑不覆盖） ----
DEFAULT_REGISTRY = DomainRegistry(
    version=1,
    domains=[
        DomainSpec(
            domain_id="logistics", name="物流履约",
            scope="发货、揽收与包裹异常：延迟发货、不可抗力报备、丢件理赔、地址修改",
            keywords=["发货", "延迟发货", "虚假发货", "不可抗力", "报备", "丢件", "包裹丢失",
                      "揽收", "地址修改", "运单", "物流"],
            sort_order=1,
        ),
        DomainSpec(
            domain_id="aftersales", name="售后与退货",
            scope="退货退款与售后仲裁：七天无理由、仅退款、运费险、二次销售判定",
            keywords=["退货", "退款", "七天无理由", "仅退款", "运费险", "二次销售", "售后", "仲裁"],
            sort_order=2,
        ),
        DomainSpec(
            domain_id="marketing", name="营销活动",
            scope="优惠券、满减、预售与价保等营销玩法规则",
            keywords=["优惠券", "满减", "预售", "定金", "尾款", "价保", "大促", "核销"],
            sort_order=3,
        ),
        DomainSpec(
            domain_id="payment", name="支付结算",
            scope="商家资金：提现、分账、开票与结算到账",
            keywords=["提现", "分账", "发票", "开票", "结算", "到账"],
            sort_order=4,
        ),
        DomainSpec(
            domain_id="compliance", name="合规经营",
            scope="入驻与经营合规：保证金、资质证照、虚假宣传与刷单处置",
            keywords=["保证金", "资质", "证照", "虚假宣传", "刷单", "炒信", "处罚", "罚款",
                      "入驻", "退店"],
            sort_order=5,
        ),
        DomainSpec(
            domain_id="account", name="账号与安全",
            scope="商家账号体系：主账号、子账号权限与二次验证",
            keywords=["子账号", "主账号", "二次验证", "2fa", "账号", "权限"],
            sort_order=6,
        ),
        DomainSpec(
            domain_id="open_platform", name="开放平台",
            scope="自研系统对接：API 网关限流、Webhook 消息推送与数据看板",
            keywords=["api", "网关", "限流", "429", "webhook", "推送", "重试", "看板",
                      "app_key", "isv"],
            sort_order=7,
        ),
    ],
    # 全局红线初值：跨域硬约束，取自现行 SOP 的共性条款；由管理员维护，不作为引用来源
    redlines=[
        "不可抗力免责以按时报备为前提：事件发生后 24 小时内完成报备，逾期订单不享受免责。",
        "已废止条款只作留档，不得作为现行规则依据；规则冲突时以生效日期最新者为准。",
        "赔付与罚款从商家保证金代扣，余额不足须 7 日内补缴，逾期限制提现。",
        "处理时效以规则明示的工作日数为准，不得向商家承诺规则之外的时效。",
    ],
)


class MigrationError(RuntimeError):
    """迁移中止（未知词条、备份清单不一致、词条格式异常等），中止点之前未改动受保护文件。"""


# ---------------------------------------------------------------------------
# 内容指纹与备份清单
# ---------------------------------------------------------------------------


class ManifestEntry(BaseModel):
    path: str  # 相对备份目录的 POSIX 路径
    sha256: str
    size: int


class BackupManifest(BaseModel):
    version: int = 1
    created: str
    source: str  # 被备份目录的名称
    files: list[ManifestEntry]


class MigrationCheck(BaseModel):
    name: str
    ok: bool
    detail: str = ""


class MigrationReport(BaseModel):
    mode: Literal["dry-run", "apply"] = "apply"
    store_dir: str
    ok: bool = False
    already_migrated: bool = False
    entries_mapped: int = 0  # 映射表内词条：已就位 + 本次搬移
    entries_moved: int = 0
    entries_skipped: int = 0  # 已在域目录中、本次未触碰
    history_dirs_moved: int = 0
    files_written: int = 0
    unknown_topics: list[str] = []
    per_domain: dict[str, int] = {}
    backup_dir: str | None = None
    root_index_tokens: int = 0
    domain_index_tokens: dict[str, int] = {}
    checks: list[MigrationCheck] = []

    def render(self) -> str:
        head = "dry-run：临时副本演练，真实目录零写入" if self.mode == "dry-run" else "apply"
        lines = [f"[migrate_v11 {head}] {self.store_dir}"]
        if self.unknown_topics:
            lines.append(f"  映射表之外的词条：{self.unknown_topics}")
        lines.append(
            f"  词条：映射 {self.entries_mapped}（搬移 {self.entries_moved}，跳过 {self.entries_skipped}），"
            f"历史目录搬移 {self.history_dirs_moved}，文件写入 {self.files_written}"
        )
        if self.per_domain:
            lines.append("  域分布：" + "，".join(f"{d} {n}" for d, n in self.per_domain.items()))
        if self.domain_index_tokens:
            lines.append(
                f"  索引：根索引 {self.root_index_tokens} tokens；域子索引 "
                + "，".join(f"{d} {t}" for d, t in self.domain_index_tokens.items())
            )
        if self.backup_dir:
            lines.append(f"  备份：{self.backup_dir}")
        for check in self.checks:
            mark = "通过" if check.ok else "失败"
            lines.append(f"  [{mark}] {check.name}" + (f"：{check.detail}" if check.detail else ""))
        lines.append("  结论：" + ("通过" if self.ok else "失败"))
        return "\n".join(lines)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files_under(root: Path) -> list[Path]:
    return sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix())


def _fingerprint_of(items: list[tuple[str, str]]) -> str:
    return hashlib.sha256("\n".join(f"{rel}\t{digest}" for rel, digest in items).encode("utf-8")).hexdigest()


def content_fingerprint(root: Path) -> tuple[str, int]:
    """目录内容指纹：(相对路径, sha256) 排序后再哈希。返回 (十六进制, 文件数)。"""
    items = [(p.relative_to(root).as_posix(), sha256_of(p)) for p in _files_under(root)]
    return _fingerprint_of(items), len(items)


def manifest_fingerprint(manifest: BackupManifest) -> tuple[str, int]:
    """清单指纹：与 content_fingerprint 同一口径，可直接比较。"""
    items = sorted((f.path, f.sha256) for f in manifest.files)
    return _fingerprint_of(items), len(items)


def _write_manifest(manifest: BackupManifest, backup_dir: Path) -> Path:
    path = backup_dir / BACKUP_MANIFEST_FILE
    path.write_text(
        json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def load_manifest(backup_dir: Path) -> BackupManifest:
    path = backup_dir / BACKUP_MANIFEST_FILE
    if not path.is_file():
        raise MigrationError(f"备份清单缺失：{path}")
    try:
        return BackupManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, OSError) as exc:
        raise MigrationError(f"备份清单损坏，无法解析：{path}（{exc}）") from exc


def verify_backup(backup_dir: Path, *, against: Path | None = None) -> list[str]:
    """逐文件校验清单；给出 ``against`` 时再对照该目录。返回问题列表（空 = 通过）。"""
    try:
        manifest = load_manifest(backup_dir)
    except MigrationError as exc:
        return [str(exc)]
    listed = {entry.path for entry in manifest.files}
    problems: list[str] = []
    for entry in manifest.files:
        path = backup_dir / entry.path
        if not path.is_file():
            problems.append(f"备份缺少文件：{entry.path}")
        elif sha256_of(path) != entry.sha256 or path.stat().st_size != entry.size:
            problems.append(f"备份文件与清单不一致：{entry.path}")
    extra = {p.relative_to(backup_dir).as_posix() for p in _files_under(backup_dir)} - listed
    extra.discard(BACKUP_MANIFEST_FILE)
    problems += [f"备份中存在清单之外的文件：{rel}" for rel in sorted(extra)]
    if against is not None:
        source = {p.relative_to(against).as_posix(): p for p in _files_under(against)}
        problems += [f"源目录缺少文件：{entry.path}" for entry in manifest.files if entry.path not in source]
        problems += [f"源目录存在清单之外的文件：{rel}" for rel in sorted(set(source) - listed)]
        problems += [
            f"源文件与清单不一致：{entry.path}"
            for entry in manifest.files
            if entry.path in source and sha256_of(source[entry.path]) != entry.sha256
        ]
    return problems


def create_backup(
    store_dir: Path, *, backup_parent: Path | None = None,
    now: Callable[[], datetime] | None = None,
) -> Path:
    """整目录备份 + 清单；写完后、改动任何文件之前逐文件对照源目录，不一致即中止。"""
    moment = (now or datetime.now)()
    parent = backup_parent or store_dir.parent
    backup_dir = parent / f"{store_dir.name}{BACKUP_SUFFIX}{moment.strftime('%Y%m%d-%H%M%S')}"
    seq = 0
    while backup_dir.exists():
        seq += 1
        backup_dir = parent / f"{store_dir.name}{BACKUP_SUFFIX}{moment.strftime('%Y%m%d-%H%M%S')}-{seq}"
    shutil.copytree(store_dir, backup_dir)
    files = [
        ManifestEntry(
            path=p.relative_to(backup_dir).as_posix(), sha256=sha256_of(p), size=p.stat().st_size
        )
        for p in _files_under(backup_dir)
    ]
    _write_manifest(
        BackupManifest(created=moment.strftime("%Y-%m-%dT%H:%M:%S"), source=store_dir.name, files=files),
        backup_dir,
    )
    problems = verify_backup(backup_dir, against=store_dir)
    if problems:
        raise MigrationError(
            "备份清单与源目录不一致，迁移中止（未改动任何文件）：" + "；".join(problems[:5])
            + f"（备份保留在 {backup_dir}）"
        )
    return backup_dir


# ---------------------------------------------------------------------------
# 词条字节级改写：frontmatter 追加两行，其后字节原样保留
# ---------------------------------------------------------------------------

_V11_KEYS = (b"domain_id", b"tenant_id")


def split_frontmatter(data: bytes) -> tuple[bytes, bytes]:
    """与 ``WikiEntry.from_markdown`` 的 ``text.split("---", 2)`` 同构：返回 (frontmatter 块, 其后全部字节)。"""
    parts = data.split(b"---", 2)
    if len(parts) != 3 or parts[0] != b"":
        raise MigrationError("缺少 YAML Frontmatter")
    return parts[1], parts[2]


def _frontmatter_key(line: bytes) -> bytes:
    return line.lstrip().split(b":", 1)[0].strip()


def rewrite_frontmatter(data: bytes, domain_id: str, tenant_id: str = DEFAULT_TENANT_ID) -> bytes:
    """在 ``category:`` 行之后追加 ``domain_id`` / ``tenant_id``，沿用文件自身的换行符。

    已含两行且取值一致时原样返回（幂等）；取值冲突则报错，不静默覆盖。
    """
    fm, rest = split_frontmatter(data)
    lines = fm.splitlines(keepends=True)
    anchor = next((i for i, line in enumerate(lines) if _frontmatter_key(line) == b"category"), None)
    if anchor is None:
        raise MigrationError("frontmatter 缺少 category 行，无法确定插入位置")
    newline = b"\r\n" if lines[anchor].endswith(b"\r\n") else b"\n"

    inserts: list[bytes] = []
    for key, value in ((b"domain_id", domain_id), (b"tenant_id", tenant_id)):
        present = [i for i, line in enumerate(lines) if _frontmatter_key(line) == key]
        if present:
            current = lines[present[0]].split(b":", 1)[1].strip()
            if current != value.encode("utf-8"):
                raise MigrationError(
                    f"{key.decode()} 与映射冲突：文件为 {current.decode(errors='replace')!r}，映射为 {value!r}"
                )
            continue
        inserts.append(key + b": " + value.encode("utf-8") + newline)
    if not inserts:
        return data
    tail = b"" if lines[anchor].endswith(b"\n") else newline  # category 行位于块尾且无换行
    new_fm = b"".join(lines[: anchor + 1]) + tail + b"".join(inserts) + b"".join(lines[anchor + 1:])
    return b"---" + new_fm + b"---" + rest


def strip_v11_lines(data: bytes) -> bytes:
    """去掉 frontmatter 中的 domain_id / tenant_id 行（供"只多两行"校验）。"""
    fm, rest = split_frontmatter(data)
    kept = [line for line in fm.splitlines(keepends=True) if _frontmatter_key(line) not in _V11_KEYS]
    return b"---" + b"".join(kept) + b"---" + rest


def has_v11_fields(data: bytes) -> bool:
    fm, _ = split_frontmatter(data)
    keys = {_frontmatter_key(line) for line in fm.splitlines()}
    return set(_V11_KEYS) <= keys


# ---------------------------------------------------------------------------
# 规划与搬移
# ---------------------------------------------------------------------------


class MigrationPlan(BaseModel):
    legacy_entries: list[str]  # 仍在根目录、待搬移的词条
    history_to_move: list[str]  # 根 .history/ 下待搬移的词条目录
    placed: dict[str, int]  # 已在域目录中的词条数（按域）
    unknown_topics: list[str]  # 映射表之外的词条（含只有历史目录没有词条的）

    @property
    def pending(self) -> bool:
        return bool(self.legacy_entries or self.history_to_move)


def plan_migration(store_dir: Path) -> MigrationPlan:
    """只读规划：根目录词条、根历史目录与未知词条。"""
    root_entries = sorted(p.stem for p in store_dir.glob("*.md") if p.name != INDEX_FILE)
    unknown = [topic for topic in root_entries if topic not in TOPIC_TO_DOMAIN]
    history_dir = store_dir / FLAT_HISTORY_DIRNAME
    root_history = sorted(d.name for d in history_dir.iterdir() if d.is_dir()) if history_dir.is_dir() else []
    unknown += [f"{topic}（仅有历史目录）" for topic in root_history if topic not in TOPIC_TO_DOMAIN]
    placed: dict[str, int] = {}
    domains_dir = store_dir / DOMAINS_DIRNAME
    if domains_dir.is_dir():
        for domain_dir in sorted(p for p in domains_dir.iterdir() if p.is_dir()):
            placed[domain_dir.name] = sum(1 for p in domain_dir.glob("*.md") if p.name != DOMAIN_INDEX_FILE)
    return MigrationPlan(
        legacy_entries=[topic for topic in root_entries if topic in TOPIC_TO_DOMAIN],
        history_to_move=[topic for topic in root_history if topic in TOPIC_TO_DOMAIN],
        placed=placed,
        unknown_topics=unknown,
    )


def move_entry(store_dir: Path, topic_id: str, domain_id: str, tenant_id: str = DEFAULT_TENANT_ID) -> bool:
    """根目录词条 -> 域目录（改写 frontmatter，正文逐字节不变）。返回是否写了新文件。"""
    src = store_dir / f"{topic_id}.md"
    dst = store_dir / DOMAINS_DIRNAME / domain_id / f"{topic_id}.md"
    data = rewrite_frontmatter(src.read_bytes(), domain_id, tenant_id)
    written = False
    if dst.exists():
        if dst.read_bytes() != data:
            raise MigrationError(f"目标词条已存在且与迁移结果不一致：{dst}")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        written = True
    src.unlink()
    return written


def move_history(store_dir: Path, topic_id: str, domain_id: str) -> int:
    """根 .history/<topic>/ -> 域内 .history/<topic>/（逐文件搬移）。返回搬移的文件数。"""
    src = store_dir / FLAT_HISTORY_DIRNAME / topic_id
    dst = store_dir / DOMAINS_DIRNAME / domain_id / FLAT_HISTORY_DIRNAME / topic_id
    dst.mkdir(parents=True, exist_ok=True)
    moved = 0
    for path in sorted(src.iterdir()):
        target = dst / path.name
        if target.exists():
            if not path.is_file() or sha256_of(target) != sha256_of(path):
                raise MigrationError(f"历史版本已存在且内容不一致：{target}")
            continue
        if not path.is_file():
            raise MigrationError(f"历史目录含无法识别的条目：{path}")
        shutil.move(str(path), str(target))
        moved += 1
    src.rmdir()
    return moved


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def validate_migration(store: WikiStore, *, backup_dir: Path | None) -> list[MigrationCheck]:
    """迁移后校验：结构检查总是执行；给出备份目录时再逐词条对照备份。"""
    limit = store.index_token_limit
    checks: list[MigrationCheck] = []

    misplaced: list[str] = []
    for topic, domain in TOPIC_TO_DOMAIN.items():
        if not store.exists(topic):
            continue
        entry = store.read(topic)
        owner = store.entry_path(topic).parent.name
        if entry.domain_id != domain or owner != domain or entry.tenant_id != DEFAULT_TENANT_ID:
            misplaced.append(f"{topic}(domain_id={entry.domain_id!r}, 目录={owner}, tenant_id={entry.tenant_id!r})")
    checks.append(MigrationCheck(
        name="entries_readable_and_in_mapped_domain", ok=not misplaced,
        detail="；".join(misplaced[:5]),
    ))

    leftovers = [p.name for p in store.store_dir.glob("*.md") if p.name != INDEX_FILE]
    flat_history = store.store_dir / FLAT_HISTORY_DIRNAME
    if flat_history.exists():
        leftovers += [f"{FLAT_HISTORY_DIRNAME}/{d.name}" for d in flat_history.iterdir()]
    checks.append(MigrationCheck(
        name="no_root_leftovers", ok=not leftovers, detail="，".join(leftovers[:10]),
    ))

    root_tokens = count_tokens(store.read_index()) if store.index_path.exists() else -1
    domain_tokens = {d: -1 for d in store.domains()}
    for domain in domain_tokens:
        if store.domain_index_path(domain).exists():
            domain_tokens[domain] = count_tokens(store.read_domain_index(domain))
    indexes_ok = (
        0 <= root_tokens <= limit and all(0 <= t <= limit for t in domain_tokens.values())
        and (root_tokens < 0 or store.read_index() == store.render_root_index())
    )
    checks.append(MigrationCheck(
        name="indexes_within_limit", ok=indexes_ok,
        detail=f"根索引 {root_tokens} tokens；域子索引 {domain_tokens}（上限 {limit}）",
    ))
    if not store.domains():
        return checks

    if backup_dir is None:
        return checks
    problems = verify_backup(backup_dir)
    if problems:
        checks.append(MigrationCheck(name="backup_intact", ok=False, detail="；".join(problems[:5])))
        return checks
    manifest = load_manifest(backup_dir)

    body_changed: list[str] = []
    frontmatter_changed: list[str] = []
    missing: list[str] = []
    for entry in manifest.files:
        if "/" in entry.path or not entry.path.endswith(".md") or entry.path == INDEX_FILE:
            continue
        topic = entry.path[:-3]
        if not store.exists(topic):
            missing.append(topic)
            continue
        old = (backup_dir / entry.path).read_bytes()
        new = store.entry_path(topic).read_bytes()
        if split_frontmatter(old)[1] != split_frontmatter(new)[1]:
            body_changed.append(topic)
        if not has_v11_fields(new) or split_frontmatter(strip_v11_lines(new)) != split_frontmatter(old):
            frontmatter_changed.append(topic)

    old_history: dict[str, dict[str, str]] = {}
    for entry in manifest.files:
        parts = entry.path.split("/")
        if len(parts) == 3 and parts[0] == FLAT_HISTORY_DIRNAME:
            old_history.setdefault(parts[1], {})[parts[2]] = entry.sha256
    history_changed = [
        topic for topic, files in old_history.items()
        if {p.name: sha256_of(p) for p in store.history_versions(topic)} != files
    ]
    checks += [
        MigrationCheck(name="all_legacy_entries_present", ok=not missing, detail="，".join(missing[:10])),
        MigrationCheck(name="body_bytes_identical", ok=not body_changed, detail="，".join(body_changed[:10])),
        MigrationCheck(
            name="frontmatter_only_two_lines_added", ok=not frontmatter_changed,
            detail="，".join(frontmatter_changed[:10]),
        ),
        MigrationCheck(
            name="history_versions_unchanged", ok=not history_changed,
            detail="，".join(history_changed[:10]),
        ),
    ]
    return checks


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def _existing_backups(store_dir: Path, backup_parent: Path | None) -> list[Path]:
    parent = backup_parent or store_dir.parent
    return sorted(p for p in parent.glob(f"{store_dir.name}{BACKUP_SUFFIX}*") if p.is_dir())


def _index_tokens(store: WikiStore, report: MigrationReport) -> None:
    report.root_index_tokens = count_tokens(store.read_index()) if store.index_path.exists() else 0
    report.domain_index_tokens = {
        d: count_tokens(store.read_domain_index(d)) if store.domain_index_path(d).exists() else 0
        for d in store.domains()
    }


def _apply(
    store_dir: Path, *, index_token_limit: int, backup_parent: Path | None = None,
    now: Callable[[], datetime] | None = None,
) -> MigrationReport:
    if not store_dir.is_dir():
        raise MigrationError(f"Wiki_store 目录不存在：{store_dir}")
    store = WikiStore(store_dir, index_token_limit=index_token_limit)
    plan = plan_migration(store_dir)
    report = MigrationReport(store_dir=str(store_dir))
    if plan.unknown_topics:
        report.unknown_topics = plan.unknown_topics
        raise MigrationError(
            "发现映射表之外的词条，迁移中止（未改动任何文件）。请先扩充 LEGACY_TOPIC_DOMAINS："
            + "，".join(plan.unknown_topics)
        )

    if store.registry_path.exists() and not plan.pending:
        # 幂等重跑 / 续跑收尾：不搬移、不改注册表；只补建缺失的索引文件
        report.already_migrated = True
        report.entries_mapped = report.entries_skipped = sum(plan.placed.values())
        report.per_domain = {d: len(store.topic_ids_of_domain(d)) for d in store.domains()}
        missing = []
        if not store.index_path.exists():
            missing.append(store.build_root_index)
        missing += [lambda d=d: store.build_domain_index(d) for d in store.domains() if not store.domain_index_path(d).exists()]
        for build in missing:
            build()
            report.files_written += 1
        _index_tokens(store, report)
        report.checks = validate_migration(store, backup_dir=None)
        report.ok = all(check.ok for check in report.checks)
        return report

    # 预检：全部待搬移词条先在内存里完成改写，格式问题在备份之前暴露
    for topic in plan.legacy_entries:
        rewrite_frontmatter((store_dir / f"{topic}.md").read_bytes(), TOPIC_TO_DOMAIN[topic])

    # 1) 备份：首次迁移新建；续跑复用既有备份并先校验其清单，损坏即中止
    if store.registry_path.exists():
        backups = _existing_backups(store_dir, backup_parent)
        if backups:
            backup_dir = backups[-1]
            problems = verify_backup(backup_dir)
            if problems:
                raise MigrationError(f"既有备份清单校验失败，迁移中止：{'；'.join(problems[:5])}（{backup_dir}）")
        else:
            backup_dir = create_backup(store_dir, backup_parent=backup_parent, now=now)
    else:
        backup_dir = create_backup(store_dir, backup_parent=backup_parent, now=now)
    report.backup_dir = str(backup_dir)

    # 2) 注册表：仅首次写入（续跑与重跑都不覆盖，以免冲掉人工修订）
    if not store.registry_path.exists():
        DEFAULT_REGISTRY.save(store.registry_path)
        report.files_written += 1

    # 3) 搬移词条与历史
    for topic in plan.legacy_entries:
        report.files_written += move_entry(store_dir, topic, TOPIC_TO_DOMAIN[topic])
        report.entries_moved += 1
    for topic in plan.history_to_move:
        report.files_written += move_history(store_dir, topic, TOPIC_TO_DOMAIN[topic])
        report.history_dirs_moved += 1
    flat_history = store_dir / FLAT_HISTORY_DIRNAME
    if flat_history.exists() and not any(flat_history.iterdir()):
        flat_history.rmdir()

    # 4) 重建根索引与各域子索引
    store.build_root_index()
    report.files_written += 1
    for domain in store.domains():
        store.build_domain_index(domain)
        report.files_written += 1
    report.entries_skipped = sum(plan.placed.values())
    report.entries_mapped = report.entries_skipped + report.entries_moved
    report.per_domain = {d: len(store.topic_ids_of_domain(d)) for d in store.domains()}
    _index_tokens(store, report)

    # 5) 校验（对照备份）
    report.checks = validate_migration(store, backup_dir=backup_dir)
    report.ok = all(check.ok for check in report.checks)
    return report


def migrate(
    store_dir: Path, *, apply: bool = False, index_token_limit: int | None = None,
    backup_parent: Path | None = None, now: Callable[[], datetime] | None = None,
) -> MigrationReport:
    """dry-run（缺省）在临时副本上完整演练，真实目录零写入；``apply=True`` 执行迁移。"""
    store_dir = Path(store_dir)
    limit = index_token_limit or get_settings().wiki_index_token_limit
    if apply:
        return _apply(store_dir, index_token_limit=limit, backup_parent=backup_parent, now=now)

    if not store_dir.is_dir():
        raise MigrationError(f"Wiki_store 目录不存在：{store_dir}")
    before = content_fingerprint(store_dir)
    with tempfile.TemporaryDirectory(prefix="evosop-migrate-dryrun-") as tmp:
        rehearsal = Path(tmp) / store_dir.name
        shutil.copytree(store_dir, rehearsal)
        report = _apply(rehearsal, index_token_limit=limit, backup_parent=Path(tmp), now=now)
    after = content_fingerprint(store_dir)
    report.mode = "dry-run"
    report.store_dir = str(store_dir)
    report.backup_dir = None
    report.checks.append(MigrationCheck(
        name="dry_run_zero_write", ok=before == after,
        detail=f"内容指纹 {before[0][:16]}（{before[1]} 个文件）前后{'一致' if before == after else '不一致'}",
    ))
    report.ok = all(check.ok for check in report.checks)
    return report


def rollback(
    store_dir: Path, backup_dir: Path, *, now: Callable[[], datetime] | None = None
) -> Path | None:
    """用备份整目录恢复。先校验清单；当前目录挪到 ``*.pre-rollback-<时间戳>`` 保留，不删除。

    返回被挪开的目录（原目录不存在时为 None）。恢复后内容指纹必须与清单一致。
    """
    store_dir, backup_dir = Path(store_dir), Path(backup_dir)
    problems = verify_backup(backup_dir)
    manifest = load_manifest(backup_dir) if not problems else None
    if manifest is not None and manifest.source != store_dir.name:
        problems.append(f"备份来源目录为 {manifest.source!r}，与 {store_dir.name!r} 不一致")
    if problems:
        raise MigrationError("备份清单校验失败，拒绝回滚：" + "；".join(problems[:5]))
    assert manifest is not None

    aside = None
    if store_dir.exists():
        stamp = (now or datetime.now)().strftime("%Y%m%d-%H%M%S")
        aside = store_dir.with_name(f"{store_dir.name}{ROLLBACK_ASIDE_SUFFIX}{stamp}")
        seq = 0
        while aside.exists():
            seq += 1
            aside = store_dir.with_name(f"{store_dir.name}{ROLLBACK_ASIDE_SUFFIX}{stamp}-{seq}")
        store_dir.rename(aside)
    shutil.copytree(backup_dir, store_dir, ignore=shutil.ignore_patterns(BACKUP_MANIFEST_FILE))
    if content_fingerprint(store_dir) != manifest_fingerprint(manifest):
        raise MigrationError(f"回滚后目录内容与备份清单不一致：{store_dir}")
    return aside


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.ingestion.migrate_v11",
        description="v1.0 平铺 Wiki_store -> v1.1 分层目录迁移（缺省 dry-run，真实目录零写入）",
    )
    parser.add_argument("--apply", action="store_true", help="执行迁移（缺省只在临时副本上演练）")
    parser.add_argument("--rollback", metavar="BACKUP_DIR", help="用指定备份整目录恢复 Wiki_store")
    parser.add_argument("--store-dir", type=Path, default=None, help="Wiki_store 目录（缺省取配置）")
    args = parser.parse_args(argv)
    store_dir = args.store_dir or get_settings().wiki_store_dir
    try:
        if args.rollback:
            aside = rollback(store_dir, args.rollback)
            print(f"[rollback 完成] {store_dir} 已由 {args.rollback} 恢复；回滚前目录保留在 {aside}")
            return 0
        report = migrate(store_dir, apply=args.apply)
    except MigrationError as exc:
        print(f"[migrate_v11 中止] {exc}", file=sys.stderr)
        return 1
    print(report.render())
    if not report.ok and args.apply and report.backup_dir:
        print(f"校验未通过。可用备份回滚：python -m app.ingestion.migrate_v11 --rollback \"{report.backup_dir}\"")
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
