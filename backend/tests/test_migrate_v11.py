"""v1.1：v1.0 平铺 Wiki_store -> 分层目录迁移脚本。

夹具 tests/fixtures/legacy_store/ 是 v1.0 真实库的逐字节快照
（25 词条 + 平铺索引 + 17 份历史备份，文件为 CRLF 字节）。

五条验收断言：
- dry-run 零写入（目录内容指纹前后相同）；
- 备份清单逐文件一致，清单损坏时在改动任何文件之前中止；
- 幂等重跑零 diff（第二次 --apply 报告"跳过 25、写入 0"）；
- 词条正文逐字节一致且 frontmatter 只多两行、历史版本数不变、索引 <= 1000 tokens；
- 回滚演练：用备份恢复后，目录内容哈希与清单一致。
"""

import difflib
import json
import shutil
from pathlib import Path

import pytest

from app.core.tokens import count_tokens
from app.ingestion import migrate_v11 as mig
from app.ingestion.wiki_store import DOMAINS_DIRNAME, INDEX_FILE, WIKI_INDEX_TOKEN_LIMIT, DomainRegistry, WikiStore

EXPECTED_DOMAIN_COUNTS = {
    "logistics": 5, "aftersales": 4, "marketing": 4, "payment": 3,
    "compliance": 4, "account": 2, "open_platform": 3,
}
_V11_KEYS = (b"domain_id", b"tenant_id")


def _backups(store_dir: Path) -> list[str]:
    return sorted(p.name for p in store_dir.parent.iterdir() if p.name.startswith("wiki_store.bak-"))


def _is_v11_line(line: bytes) -> bool:
    return line.split(b":", 1)[0].strip() in _V11_KEYS


def _crash_after(monkeypatch, n_moved: int) -> None:
    """让第 n+1 个词条搬移时进程"被杀"：注册表已写、前 n 个词条已搬、历史尚未搬。"""
    real = mig.move_entry
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > n_moved:
            raise RuntimeError("模拟进程被杀")
        return real(*args, **kwargs)

    monkeypatch.setattr(mig, "move_entry", flaky)
    return real


class TestRewriteFrontmatter:
    # 经 encode 得到 CRLF 字节样本（正文含中文，验证逐字节保真）
    CRLF = (
        "---\r\ntopic_id: t\r\ntitle: T\r\ncategory: C\r\nlast_updated: 2026-01-01\r\n"
        'active_sources:\r\n  - "a"\r\n---\r\n\r\n# T\r\n\r\n## 当前生效规则\r\n正文。\r\n'
    ).encode("utf-8")
    LF = CRLF.replace(b"\r\n", b"\n")

    def test_appends_two_lines_after_category_crlf(self):
        out = mig.rewrite_frontmatter(self.CRLF, "logistics")

        fm, rest = mig.split_frontmatter(out)
        assert fm.splitlines() == [
            b"", b"topic_id: t", b"title: T", b"category: C",
            b"domain_id: logistics", b"tenant_id: default",
            b"last_updated: 2026-01-01", b"active_sources:", b'  - "a"',
        ]
        assert rest == mig.split_frontmatter(self.CRLF)[1]  # 其后字节原样保留
        assert out.count(b"\r\n") == self.CRLF.count(b"\r\n") + 2
        assert out.count(b"\n") == out.count(b"\r\n")  # 不产生混合换行

    def test_lf_files_keep_lf(self):
        out = mig.rewrite_frontmatter(self.LF, "payment")

        assert b"\r" not in out and b"\ndomain_id: payment\ntenant_id: default\n" in out

    def test_idempotent_and_conflicts(self):
        once = mig.rewrite_frontmatter(self.CRLF, "logistics")

        assert mig.rewrite_frontmatter(once, "logistics") == once
        assert mig.strip_v11_lines(once) == self.CRLF and mig.has_v11_fields(once)
        with pytest.raises(mig.MigrationError, match="冲突"):
            mig.rewrite_frontmatter(once, "payment")
        with pytest.raises(mig.MigrationError, match="category"):
            mig.rewrite_frontmatter(b"---\ntopic_id: t\n---\nbody", "logistics")


class TestDryRun:
    def test_dry_run_writes_nothing_and_reports_full_mapping(self, legacy_store):
        before = mig.content_fingerprint(legacy_store)

        report = mig.migrate(legacy_store)

        assert mig.content_fingerprint(legacy_store) == before
        assert report.mode == "dry-run" and report.ok, report.render()
        assert report.unknown_topics == []
        assert report.entries_mapped == 25 and report.entries_moved == 25
        assert report.per_domain == EXPECTED_DOMAIN_COUNTS
        assert 0 < report.root_index_tokens <= WIKI_INDEX_TOKEN_LIMIT
        assert set(report.domain_index_tokens) == set(EXPECTED_DOMAIN_COUNTS)
        assert all(0 < t <= WIKI_INDEX_TOKEN_LIMIT for t in report.domain_index_tokens.values())
        assert report.backup_dir is None  # 演练备份在临时目录
        assert _backups(legacy_store) == [] and not legacy_store.joinpath(DOMAINS_DIRNAME).exists()

    def test_unknown_topic_aborts_before_any_change(self, legacy_store):
        (legacy_store / "sop_unknown_topic.md").write_bytes(
            (legacy_store / "sop_logistics_delay.md").read_bytes()
        )
        before = mig.content_fingerprint(legacy_store)

        with pytest.raises(mig.MigrationError, match="映射表之外") as caught:
            mig.migrate(legacy_store)
        with pytest.raises(mig.MigrationError):
            mig.migrate(legacy_store, apply=True)

        assert "sop_unknown_topic" in str(caught.value)
        assert mig.content_fingerprint(legacy_store) == before
        assert not legacy_store.joinpath(DOMAINS_DIRNAME).exists() and _backups(legacy_store) == []


class TestApply:
    def test_apply_moves_entries_history_and_builds_indexes(self, legacy_store):
        original_fp = mig.content_fingerprint(legacy_store)

        report = mig.migrate(legacy_store, apply=True)

        assert report.ok and report.mode == "apply" and not report.already_migrated, report.render()
        assert report.entries_moved == 25 and report.history_dirs_moved == 12
        assert report.per_domain == EXPECTED_DOMAIN_COUNTS
        store = WikiStore(legacy_store)
        assert store.registry_path.exists()  # 分层布局的唯一事实源
        assert store.domains() == ["logistics", "aftersales", "marketing", "payment",
                                   "compliance", "account", "open_platform"]
        for topic, domain in mig.TOPIC_TO_DOMAIN.items():
            entry = store.read(topic)
            assert entry.domain_id == domain and entry.tenant_id == "default"
            assert store.entry_path(topic) == legacy_store / DOMAINS_DIRNAME / domain / f"{topic}.md"
            assert not (legacy_store / f"{topic}.md").exists()
        # 根目录只剩根索引、域目录与占位文件
        assert sorted(p.name for p in legacy_store.iterdir()) == [".gitkeep", INDEX_FILE, DOMAINS_DIRNAME]
        # 备份与迁移前逐字节一致
        backup = Path(report.backup_dir)
        assert backup.parent == legacy_store.parent and backup.name.startswith("wiki_store.bak-")
        assert mig.manifest_fingerprint(mig.load_manifest(backup)) == original_fp
        assert mig.verify_backup(backup) == []
        assert len(list(backup.glob("*.md"))) == 26 and len(list((backup / ".history").rglob("*.md"))) == 17

    def test_body_bytes_identical_and_frontmatter_only_two_lines(self, legacy_store):
        report = mig.migrate(legacy_store, apply=True)

        checked = 0
        for old_file in sorted(Path(report.backup_dir).glob("*.md")):
            if old_file.name == INDEX_FILE:
                continue
            topic = old_file.stem
            new_file = legacy_store / DOMAINS_DIRNAME / mig.TOPIC_TO_DOMAIN[topic] / f"{topic}.md"
            old, new = old_file.read_bytes(), new_file.read_bytes()

            assert old.split(b"---", 2)[2] == new.split(b"---", 2)[2], topic  # 正文逐字节一致
            old_lines = old.split(b"---", 2)[1].splitlines(keepends=True)
            new_lines = new.split(b"---", 2)[1].splitlines(keepends=True)
            added = [line for line in new_lines if _is_v11_line(line)]
            assert [line for line in new_lines if not _is_v11_line(line)] == old_lines, topic
            assert [line.rstrip(b"\r\n") for line in added] == [
                f"domain_id: {mig.TOPIC_TO_DOMAIN[topic]}".encode(), b"tenant_id: default",
            ]
            assert new.count(b"\r\n") == old.count(b"\r\n") + 2 and new.count(b"\n") == new.count(b"\r\n")
            # Git 相似度 >= 95%：迁移后 git status 应显示为重命名
            assert difflib.SequenceMatcher(None, old, new, autojunk=False).ratio() >= 0.95, topic
            checked += 1

        assert checked == 25

    def test_history_versions_moved_unchanged(self, legacy_store, legacy_store_fixture):
        mig.migrate(legacy_store, apply=True)
        store = WikiStore(legacy_store)
        fixture_history = legacy_store_fixture / ".history"
        topics = sorted(d.name for d in fixture_history.iterdir())

        assert len(topics) == 12
        for topic in topics:
            old_dir = fixture_history / topic
            versions = store.history_versions(topic)
            assert [p.name for p in versions] == sorted(p.name for p in old_dir.glob("*.md")), topic
            assert versions[0].parent == (
                legacy_store / DOMAINS_DIRNAME / mig.TOPIC_TO_DOMAIN[topic] / ".history" / topic
            )
            assert all(p.read_bytes() == (old_dir / p.name).read_bytes() for p in versions)
        assert not (legacy_store / ".history").exists()

    def test_indexes_within_limit(self, legacy_store):
        report = mig.migrate(legacy_store, apply=True)
        store = WikiStore(legacy_store)

        root = store.read_index()
        assert count_tokens(root) == report.root_index_tokens <= WIKI_INDEX_TOKEN_LIMIT
        assert root == store.render_root_index()
        assert "logistics｜物流履约｜" in root and "## 全局红线" in root
        assert "sop_logistics_delay" not in root  # 根索引不含词条
        for domain in store.domains():
            text = store.read_domain_index(domain)
            assert count_tokens(text) == report.domain_index_tokens[domain] <= WIKI_INDEX_TOKEN_LIMIT
        assert "sop_logistics_delay｜" in store.read_domain_index("logistics")
        assert len(store.list_topics()) == 25


class TestBackupIntegrity:
    def test_corrupt_manifest_aborts_before_touching_store(self, legacy_store, monkeypatch):
        before = mig.content_fingerprint(legacy_store)
        real_write = mig._write_manifest

        def tampered(manifest, backup_dir):
            path = real_write(manifest, backup_dir)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["files"][0]["sha256"] = "0" * 64  # 清单被改坏
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return path

        monkeypatch.setattr(mig, "_write_manifest", tampered)

        with pytest.raises(mig.MigrationError, match="备份清单与源目录不一致"):
            mig.migrate(legacy_store, apply=True)

        assert mig.content_fingerprint(legacy_store) == before  # 改动任何文件之前中止
        assert not legacy_store.joinpath(DOMAINS_DIRNAME).exists()

    def test_resume_after_crash_matches_clean_run(self, legacy_store, legacy_store_fixture, monkeypatch):
        clean = legacy_store.parent / "clean" / "wiki_store"
        shutil.copytree(legacy_store_fixture, clean)
        mig.migrate(clean, apply=True)
        clean_fp = mig.content_fingerprint(clean)

        real = _crash_after(monkeypatch, n_moved=5)
        with pytest.raises(RuntimeError, match="模拟进程被杀"):
            mig.migrate(legacy_store, apply=True)
        monkeypatch.setattr(mig, "move_entry", real)
        assert legacy_store.joinpath(DOMAINS_DIRNAME, mig.REGISTRY_FILE).exists()
        assert len(list(legacy_store.glob("sop_*.md"))) == 20  # 5 个已搬、20 个仍在根目录

        report = mig.migrate(legacy_store, apply=True)  # 续跑

        assert report.ok and not report.already_migrated, report.render()
        assert report.entries_moved == 20 and report.entries_skipped == 5
        assert mig.content_fingerprint(legacy_store) == clean_fp  # 与一次跑完逐字节相同
        assert len(_backups(legacy_store)) == 1  # 复用既有备份

    def test_resume_refuses_corrupted_backup(self, legacy_store, monkeypatch):
        real = _crash_after(monkeypatch, n_moved=5)
        with pytest.raises(RuntimeError):
            mig.migrate(legacy_store, apply=True)
        monkeypatch.setattr(mig, "move_entry", real)
        backup = legacy_store.parent / _backups(legacy_store)[0]
        (backup / mig.BACKUP_MANIFEST_FILE).write_text("{ truncated", encoding="utf-8")
        crashed_fp = mig.content_fingerprint(legacy_store)

        with pytest.raises(mig.MigrationError, match="既有备份清单校验失败"):
            mig.migrate(legacy_store, apply=True)

        assert mig.content_fingerprint(legacy_store) == crashed_fp
        assert len(list(legacy_store.glob("sop_*.md"))) == 20


class TestIdempotent:
    def test_second_apply_is_zero_diff(self, legacy_store):
        mig.migrate(legacy_store, apply=True)
        before = mig.content_fingerprint(legacy_store)
        mtimes = {p.relative_to(legacy_store).as_posix(): p.stat().st_mtime_ns
                  for p in legacy_store.rglob("*") if p.is_file()}

        report = mig.migrate(legacy_store, apply=True)

        assert report.ok and report.already_migrated, report.render()
        assert report.entries_skipped == 25 and report.entries_moved == 0 and report.files_written == 0
        assert mig.content_fingerprint(legacy_store) == before
        assert {p.relative_to(legacy_store).as_posix(): p.stat().st_mtime_ns
                for p in legacy_store.rglob("*") if p.is_file()} == mtimes  # 连时间戳都未变
        assert len(_backups(legacy_store)) == 1
        dry = mig.migrate(legacy_store)  # 已迁移目录上的 dry-run 同样零写入
        assert dry.ok and dry.already_migrated and mig.content_fingerprint(legacy_store) == before

    def test_missing_index_is_rebuilt_without_other_writes(self, legacy_store):
        mig.migrate(legacy_store, apply=True)
        target = legacy_store / DOMAINS_DIRNAME / "payment" / "_index.md"
        stale = legacy_store / DOMAINS_DIRNAME / "logistics" / "_index.md"
        stale_text = stale.read_text(encoding="utf-8")
        stale.write_text("# 过期索引\n", encoding="utf-8")
        target.unlink()

        report = mig.migrate(legacy_store, apply=True)

        assert report.ok and report.files_written == 1  # 只补建缺失的那一个
        assert "sop_payment_withdraw｜" in target.read_text(encoding="utf-8")
        assert stale.read_text(encoding="utf-8") == "# 过期索引\n"  # 已存在的索引不重写（零 diff）


class TestRollback:
    def test_rollback_restores_fingerprint_equal_to_manifest(self, legacy_store):
        original_fp = mig.content_fingerprint(legacy_store)
        report = mig.migrate(legacy_store, apply=True)
        backup = Path(report.backup_dir)

        aside = mig.rollback(legacy_store, backup)

        assert mig.content_fingerprint(legacy_store) == original_fp
        assert mig.content_fingerprint(legacy_store) == mig.manifest_fingerprint(mig.load_manifest(backup))
        assert aside is not None and aside.name.startswith("wiki_store.pre-rollback-")
        assert DomainRegistry.load(aside / DOMAINS_DIRNAME / mig.REGISTRY_FILE) == mig.DEFAULT_REGISTRY
        assert not legacy_store.joinpath(DOMAINS_DIRNAME).exists()
        assert not (legacy_store / mig.BACKUP_MANIFEST_FILE).exists()
        # 回滚后是 v1.0 平铺布局：v1.1 的 WikiStore 不再读写它，直接按文件核对
        assert len([p for p in legacy_store.glob("*.md") if p.name != INDEX_FILE]) == 25
        assert len(list((legacy_store / ".history").rglob("*.md"))) == 17

    @pytest.mark.parametrize("damage", ["tampered_sha", "truncated_json", "missing_manifest"])
    def test_rollback_refuses_damaged_manifest(self, legacy_store, damage):
        report = mig.migrate(legacy_store, apply=True)
        backup = Path(report.backup_dir)
        manifest_path = backup / mig.BACKUP_MANIFEST_FILE
        if damage == "tampered_sha":
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["files"][3]["sha256"] = "f" * 64
            manifest_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        elif damage == "truncated_json":
            manifest_path.write_text('{"version": 1, "files": [', encoding="utf-8")
        else:
            manifest_path.unlink()
        migrated_fp = mig.content_fingerprint(legacy_store)

        with pytest.raises(mig.MigrationError, match="拒绝回滚"):
            mig.rollback(legacy_store, backup)

        assert mig.content_fingerprint(legacy_store) == migrated_fp  # 目录未被触碰
        assert [p.name for p in legacy_store.parent.iterdir() if "pre-rollback" in p.name] == []

    def test_rollback_then_reapply_is_equivalent(self, legacy_store):
        mig.migrate(legacy_store, apply=True)
        migrated_fp = mig.content_fingerprint(legacy_store)
        mig.rollback(legacy_store, legacy_store.parent / _backups(legacy_store)[0])

        report = mig.migrate(legacy_store, apply=True)

        assert report.ok and mig.content_fingerprint(legacy_store) == migrated_fp
        assert len(_backups(legacy_store)) == 2


class TestCli:
    def test_dry_run_then_apply_exit_codes(self, legacy_store, capsys):
        assert mig.main(["--store-dir", str(legacy_store)]) == 0
        out = capsys.readouterr().out
        assert "dry-run" in out and "映射 25" in out and "[通过] dry_run_zero_write" in out

        assert mig.main(["--store-dir", str(legacy_store), "--apply"]) == 0
        assert "跳过 0" in capsys.readouterr().out

        assert mig.main(["--store-dir", str(legacy_store), "--apply"]) == 0
        out = capsys.readouterr().out
        assert "跳过 25" in out and "文件写入 0" in out and "[通过]" in out

    def test_unknown_topic_exit_code_1(self, legacy_store, capsys):
        (legacy_store / "sop_unknown_topic.md").write_bytes(b"---\ntopic_id: sop_unknown_topic\n---\nbody\n")

        assert mig.main(["--store-dir", str(legacy_store)]) == 1

        assert "sop_unknown_topic" in capsys.readouterr().err
