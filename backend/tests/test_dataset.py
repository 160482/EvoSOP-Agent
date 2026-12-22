"""数据集文件级校验（独立于生成器逻辑，防回归）。

校验 backend/data/raw_docs/ 下的产物：
- 25 篇 SOP：frontmatter 元数据合法、doc_id 唯一；
- 10 篇公告：frontmatter 标注 supersedes、渲染正文逐字包含被废止条款原文；
- 30 份工单：JSON 结构完整、对话 ≥6 轮、噪音标注 ≥2 轮、关联文档存在；
- supersede_manifest.json：≥10 组覆写关系且字段完整。

若数据集尚未生成，请先运行：cd backend && python evals/generate_dataset.py
"""

import json
import re
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw_docs"
SOP_DIR = DATA_DIR / "sop"
NOTICE_DIR = DATA_DIR / "notices"
TICKET_DIR = DATA_DIR / "tickets"
MANIFEST = DATA_DIR / "supersede_manifest.json"

FM_KEY_RE = re.compile(r"^([a-z_]+):\s*(.*)$", re.MULTILINE)
CLAUSE_RE = re.compile(r"^###\s*([\d.]+)\s+(.+)$", re.MULTILINE)

pytestmark = pytest.mark.skipif(
    not DATA_DIR.exists() or not any(DATA_DIR.iterdir()),
    reason="数据集未生成：请先运行 cd backend && python evals/generate_dataset.py",
)


def _parse_frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---"), "缺少 YAML frontmatter"
    block = text.split("---", 2)[1]
    return dict(FM_KEY_RE.findall(block))


def _supersedes_of(text: str) -> list[tuple[str, str]]:
    """从公告 frontmatter 解析 supersedes 列表（格式: - "sop_id#clause"）。"""
    block = text.split("---", 2)[1]
    return re.findall(r'"([a-z_0-9]+)#([\d.]+)"', block)


class TestSopFiles:
    def test_count_25(self):
        files = sorted(SOP_DIR.glob("*.md"))
        assert len(files) >= 25, f"SOP 文件不足 25：{len(files)}"

    def test_frontmatter_valid_and_unique_ids(self):
        ids = set()
        for path in SOP_DIR.glob("*.md"):
            fm = _parse_frontmatter(path.read_text(encoding="utf-8"))
            assert fm.get("doc_type") == "sop", path.name
            assert fm.get("doc_id") == path.stem, path.name
            assert fm.get("title") and fm.get("category"), path.name
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", fm.get("effective_date", "")), path.name
            assert fm["doc_id"] not in ids, f"doc_id 重复: {fm['doc_id']}"
            ids.add(fm["doc_id"])


class TestNoticeFiles:
    def test_count_10(self):
        files = sorted(NOTICE_DIR.glob("*.md"))
        assert len(files) >= 10, f"公告文件不足 10：{len(files)}"

    def test_supersedes_reference_existing_sop_with_verbatim_clause(self):
        total_pairs = 0
        for path in NOTICE_DIR.glob("*.md"):
            text = path.read_text(encoding="utf-8")
            fm = _parse_frontmatter(text)
            assert fm.get("doc_type") == "notice", path.name
            assert fm.get("effective_date"), path.name
            supersedes = _supersedes_of(text)
            assert supersedes, f"{path.name} 未标注 supersedes"
            for sop_id, clause in supersedes:
                total_pairs += 1
                sop_path = SOP_DIR / f"{sop_id}.md"
                assert sop_path.exists(), f"{path.name} 引用不存在的 SOP: {sop_id}"
                sop_text = sop_path.read_text(encoding="utf-8")
                clause_texts = {no: t for no, t in CLAUSE_RE.findall(sop_text)}
                assert clause in clause_texts, f"{path.name} 引用的条款 {sop_id}#{clause} 不存在"
                # 渲染正文必须逐字包含被废止/修改条款原文（供冲突评测召回对齐）
                assert clause_texts[clause] in text, f"{path.name} 未逐字引用 {sop_id}#{clause} 原文"
        assert total_pairs >= 10, f"覆写关系不足 10 组：{total_pairs}"


class TestTickets:
    def test_count_30(self):
        files = sorted(TICKET_DIR.glob("*.json"))
        assert len(files) >= 30, f"工单文件不足 30：{len(files)}"

    def test_ticket_schema_and_noise(self):
        all_doc_ids = {p.stem for p in SOP_DIR.glob("*.md")} | {p.stem for p in NOTICE_DIR.glob("*.md")}
        for path in TICKET_DIR.glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["doc_type"] == "ticket", path.name
            assert data["doc_id"] == path.stem, path.name
            assert data["title"] and data["category"] and data["summary"], path.name
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", data["created_at"]), path.name
            dialog = data["dialog"]
            assert len(dialog) >= 6, f"{path.name} 对话轮数不足 6：{len(dialog)}"
            assert sum(1 for turn in dialog if turn.get("noise")) >= 2, f"{path.name} 噪音轮数不足 2"
            for i, turn in enumerate(dialog, start=1):
                assert turn["turn"] == i and turn["speaker"] in ("merchant", "agent"), path.name
                assert turn["text"], f"{path.name} 第 {i} 轮文本为空"
            resolution = data["resolution"]
            assert resolution["root_cause"] and resolution["action"], path.name
            for doc_id in resolution["related_docs"]:
                assert doc_id in all_doc_ids, f"{path.name} 关联文档不存在：{doc_id}"


class TestSupersedeManifest:
    def test_manifest_pairs(self):
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert len(data) >= 10, f"覆写标注不足 10 组：{len(data)}"
        pair_ids = set()
        for pair in data:
            for key in ("pair_id", "notice_id", "sop_id", "clause_no", "action",
                        "old_clause_text", "new_rule_summary"):
                assert pair.get(key), f"标注缺少字段 {key}：{pair.get('pair_id')}"
            assert pair["action"] in ("abolish", "modify"), pair["pair_id"]
            assert pair["old_clause_text"], pair["pair_id"]
            pair_ids.add(pair["pair_id"])
        assert len(pair_ids) == len(data), "pair_id 重复"
