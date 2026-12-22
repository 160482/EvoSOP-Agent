"""POST /api/docs/upload —— 新文档接入接口。

链路（对应 技术方案 §2 摄入管道双轨）：

1. 校验上传文档 frontmatter 元数据（doc_id / doc_type / effective_date / title）；
2. 按类型落盘到 ``data/raw_docs/{sop|notices|tickets}/``（以 doc_id 命名，重复上传覆盖）；
3. 轨 B：调用 WikiCompiler 同步编译（CREATE / UPDATE / SUPERSEDE，含词条留档与索引刷新）；
4. 轨 A：全量重建检索索引（切片 -> Embedding -> Qdrant + BM25 落盘；hash provider
   秒级完成，api provider 视网络耗时；请求体 ``reindex=false`` 可跳过）。

测试注入：get_settings / get_compiler 均为模块级访问器，可被 monkeypatch 替换。
"""

from __future__ import annotations

import re
from functools import lru_cache

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.api.schemas import UploadResult
from app.core.config import get_settings
from app.core.llm import build_llm_client
from app.ingestion.wiki_compiler import (
    CompileReport,
    WikiCompiler,
    _parse_doc_frontmatter,
)
from app.ingestion.wiki_store import WikiStore
from app.retrieval.ingest import build_index

router = APIRouter(prefix="/api/docs", tags=["docs"])

_TYPE_DIR = {"sop": "sop", "notice": "notices", "ticket": "tickets"}
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


@lru_cache
def _cached_compiler() -> WikiCompiler:
    settings = get_settings()
    store = WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)
    return WikiCompiler(store, build_llm_client())


def get_compiler() -> WikiCompiler:
    return _cached_compiler()


@router.post("/upload")
async def upload_doc(
    file: UploadFile = File(...),
    reindex: bool = Form(True),
) -> UploadResult:
    """接入一份新文档：元数据校验 -> 落盘 -> Wiki 编译 -> （可选）检索索引重建。"""
    settings = get_settings()
    raw = (await file.read()).decode("utf-8", errors="strict")
    if not raw.startswith("---"):
        raise HTTPException(status_code=400, detail="文档缺少 YAML frontmatter，无法解析元数据")

    fm, _supersedes, _body = _parse_doc_frontmatter(raw)
    doc_id = fm.get("doc_id", "")
    doc_type = fm.get("doc_type", "")
    missing = [k for k in ("doc_id", "doc_type", "effective_date", "title") if not fm.get(k)]
    if missing:
        raise HTTPException(status_code=400, detail=f"frontmatter 缺少必填字段：{missing}")
    if doc_type not in _TYPE_DIR:
        raise HTTPException(status_code=400, detail=f"不支持的 doc_type：{doc_type}（允许 {_TYPE_DIR}）")
    if not _DOC_ID_RE.match(doc_id):
        raise HTTPException(status_code=400, detail=f"doc_id 含非法字符：{doc_id!r}")

    suffix = ".json" if doc_type == "ticket" else ".md"
    dest = settings.raw_docs_dir / _TYPE_DIR[doc_type] / f"{doc_id}{suffix}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(raw, encoding="utf-8")

    compiler = get_compiler()
    try:
        compile_report = await compiler.compile_document(dest)
    except Exception as exc:  # noqa: BLE001 —— 编译异常转为 failed 报告返回
        compile_report = CompileReport(
            doc_id=doc_id, doc_type=doc_type,
            topic_id=doc_id.rsplit("_v", 1)[0] if doc_type == "sop" else "",
            action="failed", ok=False, error=str(exc),
        )

    reindex_summary = (
        await build_index(
            raw_docs_dir=settings.raw_docs_dir,
            qdrant_path=settings.qdrant_db_dir,
            chunks_path=settings.data_dir / "derived" / "chunks.jsonl",
        )
        if reindex
        else None
    )
    return UploadResult(
        doc_id=doc_id, doc_type=doc_type, saved_path=str(dest),
        compile_action=compile_report.action,
        domain_id=compile_report.domain_id,
        folded_revisions=compile_report.folded_revisions,
        index_tokens=compile_report.index_tokens,
        reindex=reindex_summary,
    )
