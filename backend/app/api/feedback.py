"""POST /api/feedback —— 工单排障闭环沉淀接口（Worker 的 HTTP 门面）。"""

from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter

from app.core.config import get_settings
from app.feedback.worker import FeedbackReport, FeedbackSubmission, FeedbackWorker
from app.ingestion.wiki_store import WikiStore

router = APIRouter(prefix="/api/feedback", tags=["feedback"])


@lru_cache
def _cached_worker() -> FeedbackWorker:
    settings = get_settings()
    store = WikiStore(settings.wiki_store_dir, index_token_limit=settings.wiki_index_token_limit)
    return FeedbackWorker(store=store)


def get_worker() -> FeedbackWorker:
    return _cached_worker()


@router.post("")
async def submit_feedback(sub: FeedbackSubmission) -> FeedbackReport:
    """接收用户确认解决的会话轨迹与补充备注，提炼判例并合并写入 Wiki。

    处理为串行安全（worker 内部写锁）；提炼失败/无法定位词条返回 ok=false 的
    报告而非 5xx，便于前端展示原因。
    """
    return await get_worker().process(sub)
