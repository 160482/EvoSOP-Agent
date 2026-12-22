"""EvoSOP-Agent FastAPI 入口。

导入本模块即触发必填配置校验：缺失关键 API Key 时快速失败，
避免服务在缺少凭据的状态下"半可用"运行。
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, docs, feedback, wiki
from app.api.wiki import chunks_router
from app.core.config import get_settings
from app.core.observability import init_observability
from app.retrieval.domain_router import load_stopwords

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化可观测性（Langfuse 或 JSONL 降级）并打印域预选停用词表来源。"""
    mode = init_observability()
    print(f"[observability] mode={mode}, langfuse_host={settings.langfuse_host}")
    print(f"[domain_router] {load_stopwords(settings).describe()}")
    yield


app = FastAPI(
    title="EvoSOP-Agent",
    description="基于动态 Wiki 编译与分层上下文治理的自进化企业规则排障工作台",
    version="0.1.0",
    lifespan=lifespan,
)

# 透明调试工作台（Next.js 前端）跨域访问；演示期放开来源限制
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(wiki.router)
app.include_router(chunks_router)
app.include_router(feedback.router)
app.include_router(docs.router)


@app.get("/")
async def root() -> dict:
    """服务信息入口。"""
    return {
        "service": "evosop-agent",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
        "api": {
            "chat_stream_sse": "POST /api/chat/stream",
            "wiki": "GET /api/wiki, GET /api/wiki/{topic_id}",
            "feedback": "POST /api/feedback",
            "docs_upload": "POST /api/docs/upload",
        },
    }


@app.get("/health")
async def health() -> dict:
    """健康检查探针（验收接口）。"""
    return {
        "status": "ok",
        "service": "evosop-agent",
        "version": "0.1.0",
        "llm_model": settings.llm_model,
        "observability_mode": settings.observability_mode,
    }
