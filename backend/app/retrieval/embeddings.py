"""Embedding 客户端抽象。

- OpenAICompatibleEmbedder：真实 API（默认，OpenAI 兼容 /embeddings 协议，如 SiliconFlow BAAI/bge-m3）；
- CharNgramHashEmbedder：本地确定性嵌入（占位密钥 / 离线 / 单测），字符 n-gram + 分词哈希到固定维度，
  具备词面重叠语义，保证检索流水线在无外部依赖时可复现运行。
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Protocol

import httpx
import jieba

from app.core.config import Settings
from app.core.http_safe import LoopSafeHttp

jieba.setLogLevel(60)  # 关闭 jieba 初始化日志

HASH_DIM = 256


class BaseEmbedder(Protocol):
    """向量编码器接口：批量化、异步优先。"""

    dim: int
    provider: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class CharNgramHashEmbedder:
    """确定性哈希嵌入：字符 2-gram（权重 0.5）+ jieba 词（权重 1.0）→ L2 归一化。"""

    provider = "hash"

    def __init__(self, dim: int = HASH_DIM):
        self.dim = dim

    @staticmethod
    def _bucket(feature: str) -> int:
        return int.from_bytes(hashlib.md5(feature.encode("utf-8")).digest()[:4], "big") % HASH_DIM

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        clean = "".join(text.split())
        for i in range(len(clean) - 1):
            vec[self._bucket(clean[i:i + 2])] += 0.5
        for token in tokenize_for_bm25(clean):
            if token not in _BM25_STOPWORDS:
                vec[self._bucket(f"w:{token}")] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


class OpenAICompatibleEmbedder:
    """OpenAI 兼容 /embeddings 客户端（异步、批量、带重试）。"""

    provider = "api"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.api_key = settings.effective_embedding_api_key
        self.base_url = settings.embedding_base_url.rstrip("/")
        self.model = settings.embedding_model
        self.batch_size = settings.embedding_batch_size
        self.dim = 0  # 首次请求后确定
        self._http = LoopSafeHttp(
            lambda: httpx.AsyncClient(
                headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30.0,
            ),
            injected=client,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            out.extend(await self._embed_batch(batch))
        return out

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = await self._http.get().post(
                    f"{self.base_url}/embeddings",
                    json={"model": self.model, "input": batch},
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                if self.dim == 0:
                    self.dim = len(data[0]["embedding"])
                return [item["embedding"] for item in data]
            except Exception as exc:  # noqa: BLE001 —— 网络类错误统一退避重试
                last_err = exc
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Embedding API 调用失败（已重试 3 次）：{last_err}")


def build_embedder(settings: Settings, provider: str | None = None,
                   client: httpx.AsyncClient | None = None) -> BaseEmbedder:
    chosen = provider or settings.embedding_provider
    if chosen == "hash":
        return CharNgramHashEmbedder()
    if chosen == "api":
        return OpenAICompatibleEmbedder(settings, client=client)
    raise ValueError(f"未知 embedding provider：{chosen}")


# ---- 与 BM25 共享的中文分词与停用词（避免循环依赖放在此处导出） ----
_BM25_STOPWORDS = {
    "的", "了", "是", "在", "我", "有", "和", "就", "不", "都", "一", "也", "很",
    "到", "要", "会", "着", "没", "看", "好", "这", "那", "你", "他", "她", "它",
    "吗", "呢", "吧", "啊", "嗯", "哦", "还", "能", "怎么", "什么", "请问", "你们",
    "我们", "自己", "一个", "一下", "可以", "还是", "但是", "因为", "所以", "如果",
    "，", "。", "？", "！", "：", "；", "、", "（", "）", "“", "”",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """BM25 中文分词：jieba 切分 + 停用词/标点过滤 + 归一化小写。"""
    return [
        tok.lower() for tok in jieba.lcut(text)
        if tok.strip() and tok not in _BM25_STOPWORDS
    ]
