"""统一 Token 计数工具（tiktoken cl100k_base）。

- 词表缓存固定到 backend/data/derived/tiktoken_cache（离线可用，避免运行时联网下载）；
- 无缓存且无法下载时降级为近似计数（约 1.5 字符/token），保证功能不阻塞。
"""

from __future__ import annotations

import os

from app.core.config import BACKEND_DIR

os.environ.setdefault(
    "TIKTOKEN_CACHE_DIR", str(BACKEND_DIR / "data" / "derived" / "tiktoken_cache")
)

import tiktoken  # noqa: E402  （需在环境变量设置后导入）

try:
    _ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # noqa: BLE001 —— 离线且无词表缓存
    _ENCODER = None


def count_tokens(text: str) -> int:
    """统计文本 Token 数（cl100k_base 编码；降级时近似 1.5 字符/Token）。"""
    if _ENCODER is not None:
        return len(_ENCODER.encode(text))
    return max(1, int(len(text) / 1.5))
