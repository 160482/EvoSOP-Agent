"""确定性域预选（v1.1，零 LLM）：Router 加载域子索引之前，先用词面包含度挑出候选域。

特征与得分（技术方案 §3.1）：

- 文本特征 = 汉字字符二元组 ∪ ASCII 词元（小写、长度 >= 2，如 ``api`` / ``429`` / ``app_key``）。
- 域文本 = 域名 + 一句话范围 + 关键词 + 该域子索引全文；本地全部读取参与打分，但不进入提示。
- 得分 = 问题特征被域文本覆盖的比例；并列按 (sort_order, domain_id)；输出 Top-K 且得分 >= 阈值。
  阈值只做近零重叠的短路，不能用来识别越界问题（越界题的域得分并不低，仍由路由 LLM、
  生成器与引用守卫处理）。

停用词只作用于汉字二元组：先从文本中删去停用词再取二元组（删除处不留跨缺口二元组），
ASCII 词元与数字永不过滤。停用词表默认取代码内 :data:`DEFAULT_DOMAIN_STOPWORDS`；
配置 ``DOMAIN_STOPWORDS_FILE`` 指向的文件存在时**完整替换**默认表（一行一个词，支持 ``#`` 注释）——
用替换而非追加，是为了让与新增术语冲突的默认词也能被移除。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Mapping
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.ingestion.wiki_store import DomainRegistry, DomainSpec, WikiStore

logger = logging.getLogger("evosop.domain_router")

# 20 个通用词：几乎出现在每类排障问法里，对区分业务域没有信息量
DEFAULT_DOMAIN_STOPWORDS: tuple[str, ...] = (
    "怎么", "什么", "如何", "请问", "是否", "商家", "买家", "平台", "规则", "处理",
    "可以", "需要", "应该", "情况", "问题", "时候", "这个", "那个", "要求", "规定",
)

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
# 域子索引中的非语义数字：行内日期戳与标题里的词条计数。不剔除的话，"12"、"2026" 这类
# 数字词元会让任何含数字的问题都与全部域"重叠"，近零阈值与 no_domain 兜底都会失效。
_INDEX_NOISE_RE = re.compile(r"更新 \d{4}-\d{2}-\d{2}|，共 \d+ 词条")


# ---------------------------------------------------------------------------
# 停用词表
# ---------------------------------------------------------------------------


class StopwordTable(BaseModel):
    """生效的停用词表及其来源（``default`` = 代码内默认表，否则为文件路径）。"""

    words: frozenset[str]
    source: str

    def describe(self) -> str:
        origin = "代码内默认表" if self.source == "default" else f"文件 {self.source}"
        return f"停用词 {len(self.words)} 个，来源：{origin}"


def parse_stopwords_file(text: str) -> tuple[str, ...]:
    """解析停用词文件：一行一个词，``#`` 之后为注释，去重并保持首次出现顺序。"""
    words: list[str] = []
    for raw_line in text.splitlines():
        word = raw_line.split("#", 1)[0].strip()
        if word and word not in words:
            words.append(word)
    return tuple(words)


@lru_cache(maxsize=64)
def _stopword_pattern(words: tuple[str, ...]) -> re.Pattern[str] | None:
    """停用词交替正则；长词在前，避免短词先匹配把长词截断。"""
    if not words:
        return None
    ordered = sorted(words, key=lambda w: (-len(w), w))
    return re.compile("|".join(re.escape(w) for w in ordered))


def _stat_key(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


_stopword_cache: dict[tuple, StopwordTable] = {}


def load_stopwords(settings: Settings | None = None) -> StopwordTable:
    """加载生效的停用词表（按文件身份缓存）。

    ``DOMAIN_STOPWORDS_FILE`` 为空或指向的文件不存在时用默认表（文件缺失会打告警）；
    文件存在即完整替换默认表；文件解析后为空视为配置错误。
    """
    settings = settings or get_settings()
    raw = (settings.domain_stopwords_file or "").strip()
    path = Path(raw) if raw else None
    key = ("default",) if path is None else ("file", str(path), _stat_key(path))
    table = _stopword_cache.get(key)
    if table is None:
        if path is None:
            table = StopwordTable(words=frozenset(DEFAULT_DOMAIN_STOPWORDS), source="default")
        elif key[2] is None:
            logger.warning("DOMAIN_STOPWORDS_FILE 指向的文件不存在，改用默认表：%s", path)
            table = StopwordTable(words=frozenset(DEFAULT_DOMAIN_STOPWORDS), source="default")
        else:
            words = parse_stopwords_file(path.read_text(encoding="utf-8-sig"))
            if not words:
                raise ValueError(f"停用词文件没有任何词条：{path}")
            table = StopwordTable(words=frozenset(words), source=str(path))
        _stopword_cache[key] = table
        logger.info("域预选停用词表：%s", table.describe())
    return table


# ---------------------------------------------------------------------------
# 特征与打分
# ---------------------------------------------------------------------------


def extract_features(text: str, stopwords: Collection[str] = ()) -> frozenset[str]:
    """词面特征：汉字字符二元组（剔除停用词）∪ ASCII 词元（不受停用词影响）。"""
    pattern = _stopword_pattern(tuple(stopwords))
    cjk_text = pattern.sub(" ", text) if pattern is not None else text
    bigrams = {
        run[i:i + 2]
        for run in _CJK_RUN_RE.findall(cjk_text)
        for i in range(len(run) - 1)
    }
    return frozenset(_ASCII_TOKEN_RE.findall(text.lower())) | bigrams


def domain_text(spec: DomainSpec, index_text: str) -> str:
    """参与打分的域文本：名称、范围、关键词，加上该域子索引全文（剔除日期戳与词条计数）。"""
    return " ".join([spec.name, spec.scope, *spec.keywords, _INDEX_NOISE_RE.sub("", index_text)])


class DomainScore(BaseModel):
    domain_id: str
    score: float  # 问题特征被域文本覆盖的比例
    sort_order: int


def preselect_domains(
    question: str,
    domain_texts: Mapping[str, str],
    registry: DomainRegistry,
    *,
    top_k: int = 2,
    threshold: float = 0.01,
    stopwords: Collection[str] = (),
) -> list[DomainScore]:
    """纯函数：按覆盖比例给各域打分，返回 Top-K（得分 >= threshold），并列按 (sort_order, domain_id)。"""
    features = extract_features(question, stopwords)
    if not features:
        return []
    scored: list[DomainScore] = []
    for spec in registry.ordered:
        overlap = len(features & extract_features(domain_texts.get(spec.domain_id, ""), stopwords))
        score = overlap / len(features)
        if score >= threshold:
            scored.append(DomainScore(domain_id=spec.domain_id, score=score, sort_order=spec.sort_order))
    scored.sort(key=lambda item: (-item.score, item.sort_order, item.domain_id))
    return scored[:top_k]


class DomainRouter:
    """绑定配置与 WikiStore 的预选入口；域注册表不存在（知识库未初始化）时恒返回空列表。"""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def preselect(
        self, question: str, store: WikiStore, *, top_k: int | None = None
    ) -> list[DomainScore]:
        try:
            registry = store.registry()
        except FileNotFoundError:
            return []
        texts: dict[str, str] = {}
        for spec in registry.ordered:
            index_path = store.domain_index_path(spec.domain_id)
            index_text = index_path.read_text(encoding="utf-8") if index_path.exists() else ""
            texts[spec.domain_id] = domain_text(spec, index_text)
        return preselect_domains(
            question, texts, registry,
            top_k=top_k or self.settings.domain_top_k,
            threshold=self.settings.domain_match_threshold,
            stopwords=load_stopwords(self.settings).words,
        )
