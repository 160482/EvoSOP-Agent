"""工单排障闭环反哺 Worker（Self-Evolving Loop）。

数据流（对应 技术方案 §2 闭环自进化管道）：

1. 用户在会话中确认"已解决并沉淀" -> 提交 FeedbackSubmission
   （问题 + 最终回复 + 会话轨迹 + 补充备注，可显式指定目标词条）；
2. Worker 定位目标主题词条（显式指定优先，否则轻量 LLM 从 Wiki_Index.md 选择）；
3. 轻量 LLM（fast_model）提炼结构化判例 ``触发条件：… -> 根因：… -> 处置：…``，
   结合词条既有判例做相似去重（duplicate）；
4. 确定性合并写入词条 ``## 实战判例`` 章节（WikiStore.append_case：自动备份
   .history/、刷新词条日期与全局索引），供后续问答经 read_wiki 温层直接命中。

失败降级原则：单次闭环处理失败返回 ok=False 的 FeedbackReport，绝不拖垮 Worker；
LLM 不可用/无法定位词条/提炼为空一律 skip 落盘，不写入任何猜测内容。

v1.1：主题定位为"域预选 Top-3 + 单次 LLM"，提示里只放根索引与已选域的子索引；LLM 返回为空或
给出已选域之外的词条时，用其余域的子索引重试一次；仍无法定位则跳过。域注册表不存在
（知识库未初始化）时预选为空、无可加载子索引，跳过定位（不写入猜测内容）。
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.llm import LLMClient, build_llm_client
from app.core.observability import observe
from app.ingestion.wiki_store import WikiStore
from app.retrieval.domain_router import DomainRouter

# 离线任务放宽到 Top-3 域（在线 Router 只加载 Top-2）
FEEDBACK_DOMAIN_TOP_K = 3

_TOPIC_SELECT_PROMPT = """你是知识库路由器。根据排障闭环的问题与最终结论，从已加载的域子索引中
选出该实战经验应沉淀到的主题词条。

输出一个 JSON 对象：
{"topic_id": "目标词条 topic_id", "reason": "一句话理由"}

要求：
- <wiki_index> 是根索引（域路由表与全局红线，不含词条）；
- <domain_indexes> 是本轮已加载的域子索引，topic_id 必须严格取自其中列出的条目；
- 已加载的子索引中确无相关主题时返回空字符串。
只输出 JSON 对象。"""

_CASE_EXTRACT_PROMPT = """你是企业排障经验提炼器。输入是一次已确认解决的排障闭环
（会话轨迹 + 最终回复 + 用户补充备注）与目标词条的既有判例，请提炼一条可复用的实战判例。

输出一个 JSON 对象：
{"case": "触发条件：xxx -> 根因：xxx -> 处置：xxx", "duplicate": false, "note": "一句话说明"}

要求：
- case 必须是单行文本，三段用 " -> " 连接，精炼（120 字内）、可复用、简体中文；
- 只依据轨迹、回复与备注中的信息提炼，不得虚构知识库之外的规则；
- 若与既有判例高度相似（同一问题同一处置），duplicate=true 且 case 原样返回最相似条目；
- 轨迹信息不足以提炼时，case 留空并在 note 说明缺什么。
只输出 JSON 对象。"""


class FeedbackSubmission(BaseModel):
    """一次排障闭环沉淀提交（/api/feedback 将转发此模型）。"""

    question: str  # 原始用户问题
    answer: str = ""  # Agent 最终回复
    messages: list[dict[str, str]] = Field(default_factory=list)  # 会话轨迹（role/content）
    note: str = ""  # 用户补充备注（处置结果、真实根因等）
    topic_id: str | None = None  # 显式指定目标词条；为空则由 LLM 从目录定位


class FeedbackReport(BaseModel):
    """一次闭环处理的报告。"""

    ok: bool
    topic_id: str = ""
    action: Literal["appended", "duplicate", "skipped"] = "skipped"
    case_text: str = ""
    reason: str = ""


class TopicChoice(BaseModel):
    topic_id: str = ""
    reason: str = ""


class CaseDraft(BaseModel):
    case: str = ""
    duplicate: bool = False
    note: str = ""


def get_domain_router() -> DomainRouter:
    """域预选器（确定性、零 LLM；测试可替换）。"""
    return DomainRouter(get_settings())


def _trajectory_digest(sub: FeedbackSubmission, *, max_msgs: int = 12, max_chars: int = 300) -> str:
    """会话轨迹一行化摘要（每条截断，防止超长轨迹撑爆提炼上下文）。"""
    lines = []
    for m in sub.messages[-max_msgs:]:
        role = m.get("role", "?")
        content = str(m.get("content", ""))[:max_chars]
        if content:
            lines.append(f"[{role}] {content}")
    digest = "\n".join(lines) or "（无轨迹）"
    return digest


def _norm_case(text: str) -> str:
    """判例规范化：去空白，供确定性包含去重。"""
    return "".join(text.split())


class FeedbackWorker:
    """asyncio.Queue 串行消费：提炼判例 -> 合并写入 ## 实战判例。"""

    def __init__(
        self,
        store: WikiStore | None = None,
        llm: LLMClient | Any = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.store = store or WikiStore(
            self.settings.wiki_store_dir,
            index_token_limit=self.settings.wiki_index_token_limit,
        )
        self.llm = llm if llm is not None else build_llm_client()
        self.queue: asyncio.Queue[FeedbackSubmission] = asyncio.Queue()
        self.results: list[FeedbackReport] = []
        self._task: asyncio.Task | None = None
        self._write_lock = asyncio.Lock()  # 并发请求下串行化"读-判重-写"，防丢失更新

    # ---- LLM 环节 ----

    def _load_domain_indexes(self, domains: list[str]) -> list[tuple[str, str]]:
        """读取一批域的子索引（尚未生成的域跳过）。"""
        loaded: list[tuple[str, str]] = []
        for domain in domains:
            try:
                loaded.append((domain, self.store.read_domain_index(domain)))
            except FileNotFoundError:
                continue
        return loaded

    @staticmethod
    def _select_messages(
        root_index: str, domain_indexes: list[tuple[str, str]], sub: FeedbackSubmission
    ) -> list[dict]:
        blocks = "".join(
            f'<domain_index domain_id="{domain}">\n{text}\n</domain_index>\n'
            for domain, text in domain_indexes
        )
        user = (
            f"<wiki_index>\n{root_index}\n</wiki_index>\n\n"
            + (f"<domain_indexes>\n{blocks}</domain_indexes>\n\n" if blocks else "（本轮未加载任何域子索引）\n\n")
            + f"【问题】{sub.question}\n【最终回复摘要】{sub.answer[:400]}\n"
            f"【补充备注】{sub.note[:200]}"
        )
        return [
            {"role": "system", "content": _TOPIC_SELECT_PROMPT},
            {"role": "user", "content": user},
        ]

    @observe(name="feedback.select_topic")
    async def _select_topic(self, sub: FeedbackSubmission) -> TopicChoice:
        """主题定位：域预选 Top-3 + 单次 LLM；为空（含给出域外词条）时用其余域子索引重试一次。"""
        text = f"{sub.question}\n{sub.answer[:300]}"
        first = [item.domain_id for item in get_domain_router().preselect(
            text, self.store, top_k=FEEDBACK_DOMAIN_TOP_K
        )]
        batches = [first, [d for d in self.store.domains() if d not in first]]
        root_index = self.store.read_index() if self.store.index_path.exists() else self.store.render_root_index()
        last_reason = ""
        for domains in batches:
            indexes = self._load_domain_indexes(domains)
            if not indexes:
                continue  # 没有可加载的子索引：不浪费 LLM 调用
            valid = {topic for domain, _ in indexes for topic in self.store.topic_ids_of_domain(domain)}
            data = await self.llm.chat_json(
                self._select_messages(root_index, indexes, sub),
                model=self.llm.fast_model if hasattr(self.llm, "fast_model") else None,
                max_tokens=1024,
            )
            choice = TopicChoice.model_validate(data)
            topic_id = choice.topic_id.strip()
            if topic_id in valid:
                return TopicChoice(topic_id=topic_id, reason=choice.reason)
            last_reason = choice.reason
        return TopicChoice(topic_id="", reason=last_reason or "域子索引中无相关主题")

    @observe(name="feedback.extract_case")
    async def _extract_case(self, sub: FeedbackSubmission, topic_id: str) -> CaseDraft:
        entry = self.store.read(topic_id)
        existing = "\n".join(f"- {c}" for c in entry.cases) or "（暂无判例）"
        user = (
            f"【会话轨迹】\n{_trajectory_digest(sub)}\n\n"
            f"【最终回复】{sub.answer[:800]}\n"
            f"【用户补充备注】{sub.note[:400]}\n\n"
            f"【目标词条《{entry.title}》既有判例】\n{existing}"
        )
        data = await self.llm.chat_json(
            [
                {"role": "system", "content": _CASE_EXTRACT_PROMPT},
                {"role": "user", "content": user},
            ],
            model=self.llm.fast_model if hasattr(self.llm, "fast_model") else None,
            max_tokens=2048,
        )
        return CaseDraft.model_validate(data)

    # ---- 单次闭环处理 ----

    @observe(name="feedback.process")
    async def process(self, sub: FeedbackSubmission) -> FeedbackReport:
        """处理一次排障闭环：定位词条 -> 提炼判例 -> 去重 -> 合并写入。"""
        async with self._write_lock:
            return await self._process_locked(sub)

    async def _process_locked(self, sub: FeedbackSubmission) -> FeedbackReport:
        today = datetime.now().strftime("%Y-%m-%d")

        # 1) 定位目标词条
        if sub.topic_id:
            topic_id = sub.topic_id
            if not self.store.exists(topic_id):
                return FeedbackReport(ok=False, action="skipped", reason=f"指定的词条不存在：{topic_id}")
        else:
            try:
                choice = await self._select_topic(sub)
            except Exception as exc:  # noqa: BLE001 —— 定位失败不写入猜测内容
                return FeedbackReport(ok=False, action="skipped", reason=f"主题定位失败：{exc}")
            topic_id = choice.topic_id.strip()
            if not topic_id or not self.store.exists(topic_id):
                return FeedbackReport(
                    ok=False, action="skipped",
                    reason=f"无法从目录定位目标词条（LLM 返回 {topic_id!r}），已跳过写入",
                )

        # 2) 提炼判例（LLM 失败 -> skip）
        try:
            draft = await self._extract_case(sub, topic_id)
        except Exception as exc:  # noqa: BLE001
            return FeedbackReport(ok=False, topic_id=topic_id, action="skipped", reason=f"判例提炼失败：{exc}")
        case_text = draft.case.strip()
        if not case_text:
            return FeedbackReport(
                ok=False, topic_id=topic_id, action="skipped",
                reason=f"提炼结果为空（{draft.note or '信息不足'}），已跳过写入",
            )

        # 3) 去重：LLM 相似判定 + 确定性包含兜底
        entry = self.store.read(topic_id)
        if draft.duplicate or any(
            _norm_case(case_text) in _norm_case(c) or _norm_case(c) in _norm_case(case_text)
            for c in entry.cases
        ):
            return FeedbackReport(
                ok=True, topic_id=topic_id, action="duplicate",
                case_text=case_text, reason="与既有判例高度相似，未重复写入",
            )

        # 4) 确定性合并写入（自动 .history/ 备份 + 刷新索引：分层布局只重建所在域子索引）
        self.store.append_case(topic_id, case_text, case_date=today)
        report = self.store.index_after_write(topic_id)
        return FeedbackReport(
            ok=True, topic_id=topic_id, action="appended", case_text=case_text,
            reason=f"判例已合并写入 ## 实战判例（词条日期推进至 {today}，索引 {report.tokens} tokens）",
        )

    # ---- asyncio.Queue Worker（与 WikiCompilerWorker 同构） ----

    def submit(self, sub: FeedbackSubmission) -> None:
        """入队一次闭环沉淀（立即返回，由后台 Worker 串行处理）。"""
        self.queue.put_nowait(sub)

    async def run(self) -> None:
        while True:
            sub = await self.queue.get()
            try:
                report = await self.process(sub)
            except Exception as exc:  # noqa: BLE001 —— 单任务失败不拖垮 Worker
                report = FeedbackReport(ok=False, action="skipped", reason=repr(exc))
            self.results.append(report)
            self.queue.task_done()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.run())

    async def wait_idle(self) -> None:
        await self.queue.join()

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
