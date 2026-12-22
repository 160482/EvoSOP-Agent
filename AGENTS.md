# AGENTS.md - EvoSOP-Agent 工程开发规范与架构契约

本项目遵循 **SDD（Spec-Driven Development，规格驱动开发）**。任何代码生成与修改必须严格遵守以下架构边界与数据契约，严禁擅自更改核心接口或引入范围外依赖。

本文件已合并 v1.1 增量修订（弹性上下文档位、分层知识目录、前缀锁定）；v1.0 的过渡期兼容条款已删除。

## 1. 项目核心定位与技术栈

- **项目名称**：`EvoSOP-Agent`（基于动态 Wiki 编译与分层上下文治理的自进化企业规则排障工作台）
- **核心架构**：写入时异步编译 LLM Wiki + 查询时双引擎协同（Wiki + Qdrant/BM25 混合检索）+ 两级知识目录与确定性域路由 + 弹性档位下的四层上下文预算治理（前缀锁定布局）+ Langfuse 全链路可观测性。
- **后端栈**：Python 3.11+, FastAPI, `asyncio`, LangGraph (`StateGraph`), Qdrant (本地模式), `rank_bm25`, `tiktoken`, Langfuse, Pydantic v2。
- **前端栈**：Next.js (App Router) + Tailwind CSS。
- **严禁事项（Out of Scope）**：不实现 RBAC/SSO 多租户权限；不接入重型 OCR/PDF 解析；不引入 Celery/Kafka 等重型消息队列（统一使用 `asyncio.Queue`）；不虚构引用来源；不自建缓存服务（供应商前缀缓存只采样观测，硬门槛用本地前缀稳定率）。

## 2. 标准目录结构

```text
evosop-agent/
├── backend/
│   ├── app/
│   │   ├── api/             # FastAPI 路由 (chat SSE, docs upload, wiki viewer+域接口, feedback)
│   │   ├── core/            # 配置 (pydantic-settings, 弹性档位表)、LLM 客户端 (usage/首 token 采集)、Langfuse 初始化与 mark()
│   │   ├── ingestion/       # 文档切片、WikiStore（两级目录）、域注册表、迁移脚本 (migrate_v11)、异步 WikiCompiler
│   │   ├── retrieval/       # Qdrant 向量 + BM25 稀疏检索 + Rerank、domain_router（确定性域预选）、backfill（tenant_id 背填）
│   │   ├── context_engine/  # 四层上下文组装器 (ContextAssembler)、观测掩码、prefix_metrics（纯函数前缀度量）
│   │   ├── agent/           # LangGraph 状态机 (Router -> Tools -> Assembler -> Generator -> CitationGuard)
│   │   └── feedback/        # 工单排障经验沉淀 Worker（域预选 Top-3 定位词条）
│   ├── data/
│   │   ├── raw_docs/        # 原始 SOP、变更公告、历史工单 JSON
│   │   ├── wiki_store/      # 两级目录：根索引 Wiki_Index.md + domains/<domain_id>/（词条、_index.md 子索引、.history/）+ domains/_registry.json
│   │   ├── derived/         # chunks.jsonl（切片，含 tenant_id）
│   │   └── qdrant_db/       # 本地向量数据库存储
│   ├── evals/               # 黄金评测集 (golden_dataset.json)、消融/前缀稳定率/域路由召回评测脚本与结果
│   └── tests/               # 单元测试 (pytest)
├── frontend/                # Next.js 透明调试工作台（按域分组的目录、前缀锁定与生成指标面板）
└── docker-compose.yml       # Langfuse 本地可观测性服务
```

## 3. 核心架构与数据契约（硬性约束）

### 3.1 Wiki 词条 Schema 与两级知识目录（Markdown + YAML Frontmatter）

所有 Wiki 文件必须包含合法的 YAML 头及固定二级标题结构：

- YAML 字段：`topic_id`, `title`, `category`, `domain_id`（必填，新建词条受域注册表校验）, `tenant_id`（恒为 `default`，只做字段入库、不做隔离）, `last_updated`, `active_sources` (list)
- 固定章节：`## 当前生效规则`、`## 实战判例`、`## 修订历史（已废止条款留档）`
- **两级目录**：`wiki_store/` 为"根索引 `Wiki_Index.md` + `domains/<domain_id>/`（词条、`_index.md` 域子索引、`.history/` 随域备份）+ `domains/_registry.json` 域注册表"。注册表是目录结构的唯一事实源（域名/范围/关键词/全局红线），根索引由它确定性渲染。
- **目录限制**：根索引与各域子索引分别经 `tiktoken` 计算严格 **`<= 1000 tokens`**；根索引只含"域路由表 + 全局红线"（不含词条日期与计数，只随发版、注册表或红线变更），词条写入只重建所在域的子索引。
- **域路由**：Router 先做确定性域预选（词面 bigram ∪ ASCII token，停用词可配置），把至多 `domain_top_k`（默认 2）个候选域的子索引包进 `<domain_index>` 后再单次 LLM 决策；`wiki_topics` 必须属于已加载的域，域外 topic 一律剔除。
- **规则覆写原则**：新公告修改/废止旧规时，必须更新正文并将被废止条款折叠移入 `## 修订历史`，修改前需在 `.history/` 备份原文件。v1.0 平铺库必须先运行 `python -m app.ingestion.migrate_v11 --apply`（确定性迁移，幂等可续跑，带清单校验的备份与 `--rollback`）；迁移收口后读写原语不再支持平铺布局。

### 3.2 弹性档位与四层上下文治理契约（`ContextAssembler`）

上下文预算按**档位**治理：代码默认 `16k`（数值与 v1.0 逐项相等），另有 `32k` / `64k` / `128k` / `custom`（在 `.env` 显式设置 `CONTEXT_TOTAL_BUDGET` 或任一比例键即进入 custom 档）。以 `16k` 档为例（其余档位由档位表填充）：

1. **L0 静态前缀（Hot，绝对上限 1,638 tokens）**：System Prompt + 根索引 `Wiki_Index.md`。跨会话、跨轮次不变，只随发版、域注册表或红线变更。
2. **L1 历史区（History, `<= 30%`）**：多轮对话历史与工具调用轨迹，只在两次淘汰之间稳定；历史截断为按轮次组的阶梯淘汰（淘汰起点对齐轮次序号 ≡ 1 (mod 步长)；最新一轮整组放不下时轮内保最新）。
3. **L2 动态区（Warm `<= 25%` + Cold `<= 35%`）**：按需加载的 Wiki 词条正文与经 Rerank 筛选的原始文档/工单切片，位于会话历史之后（允许未用满的 Warm 配额动态让渡给 Cold/History）。
4. **消息序列（锁定布局）**：`[L0 静态前缀] -> [L1 历史区] -> [L2 温冷动态区] -> [当前问题]`，目标是最小化相邻轮次提示的前缀漂移，最大化供应商前缀缓存（KV-Cache）命中；审计账单逐轮给出 `static_prefix_*`（L0）、`session_prefix_*`（L0+L1）、`mask_pending_tokens` 与 `eviction_floor_turn`，跨轮真实可复用量由 `evals/prefix_stability.py` 实测。

- **观测掩码（Observation Masking）**：距离当前轮次 **`> 2` 轮** 且长度 **`> 300 Tokens`** 的 `ToolMessage`，必须自动折叠为 `[观测已折叠 | 工具: {name} | 来源: {ids} | 原始长度: {tokens} tokens]`。
- **XML 边界隔离**：温/冷外部知识必须严格包裹在 `<wiki_knowledge>` 和 `<retrieved_evidence source_id="..." date="...">` 标签内，防范间接 Prompt 注入。
- **生成指标**：`generate` 节点记录首 token 延迟（`first_token_ms` 首个流式增量 / `ttft_ms` 首个可见正文 token）、供应商 usage（`stream_options.include_usage`，OpenAI `cached_tokens` 与 DeepSeek `prompt_cache_hit_tokens` 两种形态归一，未报告为 null）、生成尝试次数；`done` 事件携带 `metrics`（守卫重试以末次尝试为准，累计输出含被否决尝试）。
- **切片租户字段**：`ChunkRecord.tenant_id` 从文档 frontmatter 取值（缺省 `default`），写入 `chunks.jsonl` 与 Qdrant payload；检索不过滤，目录不加租户层级。

### 3.3 引用校验守卫（Citation Guard）

- 模型输出中的核心结论必须带有 `[Wiki:topic_id]` 或 `[Doc:doc_id#chunk_id]` 格式角标。
- `CitationGuard` 节点必须用确定性正则校验所有引用是否存在于当次上下文集合中；若存在伪造引用或最高检索得分低于安全阈值，触发修正重试或强制输出安全拒答。

## 4. 编码与测试工作流规范

- **类型安全与异步优先**：所有 I/O 操作（文件读写、检索、LLM 调用）优先使用 `async/await`；所有数据结构使用 Pydantic v2 `BaseModel` 定义。
- **可观测性埋点**：核心链路的路由、检索、上下文组装与生成节点必须挂载 `@observe`（支持无 Langfuse 服务时平滑降级为本地 JSONL 日志）；节点内可用 `mark(**attrs)` 把属性挂到当前 span（jsonl 记录的 `attrs` / Langfuse metadata），路由与组装节点必须上报域预选结果与档位/前缀字段。
- **任务完成标准（DoD）**：每完成一个开发任务，必须编写并运行对应的 `pytest` 测试用例或验证脚本，确保退出码为 `0` 后方可标记任务完成。
- **常用指令**：
  - 启动后端：`cd backend && uvicorn app.main:app --reload`
  - 运行单测：`cd backend && pytest -v`
  - 消融评测：`cd backend && python evals/run_eval.py --ablation [--arms naive,nocomp,full@16k,full@32k,full@64k] [--baseline <v1.0基线report.json>] --tag <tag>`（v1.0 七项验收在 `full@16k` 上评估；v1.1 七项见报告"v1.1 验收对照"节）
  - 专项评测（离线、不调 LLM）：`python -m evals.prefix_stability --results <结果目录>`（前缀稳定率，读消融产出的历史检查点）；`python -m evals.domain_routing_eval --results <结果目录> [--strict]`（域路由召回与快照对比）
  - 数据背填：`python -m app.retrieval.backfill [--check|--apply]`（为 v1.0 旧切片与 Qdrant payload 补 `tenant_id`，不重嵌入）
