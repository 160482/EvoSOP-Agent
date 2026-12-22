# EvoSOP-Agent：基于动态 Wiki 编译与分层上下文治理的自进化企业规则排障工作台

**EvoSOP-Agent** 是一个面向企业合规运营、电商规则判定与 IT 运维排障场景的 **AI Agent 工程实践项目**。

针对传统 Naive RAG 在面对**"新旧业务公告冲突"、"长文档与多轮排障导致的上下文腐化（Context Rot）"**以及**"黑盒不可调测"**等痛点，本项目融合了 **LLM Wiki（写入时知识编译）** 与 **Agentic RAG（查询时混合检索）** 双引擎架构，并在应用层自研了**四层上下文预算治理引擎**、**弹性档位与分层知识目录（v1.1）**与**全链路白盒可观测评估体系**。

---

## 核心痛点与架构演进

1. **新旧规则打架（Rule Overwrite）**：企业高频发布的《业务变更通知》常局部废止旧版《操作手册》。传统切片检索会同时召回冲突条文导致模型幻觉。本项目引入**异步 Wiki 编译器**，在知识摄入阶段自动对比现有知识树，执行 `CREATE / UPDATE / SUPERSEDE`（规则覆写），将新规合入正文并将废止条款折叠留档。
2. **知识库变大后的目录失焦**：单一全局目录随着词条增长会冲淡路由精度并顶爆 Token 预算。v1.1 将知识目录改为**两级索引**：根索引 `Wiki_Index.md` 只放"域路由表 + 全局红线"（由域注册表 `domains/_registry.json` 渲染，≤ 1,000 tokens 且跨会话不变），每个业务域一个子索引 `domains/<domain_id>/_index.md`（≤ 1,000 tokens）。Router 先做**确定性域预选**（零 LLM 的词面打分），只把至多 2 个候选域的子索引装进提示。
3. **上下文腐化与高 Token 成本**：本项目设计**四层上下文预算分配器**与**观测掩码（Observation Masking）**，自动折叠历史工具调用原文，并按**锁定布局**组织提示（L0 静态前缀 → L1 历史区 → L2 温冷动态区 → 当前问题），让跨轮提示的前缀尽量逐字节稳定，最大化供应商前缀缓存（KV-Cache）命中。
4. **黑盒调优盲区**：全链路接入 **Langfuse Tracing** 与**确定性引用校验守卫（Citation Guard）**，配合覆盖 80 题的黄金评测集进行二维消融实验（治理臂 × 上下文档位），实现从"凭感觉改 Prompt"到"数据驱动的上下文工程调测"。

---

## 系统总体架构

```text
[1. 异步知识摄入与编译管道]
新 SOP / 变更通知 ──> Ingestion Dispatcher
                        ├──> [轨 A: 原始索引] Chunking(带 tenant_id) ──> Qdrant (Dense) + BM25 (Sparse)
                        └──> [轨 B: Wiki 编译] asyncio.Queue Worker
                               └── 域解析（frontmatter 声明 > LLM 选择 > 词面预选 Top-1）
                                   └── 对比根索引 + 目标域子索引 ──> CREATE / UPDATE / SUPERSEDE
                                       └── 只重建所在域的子索引（根索引不受影响）

[2. 两级知识目录（v1.1）]
wiki_store/
  ├── Wiki_Index.md            # 根索引：域路由表 + 全局红线（≤ 1000 tokens，注册表渲染）
  ├── domains/_registry.json   # 域注册表：唯一事实源（域名/范围/关键词/全局红线）
  └── domains/<domain_id>/     # 词条 + _index.md 域子索引（≤ 1000 tokens）+ .history/ 备份

[3. 在线排障推理与四层上下文治理管道]
用户提问 ──> LangGraph 状态机 (Langfuse 全链路 Span + mark(**attrs) 属性)
               ├─(1) Router: 根索引 -> 确定性域预选(<=2 域) -> 域子索引 -> 单次 LLM 决策 Wiki/RAG/双引擎
               ├─(2) Tools : read_wiki(温数据) + search_rag(混合检索 + Rerank 冷数据)
               ├─(3) ContextAssembler (核心治理网关, 锁定布局):
               │       ├── 消息序列: [L0 静态前缀] -> [L1 历史区] -> [L2 温冷动态区] -> [当前问题]
               │       ├── 弹性档位: 16k(基线) / 32k / 64k / 128k / custom（总预算与配额随档位变化）
               │       ├── Observation Masking (折叠 >2 轮前的冗长工具原文, 阶梯淘汰按轮次组进行)
               │       └── XML 沙盒标签隔离 (<wiki_knowledge>, <retrieved_evidence>)
               ├─(4) Generator: 流式生成带来源角标的排障方案；done 事件带首 token 延迟/usage/尝试次数
               └─(5) Citation Guard: 确定性核验引用真实性 ──> 零伪造引用 / 低置信度安全拒答

[4. 工单闭环自进化管道]
点击"确认解决并沉淀" ──> Feedback Worker（域预选 Top-3 定位词条）──> 提炼判例写入 ## 实战判例
```

---

## 核心技术亮点

- **双引擎协同与知识自进化**：兼顾 **LLM Wiki** 的跨文档全局推理与版本演化能力，以及 **Hybrid RAG（Qdrant + BM25 + Reranker）** 的长尾细节精确溯源能力；支持排障经验闭环反哺。
- **两级索引与域路由（v1.1）**：根索引只做"路由表"，域内细节按需加载；确定性域预选在真实库上 recall@2 = 100%（65 条黄金样本），并带快照对比工具防退化。
- **应用层上下文工程（Context Engineering）**：
  - 弹性上下文档位：`16k`（与 v1.0 逐项相等的基线档）/ `32k` / `64k` / `128k` / `custom`，RAG Top-K、淘汰步长、观测 Token 上限随档位联动；
  - **前缀锁定布局**：L0 跨会话不变，L1 在两次淘汰之间稳定；审计账单逐轮给出 `static_prefix_*` / `session_prefix_*` / `mask_pending_tokens`，配套评测脚本以相邻轮次最长公共前缀实测稳定率；
  - `Observation Masking` 机制显著降低长对话输入 Token 消耗（实测值见下表）；
  - 严格 XML 边界封装，防御检索文档中的间接 Prompt 注入。
- **确定性防护与白盒调测**：`CitationGuard` 拦截一切无依据编造；每轮 `done.metrics` 上报首 token 延迟、供应商 usage（含缓存命中与推理 tokens）、生成尝试次数；Langfuse span 带 `mark(**attrs)` 属性；内置二维消融与前缀/路由专项评测。

---

## 评测与消融实验结果（Eval Benchmark）

> 数据集：80 题黄金集（规则冲突 25 / 多跳推理 25 / 长对话噪音 15 / 越界与注入陷阱 15）。
> 口径：`python backend/evals/run_eval.py --ablation --arms naive,nocomp,full@16k,full@32k,full@64k --baseline <v1.0 基线报告>`；
> v1.0 七项验收在 `full@16k` 上评估，v1.1 七项（窗口安全/16k 等价/16k 不回归 ≤2pp/扩容收益/成本可见/前缀稳定率/域路由召回）见各结果目录 `report.md` 的"v1.1 验收对照"节。
> 下表为 2026-12-20 同批实测（rag_top_k=10 档位对齐）；
> 验收口径：冲突/OOD 的 90% 为🎯目标线（本批已达标 92%/100%）；"显著高于 Naive"限定到
> 多跳与噪音两维；16k 不回归为配对口径（新增失败数 ≤ 改善数）；64k/128k 为"入层即折叠"档。

| 实验臂 | 规则冲突准确率 | 多跳推理准确率 | 长对话噪音准确率 | 越界拒答率 | 伪造引用率 | 长对话平均输入 Token |
| --- | --- | --- | --- | --- | --- | --- |
| **v1.0 基线（冻结树重测）** | 88.0% | 76.0% | 53.3% | 100.0% | 0% | 9,887 |
| **Baseline (Naive RAG)** | 88.0% | 60.0% | 20.0% | 6.7% | 5.0% | 17,989 |
| **EvoSOP (无上下文压缩 nocomp)** | 84.0% | 88.0% | 53.3% | 100.0% | 0% | 24,927 |
| **EvoSOP full@16k（v1.1 基线档）** | 92.0% | 92.0% | 66.7% | 100.0% | 0% | 14,407 |
| **EvoSOP full@32k** | 88.0% | 96.0% | 73.3% | 100.0% | 0% | 14,838 |
| **EvoSOP full@64k** | 80.0% | 92.0% | 53.3% | 100.0% | 0% | 14,963（入层即折叠） |

专项评测（离线、不调 LLM）：

- 前缀稳定率（`python -m evals.prefix_stability`）：评测形态双断言通过——全部对锁定 **24.4%** vs legacy **14.3%**、非掩码过渡对 **40.3%** vs **21.8%**；在线形态夹具（单元测试）实测 66.2%（门槛 60%）。
- 域路由召回（`python -m evals.domain_routing_eval`）：真实库 recall@1 = 89.2%、**recall@2 = 100%**（65 条，快照对比与 `--strict` 防退化）。

---

## 快速开始（Quick Start）

### 1. 环境准备

```bash
git clone <your-repo-url>
cd evosop-agent

# 配置环境变量
cp .env.example .env
# 请在根目录 .env 中填入 LLM_API_KEY、LLM_BASE_URL 与 RERANK_API_KEY
```

### 2. 初始化知识库（v1.1 分层目录）

```bash
cd backend
# v1.0 平铺库迁移：整目录备份 -> 25 词条按域搬移 -> 写入域注册表 -> 重建根索引与各域子索引
python -m app.ingestion.migrate_v11          # dry-run 预览（零写入）
python -m app.ingestion.migrate_v11 --apply  # 执行迁移（幂等，可续跑，--rollback 可回滚）
# 检索索引摄取（切片带 tenant_id；--provider api 使用真实 Embedding）
python -m app.retrieval.ingest --provider hash
# v1.0 旧切片数据补 tenant_id（不重嵌入、不动向量）
python -m app.retrieval.backfill --check && python -m app.retrieval.backfill --apply
```

### 3. 启动可观测性服务与后端

```bash
# 1. 启动本地 Langfuse 追踪面板 (可选，未启动时自动降级为本地 JSONL 日志)
docker-compose up -d

# 2. 安装 Python 依赖并启动 FastAPI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 4. 启动透明调试工作台前端

```bash
cd frontend
npm install
npm run dev
# 访问 http://localhost:3000 —— 右栏：Wiki 目录按业务域分组（可查看域子索引）、
# Token 预算仪表盘（档位/有效预算/前缀锁定进度条/生成指标）
```

### 5. 运行单元测试与评测

```bash
cd backend
pytest -v                                  # 单元测试

# 档位切换：在 .env 中设置 CONTEXT_PROFILE（默认 16k；可选 32k/64k/128k/custom）
# CONTEXT_PROFILE=32k
python -m app.agent.cli                    # 真实 LLM 冒烟（三场景）

# 消融实验（治理臂 x 上下文档位；约 400-500 万 tokens 费用）
python evals/run_eval.py --ablation --tag v11-full
python evals/run_eval.py --ablation --limit 2 --tag smoke   # 冒烟（每维度 2 题）
python evals/run_eval.py --ablation --baseline evals/ablation_results/<v1.0基线>/report.json --tag v11-full

# 专项评测（离线、不调 LLM；依赖 --ablation 产出的检查点与快照）
python -m evals.prefix_stability --results evals/ablation_results/v11-full
python -m evals.domain_routing_eval --results evals/ablation_results/v11-full --strict
```

### 6. `.env` 键变更（v1.1）

| 键 | 说明 |
| --- | --- |
| `CONTEXT_PROFILE` | 新增：`16k`（默认，与 v1.0 逐项相等）/ `32k` / `64k` / `128k` / `custom` |
| `CONTEXT_TOTAL_BUDGET` / `*_RATIO` | 语义变化：显式设置其中任一键即进入 `custom` 档（v1.0 语义：比例 × 总预算）；命名档位下应注释掉这些键，由档位表填充 |
| `RETRIEVAL_RERANK_TOPN` 等 | 命名档位下建议注释：显式键优先于档位填充（如残留会使标称 16k 档的 RAG Top-K 偏离档位表） |
| `DOMAIN_STOPWORDS_FILE` / `DOMAIN_MATCH_THRESHOLD` / `DOMAIN_TOP_K` | 新增：域预选的停用词表、过阈阈值与 Top-K |
| `LLM_CONTEXT_WINDOW` | 档位启动校验要求"预算 ≤ 窗口余量"；扩容档需同步放大 |

---

## 更多文档

- 架构契约与硬性约束：`AGENTS.md`。
- 前端工作台说明见 `frontend/README.md`。
