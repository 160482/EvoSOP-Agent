# raw_docs 数据集（Task 1.3）

由 `backend/evals/generate_dataset.py` 生成，请勿手工编辑；如需变更请修改生成脚本后重新生成。

- `sop/`：25 篇基础 SOP 规则文档（Markdown + YAML frontmatter）
- `notices/`：10 篇业务变更公告（frontmatter 含 supersedes 标注）
- `tickets/`：30 份历史排障工单（JSON，dialog 含 noise 噪音标注）
- `supersede_manifest.json`：10 组「公告废止/修改旧 SOP」机器可读标注

## 数据来源与方法（合法、免费、贴近真实企业业务）
1. **电商规则域**：结构参照淘宝/天猫/抖音电商公开商家规范（发货管理、七天无理由、
   价保、保证金类目分级、虚假宣传与刷单处置等）。规则中心为 JS 渲染无法程序化
   抓取正文，故采用「结构参照 + 规则名标注」（见各文档 frontmatter 的 source_refs），
   **具体数值为教学虚构**，平台名「云溯商城」为虚构。
2. **IT 运维域**：限流/重试语义锚定阿里云公开文档（真实 URL 见 source_refs）：
   https://help.aliyun.com/zh/api-gateway/cloud-native-api-gateway/user-guide/routing-policy/
3. **历史工单**：按用户指定方式模拟生成，含冗余对话噪音（noise 标注），
   覆盖规则冲突、多跳引用、越界咨询等评测维度场景。
4. 变更公告参照真实《业务变更公告》格式：生效时间 / 变更范围 / 新旧条款对照
   （旧条款逐字留档，保证冲突评测可对齐检索片段）。

## 文档元数据约定
- doc_id：全局唯一
- doc_type：sop | notice | ticket
- effective_date：YYYY-MM-DD
- source_refs：结构参照的真实公开规则/文档来源
