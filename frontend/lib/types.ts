// lib/types.ts —— 后端 API 契约（与 backend/app/api/schemas.py、agent 事件流同构）
//
// v1.1 增量（只增不改）：域预选（domains / domain_source / fallback）、上下文档位与前缀锁定字段、
// done 事件的生成指标（首 token 延迟、缓存命中）、Wiki 的域与红线、tenant_id。

export type SSEEventType =
  | "routing"
  | "tool_call"
  | "context_audit"
  | "token"
  | "guard"
  | "answer"
  | "error"
  | "done";

export interface RoutingPlan {
  route: "wiki" | "rag" | "both";
  domains: string[]; // v1.1：本轮加载子索引的域（<= 2）
  wiki_topics: string[];
  rag_query: string;
  reason: string;
  adjusted: boolean;
  fallback: "" | "no_domain"; // v1.1：无业务域过阈值时强制 rag
}

export interface DomainScore {
  domain_id: string;
  score: number;
  sort_order: number;
}

export interface RoutingMeta {
  domains: DomainScore[]; // v1.1：确定性域预选得分（按名次）
  domain_indexes_loaded: string[]; // v1.1：实际进入路由提示的域子索引
  domain_source: "question" | "history"; // v1.1：候选域来源
}

export interface ToolEvent {
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
  duration_ms: number;
  summary: string;
  error: string;
}

export interface LayerBreakdown {
  hot: number;
  warm: number;
  cold: number;
  history: number;
}

export interface TruncatedItem {
  layer: string;
  item_id: string;
  dropped_tokens: number;
  reason: string;
}

export interface ContextAudit {
  total_tokens: number;
  budget: number;
  saved_by_masking: number;
  masked_tool_obs: number;
  layer_breakdown: LayerBreakdown;
  layer_quota_actual: Record<string, number>;
  truncated_items: TruncatedItem[];
  // ---- v1.1：档位、窗口余量与前缀锁定 ----
  profile: string; // 16k | 32k | 64k | 128k | custom
  tier_budget: number; // 档位名义预算
  effective_budget: number; // 本轮实际执行的有效预算
  model_window: number;
  window_capacity: number; // 模型窗口 - 输出预留 - 安全余量
  output_reserve: number;
  static_prefix_tokens: number; // L0：系统提示 + 根索引，跨会话不变
  static_prefix_sha: string;
  session_prefix_tokens: number; // L0 + L1（历史区）
  session_prefix_ratio: number; // 会话前缀 / 本轮提示总 tokens
  session_prefix_sha: string;
  mask_pending_tokens: number; // 下一轮将被折叠的原始观测 tokens
  eviction_floor_turn: number; // 本次保留的最早轮次序号
}

export interface LLMUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cached_tokens: number | null; // 命中供应商前缀缓存的输入 tokens；null = 未报告
  reasoning_tokens: number | null; // 推理模型的思考 tokens；null = 未单列
}

export interface GenerationMetrics {
  attempt: number;
  attempts: number;
  ttft_ms: number | null; // 首个可见正文 token 的延迟（含推理耗时）
  first_token_ms: number | null; // 首个流式增量的延迟（近似预填充 + 排队）
  output_tokens: number;
  output_tokens_total: number;
  usage: LLMUsage | null;
}

export interface GuardReport {
  verdict: "pass" | "retry" | "refuse";
  attempt: number;
  citations: string[];
  invalid_citations: string[];
  max_rerank_score: number | null;
  reason: string;
}

export interface UploadResult {
  doc_id: string;
  doc_type: string;
  saved_path: string;
  compile_action: "create" | "update" | "supersede" | "failed";
  domain_id: string; // v1.1：词条所属业务域
  folded_revisions: string[];
  index_tokens: number;
  reindex: Record<string, unknown> | null;
}

export interface WikiDomainSummary {
  domain_id: string;
  name: string;
  scope: string;
  sort_order: number;
  entry_count: number;
}

export interface WikiDomainIndexResponse {
  domain_id: string;
  name: string;
  scope: string;
  sort_order: number;
  entry_count: number;
  index_md: string;
  index_tokens: number;
}

export interface WikiEntryPreview {
  topic_id: string;
  title: string;
  category: string;
  last_updated: string;
  active_sources: string[];
  case_count: number;
  revision_count: number;
  domain_id: string; // v1.1
  tenant_id: string; // v1.1
}

export interface WikiIndexResponse {
  index_md: string;
  entries: WikiEntryPreview[];
  domains: WikiDomainSummary[]; // v1.1：按 sort_order 排序
  redlines: string[]; // v1.1：全局红线
}

export interface WikiEntryResponse {
  markdown: string;
  topic_id: string;
  title: string;
  category: string;
  last_updated: string;
  active_sources: string[];
  current_rules: string;
  cases: string[];
  revisions: string[];
  history_versions: number;
  domain_id: string; // v1.1
  tenant_id: string; // v1.1
}

export interface ChunkResponse {
  chunk_id: string;
  doc_id: string;
  doc_type: string;
  title: string;
  category: string;
  effective_date: string;
  clause_no: string | null;
  text: string;
  token_count: number;
}

export interface FeedbackReport {
  ok: boolean;
  topic_id: string;
  action: "appended" | "duplicate" | "skipped";
  case_text: string;
  reason: string;
}

// ---- 会话消息（前端渲染模型） ----

export interface ChatStep {
  kind: "routing" | "tool" | "guard";
  label: string;
  detail: string;
  ok: boolean;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string; // user = 问题原文；assistant = 最终回复（answer 事件）
  streaming?: boolean; // token 流式渲染中
  steps: ChatStep[]; // Router/Tool/Guard 轨迹（可折叠）
  guardVerdict?: string;
}

export interface Citation {
  kind: "Wiki" | "Doc";
  id: string;
}
