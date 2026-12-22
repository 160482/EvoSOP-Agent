// lib/api.ts —— 后端 API 客户端（SSE 流式解析 + REST 封装）
//
// v1.1 增量（只增不改）：onRouting 第三参带域预选信息；onDone(metrics) 接收 done 事件的生成指标；
// fetchDomainIndex 拉取域子索引。

import type {
  ChatMessage,
  ChunkResponse,
  ContextAudit,
  FeedbackReport,
  GenerationMetrics,
  RoutingMeta,
  RoutingPlan,
  ToolEvent,
  UploadResult,
  WikiDomainIndexResponse,
  WikiEntryResponse,
  WikiIndexResponse,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

// ---------------------------------------------------------------------------
// SSE：POST /api/chat/stream（fetch 流式解析，EventSource 不支持 POST）
// ---------------------------------------------------------------------------

export interface ChatStreamHandlers {
  onRouting?: (plan: RoutingPlan, wikiIndex: string, meta: RoutingMeta) => void;
  onTool?: (event: ToolEvent) => void;
  onAudit?: (audit: ContextAudit) => void;
  onToken?: (delta: string) => void;
  onGuard?: (report: {
    verdict: string;
    attempt: number;
    invalid_citations: string[];
    reason: string;
    max_rerank_score: number | null;
  }) => void;
  onAnswer?: (answer: string) => void;
  onError?: (message: string) => void;
  /** 流结束。带 metrics = 收到 done 帧（未进入生成节点或生成失败时后端不带该字段）；
   *  不带 = 流在 done 帧之前断开。 */
  onDone?: (metrics?: GenerationMetrics) => void;
}

export interface HistoryInput {
  role: "user" | "assistant" | "tool";
  content: string;
  name?: string;
  tool_call_id?: string;
}

/**
 * 消费一次排障推理 SSE 事件流，按事件类型分发到 handlers。
 * 返回 abort 函数（停止生成）。
 */
export function streamChat(
  question: string,
  history: HistoryInput[],
  handlers: ChatStreamHandlers,
): () => void {
  const controller = new AbortController();
  void (async () => {
    try {
      const resp = await fetch(`${API_BASE}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
        signal: controller.signal,
      });
      if (!resp.ok || !resp.body) {
        handlers.onError?.(`后端响应异常：HTTP ${resp.status}`);
        handlers.onDone?.();
        return;
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let idx: number;
        // 逐帧拆分 "data: {...}\n\n"
        while ((idx = buffer.indexOf("\n\n")) >= 0) {
          const frame = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          const line = frame.split("\n").find((l) => l.startsWith("data:"));
          if (!line) continue;
          let payload: Record<string, unknown>;
          try {
            payload = JSON.parse(line.slice(5).trim());
          } catch {
            continue; // 半帧或非 JSON，跳过
          }
          dispatch(payload, handlers);
          if (payload.type === "done") return; // onDone 已在 dispatch 内带 metrics 触发
        }
      }
      handlers.onDone?.(); // 流在 done 帧之前结束：无指标
    } catch (err) {
      if (!controller.signal.aborted) {
        handlers.onError?.(err instanceof Error ? err.message : String(err));
        handlers.onDone?.();
      }
    }
  })();
  return () => controller.abort();
}

function dispatch(
  payload: Record<string, unknown>,
  h: ChatStreamHandlers,
): void {
  switch (payload.type) {
    case "routing":
      h.onRouting?.(
        payload.plan as RoutingPlan,
        String(payload.wiki_index ?? ""),
        {
          domains: (payload.domains as RoutingMeta["domains"]) ?? [],
          domain_indexes_loaded: (payload.domain_indexes_loaded as string[]) ?? [],
          domain_source: (payload.domain_source as RoutingMeta["domain_source"]) ?? "question",
        },
      );
      break;
    case "tool_call":
      h.onTool?.(payload.event as ToolEvent);
      break;
    case "context_audit":
      h.onAudit?.(payload.audit as ContextAudit);
      break;
    case "token":
      h.onToken?.(String(payload.content ?? ""));
      break;
    case "guard":
      h.onGuard?.(payload.report as never);
      break;
    case "answer":
      h.onAnswer?.(String(payload.answer ?? ""));
      break;
    case "error":
      h.onError?.(String(payload.message ?? "未知错误"));
      break;
    case "done":
      h.onDone?.(payload.metrics as GenerationMetrics | undefined);
      break;
    default:
      break;
  }
}

// ---------------------------------------------------------------------------
// REST
// ---------------------------------------------------------------------------

async function get_json<T>(path: string): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${path}`);
  return (await resp.json()) as T;
}

export function fetchWikiIndex(): Promise<WikiIndexResponse> {
  return get_json<WikiIndexResponse>("/api/wiki");
}

export function fetchWikiEntry(topicId: string): Promise<WikiEntryResponse> {
  return get_json<WikiEntryResponse>(`/api/wiki/${encodeURIComponent(topicId)}`);
}

/** v1.1：域子索引（根索引把问题路由到域之后，点开域查看其词条目录）。未知域抛错（HTTP 404）。 */
export function fetchDomainIndex(domainId: string): Promise<WikiDomainIndexResponse> {
  return get_json<WikiDomainIndexResponse>(`/api/wiki/domains/${encodeURIComponent(domainId)}`);
}

export function fetchChunk(chunkId: string): Promise<ChunkResponse> {
  return get_json<ChunkResponse>(`/api/chunks/${encodeURIComponent(chunkId)}`);
}

export async function uploadDoc(file: File): Promise<UploadResult> {
  const form = new FormData();
  form.append("file", file);
  const resp = await fetch(`${API_BASE}/api/docs/upload`, {
    method: "POST",
    body: form,
  });
  if (!resp.ok) {
    const detail = await resp.json().catch(() => null);
    throw new Error(detail?.detail ?? `HTTP ${resp.status}`);
  }
  return (await resp.json()) as UploadResult;
}

export async function submitFeedback(input: {
  question: string;
  answer: string;
  messages: { role: string; content: string }[];
  note: string;
  topic_id?: string | null;
}): Promise<FeedbackReport> {
  const resp = await fetch(`${API_BASE}/api/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return (await resp.json()) as FeedbackReport;
}

// ---- 引用角标解析（供 markdown.tsx / ChatPanel 复用） ----

const CITATION_RE = /\[(Wiki|Doc):([^\[\]]+?)\]/g;

export function extractCitations(text: string): string[] {
  const out: string[] = [];
  for (const [, kind, id] of text.matchAll(CITATION_RE)) {
    const key = `${kind}:${id}`;
    if (!out.includes(key)) out.push(key);
  }
  return out;
}

export function countCitations(messages: ChatMessage[]): number {
  return messages
    .filter((m) => m.role === "assistant")
    .reduce((n, m) => n + extractCitations(m.content).length, 0);
}
