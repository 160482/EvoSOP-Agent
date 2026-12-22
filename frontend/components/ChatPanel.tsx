"use client";

// components/ChatPanel.tsx —— 左栏：SSE 流式对话流

import { useEffect, useRef, useState } from "react";
import { Markdown } from "@/lib/markdown";
import type { ChatMessage, FeedbackReport } from "@/lib/types";

interface Props {
  messages: ChatMessage[];
  busy: boolean;
  input: string;
  setInput: (v: string) => void;
  onSend: (q: string) => void;
  onStop: () => void;
  onCitationClick: (citation: string) => void;
  onSettle: () => void;
  canSettle: boolean;
  note: string;
  setNote: (v: string) => void;
  feedbackReport: FeedbackReport | null;
}

export default function ChatPanel(p: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const [showTrace, setShowTrace] = useState<Record<string, boolean>>({});

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [p.messages]);

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* 消息流 */}
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-4 py-3">
        {p.messages.length === 0 && (
          <div className="mt-16 text-center text-sm text-slate-500">
            <p className="text-slate-400">向云溯商城排障工作台提问</p>
            <p className="mt-2 text-xs">
              例：「买家第 7 天晚上 23 点提交七天无理由退货，我能拒绝吗？」
            </p>
            <p className="mt-1 text-xs">
              流程：路由决策 → 双引擎检索 → 四层上下文组装 → 流式生成 → 引用守卫
            </p>
          </div>
        )}
        {p.messages.map((m) =>
          m.role === "user" ? (
            <div key={m.id} className="flex justify-end">
              <div className="max-w-[80%] rounded-lg rounded-br-sm bg-sky-600/80 px-3 py-2 text-sm text-white">
                {m.content}
              </div>
            </div>
          ) : (
            <div key={m.id} className="flex justify-start">
              <div className="w-full max-w-[92%] rounded-lg rounded-bl-sm border border-line bg-panel px-3 py-2 text-sm">
                {/* 可折叠步骤轨迹 */}
                {m.steps.length > 0 && (
                  <div className="mb-2">
                    <button
                      type="button"
                      onClick={() =>
                        setShowTrace((s) => ({ ...s, [m.id]: !s[m.id] }))
                      }
                      className="text-[11px] text-slate-400 hover:text-sky-300"
                    >
                      {showTrace[m.id] ? "▾" : "▸"} 推理轨迹（{m.steps.length}{" "}
                      步：路由 / 工具 / 守卫）
                    </button>
                    {showTrace[m.id] && (
                      <div className="mt-1 space-y-1 rounded bg-black/30 p-2">
                        {m.steps.map((s, i) => (
                          <div key={i} className="text-[11px] leading-snug">
                            <span
                              className={
                                s.kind === "routing"
                                  ? "font-medium text-violet-300"
                                  : s.kind === "guard"
                                    ? s.ok
                                      ? "font-medium text-emerald-300"
                                      : "font-medium text-rose-300"
                                    : s.ok
                                      ? "font-medium text-sky-300"
                                      : "font-medium text-rose-300"
                              }
                            >
                              [{s.label}]
                            </span>{" "}
                            <span className="text-slate-400">{s.detail}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                {/* 回复正文（流式） */}
                {m.content ? (
                  <Markdown
                    text={m.content}
                    onCitationClick={p.onCitationClick}
                  />
                ) : (
                  <span className="text-xs text-slate-500">思考中…</span>
                )}
                {m.streaming && (
                  <span className="ml-0.5 inline-block h-3 w-2 animate-pulse bg-sky-400 align-middle" />
                )}
              </div>
            </div>
          ),
        )}
        <div ref={bottomRef} />
      </div>

      {/* 沉淀经验条（最后一轮回复完成后展示） */}
      {p.canSettle && (
        <div className="border-t border-line bg-black/20 px-4 py-2">
          <div className="flex items-center gap-2">
            <input
              value={p.note}
              onChange={(e) => p.setNote(e.target.value)}
              placeholder="补充备注（可选：真实根因 / 处置结果）"
              className="min-w-0 flex-1 rounded border border-line bg-workbg px-2 py-1.5 text-xs outline-none focus:border-sky-500"
            />
            <button
              type="button"
              onClick={p.onSettle}
              className="shrink-0 rounded bg-emerald-600/80 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-600"
            >
              ✅ 已解决并沉淀经验
            </button>
          </div>
          {p.feedbackReport && (
            <p
              className={`mt-1 text-[11px] ${
                p.feedbackReport.ok ? "text-emerald-300" : "text-rose-300"
              }`}
            >
              {p.feedbackReport.ok
                ? `已沉淀至词条 ${p.feedbackReport.topic_id}（${p.feedbackReport.action}）：可在右栏 Tab1 查看实战判例`
                : `沉淀未成功：${p.feedbackReport.reason}`}
            </p>
          )}
        </div>
      )}

      {/* 输入区 */}
      <div className="border-t border-line px-4 py-3">
        <div className="flex items-end gap-2">
          <textarea
            value={p.input}
            onChange={(e) => p.setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                p.onSend(p.input);
              }
            }}
            rows={2}
            placeholder="输入排障问题…（Enter 发送，Shift+Enter 换行）"
            className="min-w-0 flex-1 resize-none rounded border border-line bg-panel px-3 py-2 text-sm outline-none focus:border-sky-500"
          />
          {p.busy ? (
            <button
              type="button"
              onClick={p.onStop}
              className="shrink-0 rounded bg-rose-600/80 px-4 py-2 text-sm font-medium text-white hover:bg-rose-600"
            >
              停止
            </button>
          ) : (
            <button
              type="button"
              onClick={() => p.onSend(p.input)}
              disabled={!p.input.trim()}
              className="shrink-0 rounded bg-sky-600 px-4 py-2 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-40"
            >
              发送
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
