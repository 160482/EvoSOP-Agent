"use client";

// app/page.tsx —— 双栏透明调试工作台主页面
// 左栏：SSE 流式对话流（Router/Tool 折叠轨迹 + 引用角标 + 沉淀经验）
// 右栏：Tab1 命中 Wiki 词条与修订历史；Tab2 四层 Token 预算条与掩码节省
// 顶部：知识接入（上传公告/SOP 触发 Wiki 编译）

import { useCallback, useRef, useState } from "react";
import ChatPanel from "@/components/ChatPanel";
import UploadPanel from "@/components/UploadPanel";
import RightPanel from "@/components/RightPanel";
import SourceModal from "@/components/SourceModal";
import { fetchWikiIndex, streamChat, submitFeedback } from "@/lib/api";
import type {
  ChatMessage,
  ContextAudit,
  FeedbackReport,
  GenerationMetrics,
  UploadResult,
  WikiEntryResponse,
  WikiIndexResponse,
} from "@/lib/types";

let _msgSeq = 0;
const nextId = () => `m${++_msgSeq}-${Date.now()}`;

export default function WorkbenchPage() {
  // ---- 会话状态 ----
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const abortRef = useRef<(() => void) | null>(null);
  const historyRef = useRef<{ role: string; content: string }[]>([]);

  // ---- 右栏状态 ----
  const [audit, setAudit] = useState<ContextAudit | null>(null);
  const [metrics, setMetrics] = useState<GenerationMetrics | null>(null); // v1.1：末次生成的指标
  const [wiki, setWiki] = useState<WikiIndexResponse | null>(null);
  const [entry, setEntry] = useState<WikiEntryResponse | null>(null);
  const [entryLoading, setEntryLoading] = useState(false);

  // ---- 引用原文弹层 ----
  const [citation, setCitation] = useState<string | null>(null);

  // ---- 沉淀经验 ----
  const [note, setNote] = useState("");
  const [feedbackReport, setFeedbackReport] = useState<FeedbackReport | null>(null);

  const refreshWiki = useCallback(async () => {
    try {
      setWiki(await fetchWikiIndex());
    } catch {
      /* 后端未启动时静默 */
    }
  }, []);

  const openEntry = useCallback(async (topicId: string) => {
    setEntryLoading(true);
    try {
      const { fetchWikiEntry } = await import("@/lib/api");
      setEntry(await fetchWikiEntry(topicId));
    } catch (err) {
      alert(`词条加载失败：${err instanceof Error ? err.message : err}`);
    } finally {
      setEntryLoading(false);
    }
  }, []);

  const refreshEntry = useCallback(async () => {
    if (!entry) return;
    await openEntry(entry.topic_id);
    await refreshWiki();
  }, [entry, openEntry, refreshWiki]);

  // ---- 发送一轮排障提问（SSE 流式） ----
  const send = useCallback(
    async (questionText: string) => {
      const q = questionText.trim();
      if (!q || busy) return;
      setInput("");
      setBusy(true);
      setFeedbackReport(null);
      setMetrics(null); // 指标随本轮 done 事件更新，流式期间不显示上一轮的值

      const userMsg: ChatMessage = {
        id: nextId(),
        role: "user",
        content: q,
        steps: [],
      };
      const botMsg: ChatMessage = {
        id: nextId(),
        role: "assistant",
        content: "",
        streaming: true,
        steps: [],
      };
      setMessages((prev) => [...prev, userMsg, botMsg]);

      const patchBot = (patch: (m: ChatMessage) => ChatMessage) =>
        setMessages((prev) =>
          prev.map((m) => (m.id === botMsg.id ? patch(m) : m)),
        );

      let lastAnswer = "";
      const abort = streamChat(
        q,
        historyRef.current.map((h) => h as never),
        {
          onRouting: (plan, _wikiIndex, meta) => {
            // v1.1：确定性域预选（<= 2 个域）与来源；无域过阈值时计划被强制为 rag
            const preselected = meta.domains
              .map((d) => `${d.domain_id}(${d.score.toFixed(2)})`)
              .join(", ");
            const domainNote = preselected
              ? `｜预选域 ${preselected}${meta.domain_source === "history" ? "（由最近对话回退）" : ""}`
              : "｜无业务域过阈值";
            patchBot((m) => ({
              ...m,
              steps: [
                ...m.steps,
                {
                  kind: "routing",
                  label: `路由决策：${plan.route}`,
                  detail: `topics=[${plan.wiki_topics.join(", ")}] rag="${plan.rag_query}"${
                    plan.adjusted ? "（已纠偏）" : ""
                  }${domainNote} —— ${plan.reason}`,
                  ok: true,
                },
              ],
            }));
          },
          onTool: (ev) => {
            patchBot((m) => ({
              ...m,
              steps: [
                ...m.steps,
                {
                  kind: "tool",
                  label: `工具调用：${ev.tool}`,
                  detail: ev.ok
                    ? `args=${JSON.stringify(ev.args)}（${ev.duration_ms}ms）`
                    : `失败：${ev.error}`,
                  ok: ev.ok,
                },
              ],
            }));
          },
          onAudit: (a) => setAudit(a),
          onToken: (delta) => {
            patchBot((m) => ({ ...m, content: m.content + delta }));
          },
          onGuard: (report) => {
            patchBot((m) => ({
              ...m,
              guardVerdict: report.verdict,
              steps: [
                ...m.steps,
                {
                  kind: "guard",
                  label: `引用守卫：${report.verdict}`,
                  detail:
                    report.reason +
                    (report.invalid_citations.length
                      ? `｜伪造引用：${report.invalid_citations.join(", ")}`
                      : ""),
                  ok: report.verdict !== "refuse",
                },
              ],
            }));
          },
          onAnswer: (answer) => {
            lastAnswer = answer;
            patchBot((m) => ({
              ...m,
              content: answer,
              streaming: false,
            }));
          },
          onError: (message) => {
            patchBot((m) => ({
              ...m,
              content:
                m.content ||
                `⚠️ 请求失败：${message}\n\n请确认后端已启动（cd backend && uvicorn app.main:app --reload）。`,
              streaming: false,
            }));
          },
          onDone: (doneMetrics) => {
            setMetrics(doneMetrics ?? null); // v1.1：done 帧带末次生成指标；流提前断开时为空
            patchBot((m) => ({
              ...m,
              content: lastAnswer || m.content,
              streaming: false,
            }));
            historyRef.current.push({ role: "user", content: q });
            if (lastAnswer) {
              historyRef.current.push({ role: "assistant", content: lastAnswer });
            }
            setBusy(false);
            abortRef.current = null;
          },
        },
      );
      abortRef.current = abort;
    },
    [busy],
  );

  const stop = useCallback(() => {
    abortRef.current?.();
    abortRef.current = null;
    setBusy(false);
    setMessages((prev) =>
      prev.map((m) => (m.streaming ? { ...m, streaming: false } : m)),
    );
  }, []);

  // ---- 已解决并沉淀经验（闭环） ----
  const settleExperience = useCallback(async () => {
    const lastUser = [...messages].reverse().find((m) => m.role === "user");
    const lastAnswer = [...messages].reverse().find((m) => m.role === "assistant");
    if (!lastUser || !lastAnswer?.content) {
      alert("暂无可沉淀的排障会话");
      return;
    }
    try {
      const report = await submitFeedback({
        question: lastUser.content,
        answer: lastAnswer.content,
        messages: messages.map((m) => ({ role: m.role, content: m.content })),
        note,
      });
      setFeedbackReport(report);
      setNote("");
      if (report.ok) {
        await refreshWiki(); // 目录判例计数即时刷新（即使未打开过词条详情）
        await refreshEntry();
      }
    } catch (err) {
      setFeedbackReport({
        ok: false,
        topic_id: "",
        action: "skipped",
        case_text: "",
        reason: `提交失败：${err instanceof Error ? err.message : err}`,
      });
    }
  }, [messages, note, refreshEntry]);

  const lastAnswerMsg = [...messages].reverse().find((m) => m.role === "assistant");
  const canSettle =
    !busy && !!lastAnswerMsg?.content && !lastAnswerMsg.streaming;

  return (
    <main className="flex h-screen flex-col">
      {/* 顶部工具条 */}
      <header className="flex items-center gap-3 border-b border-line bg-panel px-4 py-2">
        <span className="text-sm font-semibold text-sky-300">
          EvoSOP-Agent 透明调试工作台
        </span>
        <span className="text-[11px] text-slate-500">
          动态 Wiki 编译 · 双引擎检索 · 四层上下文治理 · 引用守卫
        </span>
        <div className="ml-auto">
          <UploadPanel onUploaded={refreshWiki} />
        </div>
      </header>

      {/* 双栏主体 */}
      <div className="flex min-h-0 flex-1">
        <div className="flex min-h-0 w-[58%] max-w-[58%] flex-col border-r border-line">
          <ChatPanel
            messages={messages}
            busy={busy}
            input={input}
            setInput={setInput}
            onSend={send}
            onStop={stop}
            onCitationClick={setCitation}
            onSettle={settleExperience}
            canSettle={canSettle}
            note={note}
            setNote={setNote}
            feedbackReport={feedbackReport}
          />
        </div>
        <div className="min-h-0 flex-1">
          <RightPanel
            audit={audit}
            metrics={metrics}
            wiki={wiki}
            entry={entry}
            entryLoading={entryLoading}
            openEntry={openEntry}
            refreshWiki={refreshWiki}
          />
        </div>
      </div>

      {citation && (
        // 引用原文弹层（Wiki 词条 / Doc 检索切片）
        <SourceModal citation={citation} onClose={() => setCitation(null)} />
      )}
    </main>
  );
}
