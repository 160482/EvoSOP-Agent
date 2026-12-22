"use client";

// components/SourceModal.tsx —— 引用角标原文弹层：
// [Wiki:topic_id] -> GET /api/wiki/{topic_id}（正文高亮定位）
// [Doc:chunk_id]  -> GET /api/chunks/{chunk_id}（切片原文）

import { useEffect, useState } from "react";
import { Markdown } from "@/lib/markdown";
import { fetchChunk, fetchWikiEntry } from "@/lib/api";
import type { ChunkResponse, WikiEntryResponse } from "@/lib/types";

export default function SourceModal({
  citation,
  onClose,
}: {
  citation: string;
  onClose: () => void;
}) {
  const kind = citation.startsWith("[Wiki:") ? "Wiki" : "Doc";
  // chunk_id 自身含第二个冒号（如 sop_x_v2#sec:3），只能剥掉 "Wiki:"/"Doc:" 前缀，
  // 不能按冒号二次分割（走查发现的截断穿帮：sec:3 被截成 sec）。
  const id = citation.slice(1, -1).replace(/^(Wiki|Doc):/, "");

  const [wiki, setWiki] = useState<WikiEntryResponse | null>(null);
  const [chunk, setChunk] = useState<ChunkResponse | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        if (kind === "Wiki") {
          setWiki(await fetchWikiEntry(id));
        } else {
          setChunk(await fetchChunk(id));
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [kind, id]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-6"
      onClick={onClose}
    >
      <div
        className="max-h-[80vh] w-[720px] max-w-full overflow-y-auto rounded-lg border border-line bg-panel p-4 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-medium text-sky-300">
            引用原文｜{citation}
          </span>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-500 hover:text-slate-200"
          >
            ✕ 关闭
          </button>
        </div>

        {error && <p className="text-xs text-rose-300">加载失败：{error}</p>}

        {!error && !wiki && !chunk && (
          <p className="text-xs text-slate-500">加载中…</p>
        )}

        {wiki && (
          <div className="text-sm">
            <p className="font-semibold text-slate-200">{wiki.title}</p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              {wiki.topic_id}｜{wiki.category}｜更新 {wiki.last_updated}
              ｜来源：{wiki.active_sources.join("、") || "-"}
            </p>
            <h4 className="mt-3 text-xs font-semibold text-emerald-300">
              当前生效规则（角标依据）
            </h4>
            <div className="mt-1 rounded border border-line bg-black/20 p-3">
              <Markdown text={wiki.current_rules} />
            </div>
            {wiki.revisions.length > 0 && (
              <>
                <h4 className="mt-3 text-xs font-semibold text-warn">
                  修订历史（已废止条款留档）
                </h4>
                <ul className="mt-1 space-y-1">
                  {wiki.revisions.map((r, i) => (
                    <li
                      key={i}
                      className="rounded border border-warn/30 bg-warn/5 p-2 text-xs text-slate-400 line-through"
                    >
                      {r}
                    </li>
                  ))}
                </ul>
              </>
            )}
            <pre className="mt-3 max-h-56 overflow-auto whitespace-pre-wrap rounded border border-line bg-black/30 p-2 text-[10px] text-slate-500">
              {wiki.markdown}
            </pre>
          </div>
        )}

        {chunk && (
          <div className="text-sm">
            <p className="font-semibold text-slate-200">{chunk.title}</p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              {chunk.chunk_id}｜{chunk.doc_type}｜{chunk.category}｜生效{" "}
              {chunk.effective_date}
              {chunk.clause_no ? `｜条款 ${chunk.clause_no}` : ""}
              ｜{chunk.token_count} tokens
            </p>
            <div className="mt-3 rounded border border-sky-500/40 bg-sky-500/5 p-3">
              <p className="whitespace-pre-wrap text-[13px] leading-relaxed text-slate-200">
                {highlightChunkText(chunk.text, id)}
              </p>
            </div>
            <p className="mt-2 text-[11px] text-slate-500">
              以上为双引擎检索命中的原始切片（Rerank 后进入冷上下文），即该
              [Doc:{id}] 角标的证据来源。
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

/** 文档条款类 chunk：按 clause_no（如 3.2）在原文中加亮对应条款行；其余整体展示。 */
function highlightChunkText(text: string, chunkId: string): React.ReactNode[] {
  const clause = chunkId.split("#", 2)[1] ?? "";
  const lines = text.split("\n");
  const clauseRe = /^\d/.test(clause)
    ? new RegExp(`^###\\s*${clause.replace(/\./g, "\\.")}\\b`)
    : null;
  return lines.map((line, i) => {
    const hit = clauseRe?.test(line) ?? false;
    return (
      <span
        key={i}
        className={
          hit ? "rounded bg-sky-500/25 px-0.5 text-sky-100" : undefined
        }
      >
        {line}
        {"\n"}
      </span>
    );
  });
}
