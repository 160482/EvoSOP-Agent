"use client";

// components/UploadPanel.tsx —— 顶部知识接入：上传公告/SOP 触发 Wiki 编译覆写

import { useRef, useState } from "react";
import { uploadDoc } from "@/lib/api";
import type { UploadResult } from "@/lib/types";

export default function UploadPanel({
  onUploaded,
}: {
  onUploaded: () => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<UploadResult | null>(null);
  const [error, setError] = useState("");

  const pick = () => fileRef.current?.click();

  const onChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const r = await uploadDoc(file);
      setResult(r);
      onUploaded();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const actionLabel: Record<string, string> = {
    create: "新建词条",
    update: "补充更新",
    supersede: "规则覆写",
    failed: "编译失败",
  };

  return (
    <div className="relative">
      <input
        ref={fileRef}
        type="file"
        accept=".md,.txt,.json"
        className="hidden"
        onChange={onChange}
      />
      <button
        type="button"
        onClick={pick}
        disabled={busy}
        className="rounded border border-line bg-black/20 px-3 py-1.5 text-xs text-slate-300 hover:border-sky-500 hover:text-sky-300 disabled:opacity-50"
      >
        {busy ? "上传编译中…" : "⬆ 上传公告 / SOP"}
      </button>

      {(result || error) && (
        <div className="absolute right-0 top-9 z-20 w-80 rounded border border-line bg-panel p-3 text-xs shadow-xl">
          <div className="flex items-start justify-between">
            <span className="font-medium text-slate-300">编译结果</span>
            <button
              type="button"
              className="text-slate-500 hover:text-slate-300"
              onClick={() => {
                setResult(null);
                setError("");
              }}
            >
              ✕
            </button>
          </div>
          {error ? (
            <p className="mt-2 text-rose-300">上传失败：{error}</p>
          ) : result ? (
            <div className="mt-2 space-y-1 text-slate-400">
              <p>
                文档 <span className="text-slate-200">{result.doc_id}</span>（
                {result.doc_type}）
              </p>
              <p>
                编译动作：
                <span
                  className={
                    result.compile_action === "supersede"
                      ? "font-medium text-warn"
                      : "font-medium text-sky-300"
                  }
                >
                  {actionLabel[result.compile_action] ?? result.compile_action}
                </span>
              </p>
              {result.folded_revisions.length > 0 && (
                <p>
                  已折叠废止条款 {result.folded_revisions.length} 条：
                  <span className="text-slate-300">
                    {result.folded_revisions.join("；")}
                  </span>
                </p>
              )}
              <p>Wiki_Index：{result.index_tokens} tokens</p>
              {result.reindex && (
                <p>
                  检索重建：chunks={String(result.reindex.chunks ?? "-")}
                </p>
              )}
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}
