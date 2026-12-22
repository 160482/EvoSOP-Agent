// lib/markdown.tsx —— 轻量 Markdown 渲染（零依赖）+ 引用角标解析为可点击徽章

import type { ReactNode } from "react";
import { extractCitations } from "./api";

/**
 * 把含 [Wiki:x] / [Doc:y] 角标的文本拆为（文本片段 | 引用徽章）序列。
 */
export function splitCitations(text: string): Array<string | { cite: string }> {
  const parts: Array<string | { cite: string }> = [];
  let last = 0;
  for (const m of text.matchAll(/\[(Wiki|Doc):([^\[\]]+?)\]/g)) {
    if (m.index! > last) parts.push(text.slice(last, m.index));
    parts.push({ cite: m[0] });
    last = m.index! + m[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  // **bold** 与 `code` 的行内解析
  const nodes: ReactNode[] = [];
  const re = /(\*\*([^*]+)\*\*)|(`([^`]+)`)/g;
  let last = 0;
  let i = 0;
  for (const m of text.matchAll(re)) {
    if (m.index! > last) nodes.push(text.slice(last, m.index));
    if (m[2] !== undefined) {
      nodes.push(
        <strong key={`${keyPrefix}-b${i}`} className="text-slate-100">
          {m[2]}
        </strong>,
      );
    } else if (m[4] !== undefined) {
      nodes.push(
        <code
          key={`${keyPrefix}-c${i}`}
          className="rounded bg-slate-800 px-1 text-[0.85em] text-sky-300"
        >
          {m[4]}
        </code>,
      );
    }
    last = m.index! + m[0].length;
    i += 1;
  }
  if (last < text.length) nodes.push(text.slice(last));
  return nodes;
}

export interface MarkdownProps {
  text: string;
  onCitationClick?: (citation: string) => void;
  className?: string;
}

/**
 * 极简 Markdown 渲染：标题 / 列表 / 引用块 / 分隔线 / 行内粗体与代码；
 * 引用角标渲染为可点击徽章（onCitationClick 回调）。
 */
export function Markdown({ text, onCitationClick, className }: MarkdownProps) {
  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  let list: string[] = [];

  const flushList = (key: string) => {
    if (!list.length) return;
    blocks.push(
      <ul key={key} className="my-1 list-disc space-y-0.5 pl-5">
        {list.map((item, i) => (
          <li key={`${key}-${i}`}>{renderCiteLine(item, `${key}-${i}`)}</li>
        ))}
      </ul>,
    );
    list = [];
  };

  lines.forEach((raw, idx) => {
    const line = raw.trimEnd();
    const key = `md-${idx}`;
    if (/^[-*] /.test(line)) {
      list.push(line.slice(2));
      return;
    }
    flushList(`${key}-list`);
    if (/^#{1,4} /.test(line)) {
      const level = line.match(/^#+/)![0].length;
      const content = line.replace(/^#+ /, "");
      blocks.push(
        <div
          key={key}
          className={
            level <= 2
              ? "mt-3 mb-1 text-[15px] font-semibold text-sky-300"
              : "mt-2 mb-0.5 text-[13px] font-semibold text-slate-300"
          }
        >
          {renderInline(content, key)}
        </div>,
      );
    } else if (/^> /.test(line)) {
      blocks.push(
        <blockquote
          key={key}
          className="my-1 border-l-2 border-slate-500 pl-2 text-slate-400"
        >
          {renderCiteLine(line.slice(2), key)}
        </blockquote>,
      );
    } else if (/^---+$/.test(line)) {
      blocks.push(<hr key={key} className="my-2 border-slate-600" />);
    } else if (line.trim() === "") {
      blocks.push(<div key={key} className="h-1.5" />);
    } else {
      blocks.push(
        <p key={key} className="my-0.5 leading-relaxed">
          {renderCiteLine(line, key)}
        </p>,
      );
    }
  });
  flushList("md-final-list");

  return <div className={className}>{blocks}</div>;

  function renderCiteLine(line: string, key: string): ReactNode[] {
    const nodes: ReactNode[] = [];
    for (const part of splitCitations(line)) {
      if (typeof part === "string") {
        nodes.push(...renderInline(part, key));
      } else {
        const [, kind, id] = part.cite.match(/\[(Wiki|Doc):([^\[\]]+?)\]/)!;
        nodes.push(
          <button
            key={`${key}-cite-${id}`}
            type="button"
            title="点击查看引用原文"
            onClick={() => onCitationClick?.(part.cite)}
            className="mx-0.5 inline-flex items-center rounded border border-sky-500/60 bg-sky-500/10 px-1.5 py-[1px] align-baseline text-[11px] font-medium text-sky-300 hover:bg-sky-500/25"
          >
            {kind === "Wiki" ? "📖" : "📄"} {part.cite.slice(1, -1)}
          </button>,
        );
      }
    }
    return nodes;
  }
}

export { extractCitations };
