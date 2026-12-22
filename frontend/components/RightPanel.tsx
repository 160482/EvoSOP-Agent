"use client";

// components/RightPanel.tsx —— 右栏：Tab1 Wiki 目录（按业务域分组，可查看域子索引）与修订历史；
// Tab2 四层上下文 Token 占用、档位与窗口、前缀锁定进度条、生成指标
//
// v1.1：删除写死的四层配额常量，改读审计账单的 layer_quota_actual（配额随上下文档位变化）；
// 新增档位 / 有效预算 / 模型窗口、静态前缀（L0）与会话前缀（L0+L1）两根进度条、待折叠 tokens、
// 首 token 延迟与缓存命中；目录按域分组，域子索引按需拉取。

import { useEffect, useState } from "react";
import { Markdown } from "@/lib/markdown";
import { fetchDomainIndex, fetchWikiIndex } from "@/lib/api";
import type {
  ContextAudit,
  GenerationMetrics,
  WikiDomainIndexResponse,
  WikiDomainSummary,
  WikiEntryPreview,
  WikiEntryResponse,
  WikiIndexResponse,
} from "@/lib/types";

interface Props {
  audit: ContextAudit | null;
  metrics: GenerationMetrics | null;
  wiki: WikiIndexResponse | null;
  entry: WikiEntryResponse | null;
  entryLoading: boolean;
  openEntry: (topicId: string) => void;
  refreshWiki: () => void;
}

type Tab = "wiki" | "token";

const LAYER_META: Record<string, { label: string; color: string }> = {
  hot: { label: "热 Hot（L0：System + 根索引）", color: "bg-rose-500" },
  warm: { label: "温 Warm（Wiki 词条）", color: "bg-amber-500" },
  cold: { label: "冷 Cold（RAG 切片）", color: "bg-sky-500" },
  history: { label: "记忆 History（对话 + 工具轨迹，L1）", color: "bg-emerald-500" },
};

const fmt = (n: number) => n.toLocaleString();

export default function RightPanel(p: Props) {
  const [tab, setTab] = useState<Tab>("wiki");

  useEffect(() => {
    p.refreshWiki();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* Tab 切换 */}
      <div className="flex border-b border-line bg-panel">
        {(
          [
            ["wiki", "📚 Wiki 目录与修订历史"],
            ["token", "📊 Token 预算仪表盘"],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setTab(key)}
            className={`px-4 py-2 text-xs font-medium ${
              tab === key
                ? "border-b-2 border-sky-400 text-sky-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            {label}
          </button>
        ))}
        <button
          type="button"
          onClick={p.refreshWiki}
          className="ml-auto px-3 py-2 text-[11px] text-slate-500 hover:text-sky-300"
        >
          ⟳ 刷新
        </button>
      </div>

      {tab === "wiki" ? (
        <WikiTab
          wiki={p.wiki}
          entry={p.entry}
          entryLoading={p.entryLoading}
          openEntry={p.openEntry}
        />
      ) : (
        <TokenTab audit={p.audit} metrics={p.metrics} />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab 1：Wiki 目录（按业务域分组）+ 词条详情（当前生效规则 / 实战判例 / 修订历史）
// ---------------------------------------------------------------------------

interface DomainGroupData {
  domain: WikiDomainSummary | null; // null = 词条的 domain_id 不在注册表内
  entries: WikiEntryPreview[];
}

function groupByDomain(wiki: WikiIndexResponse): DomainGroupData[] {
  const byDomain = new Map<string, WikiEntryPreview[]>();
  for (const e of wiki.entries) {
    const list = byDomain.get(e.domain_id) ?? [];
    list.push(e);
    byDomain.set(e.domain_id, list);
  }
  const groups: DomainGroupData[] = wiki.domains.map((d) => ({
    domain: d,
    entries: byDomain.get(d.domain_id) ?? [],
  }));
  const known = new Set(wiki.domains.map((d) => d.domain_id));
  const orphans = [...byDomain.entries()]
    .filter(([id]) => !known.has(id))
    .flatMap(([, es]) => es);
  if (orphans.length) groups.push({ domain: null, entries: orphans });
  return groups;
}

function WikiTab({
  wiki,
  entry,
  entryLoading,
  openEntry,
}: {
  wiki: WikiIndexResponse | null;
  entry: WikiEntryResponse | null;
  entryLoading: boolean;
  openEntry: (topicId: string) => void;
}) {
  if (!wiki) {
    return (
      <div className="flex flex-1 items-center justify-center text-sm text-slate-500">
        正在加载知识库目录…（请确认后端已启动）
      </div>
    );
  }
  return (
    <div className="flex min-h-0 flex-1">
      {/* 目录：根索引 = 域路由表 + 全局红线；词条按域分组 */}
      <div className="min-h-0 w-[280px] shrink-0 overflow-y-auto border-r border-line">
        <p className="px-3 py-2 text-[11px] font-medium text-slate-500">
          Wiki 根索引（{wiki.domains.length} 个域 · {wiki.entries.length} 词条；根索引与各域子索引分别 ≤ 1,000
          tokens）
        </p>
        {wiki.redlines.length > 0 && (
          <div className="mx-2 mb-2 rounded border border-warn/30 bg-warn/5 px-2 py-1.5">
            <p className="text-[10px] font-semibold text-warn">全局红线</p>
            <ul className="mt-0.5 space-y-0.5">
              {wiki.redlines.map((r, i) => (
                <li key={i} className="text-[10px] leading-snug text-slate-400">
                  · {r}
                </li>
              ))}
            </ul>
          </div>
        )}
        {groupByDomain(wiki).map((g) => (
          <DomainGroup
            key={g.domain?.domain_id ?? "__orphan__"}
            group={g}
            entry={entry}
            openEntry={openEntry}
          />
        ))}
      </div>

      {/* 词条详情 */}
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">
        {entryLoading && <p className="text-xs text-slate-500">词条加载中…</p>}
        {!entryLoading && !entry && (
          <p className="mt-8 text-center text-xs text-slate-500">
            从左侧目录选择词条查看正文与修订历史
          </p>
        )}
        {!entryLoading && entry && (
          <div className="text-sm">
            <p className="text-base font-semibold text-sky-300">
              {entry.title}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              {entry.topic_id}｜域 {entry.domain_id || "-"}｜{entry.category}｜更新{" "}
              {entry.last_updated}｜租户 {entry.tenant_id}｜历史版本 {entry.history_versions}｜来源：
              {entry.active_sources.join("、")}
            </p>

            <h4 className="mt-4 text-xs font-semibold text-slate-300">
              当前生效规则
            </h4>
            <div className="rounded border border-line bg-black/20 p-3">
              <Markdown text={entry.current_rules} />
            </div>

            <h4 className="mt-4 text-xs font-semibold text-slate-300">
              实战判例（{entry.cases.length}）
            </h4>
            {entry.cases.length ? (
              <ul className="mt-1 space-y-1">
                {entry.cases.map((c, i) => (
                  <li
                    key={i}
                    className="rounded border border-line/60 bg-black/20 p-2 text-xs text-slate-300"
                  >
                    {c}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-1 text-[11px] text-slate-500">暂无判例（沉淀后生成）</p>
            )}

            <h4 className="mt-4 text-xs font-semibold text-warn">
              修订历史（已废止条款留档，{entry.revisions.length}）
            </h4>
            {entry.revisions.length ? (
              <ul className="mt-1 space-y-1">
                {entry.revisions.map((r, i) => (
                  <li
                    key={i}
                    className="rounded border border-warn/30 bg-warn/5 p-2 text-xs text-slate-400 line-through decoration-rose-400/70"
                  >
                    {r}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-1 text-[11px] text-slate-500">无废止留档</p>
            )}

            <h4 className="mt-4 text-xs font-semibold text-slate-300">
              词条 Markdown 原文
            </h4>
            <pre className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap rounded border border-line bg-black/30 p-2 text-[10px] leading-relaxed text-slate-500">
              {entry.markdown}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
}

/** 一个业务域分组：域名 / 范围 / 词条数，可展开收起；按钮拉取该域子索引（Router 看到的目录）。 */
function DomainGroup({
  group,
  entry,
  openEntry,
}: {
  group: DomainGroupData;
  entry: WikiEntryResponse | null;
  openEntry: (topicId: string) => void;
}) {
  const [open, setOpen] = useState(true);
  const [showIndex, setShowIndex] = useState(false);
  const [subIndex, setSubIndex] = useState<WikiDomainIndexResponse | null>(null);
  const [indexError, setIndexError] = useState("");
  const domain = group.domain;

  const toggleIndex = async () => {
    if (showIndex) {
      setShowIndex(false);
      return;
    }
    if (!domain) return;
    if (!subIndex) {
      try {
        setSubIndex(await fetchDomainIndex(domain.domain_id));
        setIndexError("");
      } catch (err) {
        setIndexError(err instanceof Error ? err.message : String(err));
      }
    }
    setShowIndex(true);
  };

  return (
    <div className="border-b border-line/50">
      <div className="flex items-start gap-1 bg-black/20 px-2 py-1.5">
        <button
          type="button"
          onClick={() => setOpen(!open)}
          className="min-w-0 flex-1 text-left"
          title={domain?.scope || "词条的 domain_id 不在域注册表内"}
        >
          <p className="truncate text-[11px] font-semibold text-sky-300">
            {open ? "▾" : "▸"} {domain?.name ?? "未分域"}
            <span className="ml-1 font-normal text-slate-500">
              {domain?.domain_id ?? "-"} · {group.entries.length} 词条
            </span>
          </p>
          {domain?.scope && (
            <p className="truncate text-[10px] text-slate-500">{domain.scope}</p>
          )}
        </button>
        {domain && (
          <button
            type="button"
            onClick={toggleIndex}
            className="shrink-0 rounded border border-line px-1.5 py-0.5 text-[10px] text-slate-400 hover:border-sky-400 hover:text-sky-300"
          >
            {showIndex ? "收起子索引" : "子索引"}
          </button>
        )}
      </div>
      {showIndex && domain && (
        <div className="border-b border-line/50 bg-black/30 px-2 py-1.5">
          {indexError ? (
            <p className="text-[10px] text-rose-400">子索引加载失败：{indexError}</p>
          ) : subIndex ? (
            <>
              <p className="text-[10px] text-slate-500">
                域子索引 _index.md（{fmt(subIndex.index_tokens)} tokens · 排序{" "}
                {subIndex.sort_order}）—— Router 命中本域时读到的目录
              </p>
              <pre className="mt-1 max-h-56 overflow-auto whitespace-pre-wrap rounded border border-line bg-black/30 p-2 text-[10px] leading-relaxed text-slate-400">
                {subIndex.index_md}
              </pre>
            </>
          ) : (
            <p className="text-[10px] text-slate-500">子索引加载中…</p>
          )}
        </div>
      )}
      {open &&
        group.entries.map((e) => (
          <button
            key={e.topic_id}
            type="button"
            onClick={() => openEntry(e.topic_id)}
            className={`block w-full border-b border-line/30 py-2 pl-5 pr-3 text-left hover:bg-black/20 ${
              entry?.topic_id === e.topic_id ? "bg-sky-500/10" : ""
            }`}
          >
            <p className="truncate text-xs font-medium text-slate-200">
              {e.title}
            </p>
            <p className="mt-0.5 truncate text-[10px] text-slate-500">
              {e.topic_id}｜{e.category}｜更新 {e.last_updated}
            </p>
            <p className="text-[10px] text-slate-600">
              判例 {e.case_count} · 废止留档 {e.revision_count}
            </p>
          </button>
        ))}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab 2：四层 Token 预算仪表盘（配额读账单）+ 前缀锁定 + 生成指标
// ---------------------------------------------------------------------------

const fmtMs = (ms: number | null) =>
  ms === null ? "—" : ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(2)} s`;

function PrefixBar({
  label,
  tokens,
  total,
  color,
  hint,
}: {
  label: string;
  tokens: number;
  total: number;
  color: string;
  hint: string;
}) {
  const ratio = total > 0 ? tokens / total : 0;
  return (
    <div className="mt-2">
      <div className="flex justify-between text-[11px]">
        <span className="text-slate-300">{label}</span>
        <span className="text-slate-500">
          {fmt(tokens)} tokens（占本轮提示 {(ratio * 100).toFixed(1)}%）
        </span>
      </div>
      <div className="mt-1 h-2 overflow-hidden rounded bg-slate-700/60">
        <div className={`h-full ${color}`} style={{ width: `${Math.min(100, ratio * 100)}%` }} />
      </div>
      <p className="mt-0.5 text-[10px] text-slate-600">{hint}</p>
    </div>
  );
}

function Metric({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div>
      <dt className="text-slate-500">{label}</dt>
      <dd className="font-medium text-slate-200">{value}</dd>
      {hint && <dd className="text-[10px] text-slate-600">{hint}</dd>}
    </div>
  );
}

function TokenTab({
  audit,
  metrics,
}: {
  audit: ContextAudit | null;
  metrics: GenerationMetrics | null;
}) {
  if (!audit) {
    return (
      <div className="flex flex-1 items-center justify-center px-6 text-center text-sm text-slate-500">
        发送一轮排障提问后，这里将实时展示 ContextAssembler 的四层预算账单
        <br />
        （配额随上下文档位变化：16k / 32k / 64k / 128k；温层未用满的配额让渡给冷层与记忆层）
      </div>
    );
  }
  const b = audit.layer_breakdown;
  const over = audit.total_tokens > audit.effective_budget;
  const pct = (used: number, quota: number) =>
    Math.min(100, (used / Math.max(quota, 1)) * 100);
  const usage = metrics?.usage ?? null;
  const cacheHit =
    usage === null
      ? "—"
      : usage.cached_tokens === null
        ? "供应商未报告"
        : `${fmt(usage.cached_tokens)} / ${fmt(usage.prompt_tokens)} 输入 tokens（${(
            (usage.cached_tokens / Math.max(usage.prompt_tokens, 1)) *
            100
          ).toFixed(0)}%）`;

  return (
    <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3 text-sm">
      {/* 档位、有效预算与窗口 */}
      <div className="flex flex-wrap items-baseline gap-2">
        <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[11px] font-semibold text-sky-300">
          档位 {audit.profile}
        </span>
        <span className="text-xs text-slate-400">本轮上下文总占用</span>
        <span className={`text-lg font-semibold ${over ? "text-rose-400" : "text-sky-300"}`}>
          {fmt(audit.total_tokens)}
        </span>
        <span className="text-xs text-slate-500">/ {fmt(audit.effective_budget)} tokens</span>
        <span
          className={`rounded px-1.5 py-0.5 text-[10px] ${
            over ? "bg-rose-500/20 text-rose-300" : "bg-emerald-500/15 text-emerald-300"
          }`}
        >
          {over ? "超预算" : "预算内"}
        </span>
      </div>
      <p className="mt-1 text-[11px] text-slate-500">
        有效预算 {fmt(audit.effective_budget)}
        {audit.tier_budget !== audit.effective_budget && `（档位名义预算 ${fmt(audit.tier_budget)}）`}
        {" ｜ "}模型窗口 {fmt(audit.model_window)} · 输出预留 {fmt(audit.output_reserve)} · 窗口可用容量{" "}
        {fmt(audit.window_capacity)}
      </p>

      {/* 四层进度条：配额读账单（含温层让渡后的实际可用配额） */}
      <div className="mt-4 space-y-3">
        {Object.entries(LAYER_META).map(([layer, meta]) => {
          const used = b[layer as keyof typeof b] ?? 0;
          const quota = audit.layer_quota_actual?.[layer] ?? 0;
          return (
            <div key={layer}>
              <div className="flex justify-between text-[11px]">
                <span className="text-slate-300">{meta.label}</span>
                <span className="text-slate-500">
                  {fmt(used)} / {quota > 0 ? `${fmt(quota)} tokens` : "—"}
                  {quota > 0 && used > quota && "（超出配额，已让渡）"}
                </span>
              </div>
              <div className="mt-1 h-2 overflow-hidden rounded bg-slate-700/60">
                <div
                  className={`h-full ${meta.color} transition-all`}
                  style={{ width: `${pct(used, quota)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* 前缀锁定 */}
      <div className="mt-5 rounded border border-line bg-black/20 p-3">
        <p className="text-xs font-semibold text-slate-300">
          前缀锁定（位于动态区之前、跨轮稳定的前缀）
        </p>
        <PrefixBar
          label="静态前缀 L0（系统提示 + 根索引）"
          tokens={audit.static_prefix_tokens}
          total={audit.total_tokens}
          color="bg-violet-500"
          hint={`跨会话、跨轮次不变，只随发版或域注册表变更 · sha ${audit.static_prefix_sha || "—"}`}
        />
        <PrefixBar
          label="会话前缀 L0 + L1（含对话历史区）"
          tokens={audit.session_prefix_tokens}
          total={audit.total_tokens}
          color="bg-indigo-500"
          hint={`两次淘汰之间稳定；观测被折叠的那一轮从过渡点起失效 · 保留最早轮次 ${
            audit.eviction_floor_turn || "—（无历史）"
          } · sha ${audit.session_prefix_sha || "—"}`}
        />
        <p className="mt-2 text-[11px] text-slate-500">
          待折叠：下一轮将有{" "}
          <span className={audit.mask_pending_tokens > 0 ? "text-warn" : "text-slate-400"}>
            {fmt(audit.mask_pending_tokens)} tokens
          </span>{" "}
          的原始工具观测被掩码折叠，这部分不承诺跨轮可复用。
        </p>
      </div>

      {/* 生成指标（done 事件；未生成或生成失败时不显示） */}
      {metrics && (
        <div className="mt-5 rounded border border-line bg-black/20 p-3">
          <p className="text-xs font-semibold text-slate-300">
            生成指标（末次尝试 {metrics.attempt} / 共 {metrics.attempts} 次）
          </p>
          <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-2 text-[11px]">
            <Metric
              label="首 token 延迟"
              value={fmtMs(metrics.first_token_ms)}
              hint="首个流式增量（含思考内容），近似预填充 + 排队"
            />
            <Metric
              label="首正文 token 延迟"
              value={fmtMs(metrics.ttft_ms)}
              hint="用户感知的等待，含推理耗时"
            />
            <Metric
              label="前缀缓存命中"
              value={cacheHit}
              hint="供应商/网关上报值（多副本路由下抖动大，0 不代表未命中）；效果硬门槛看线级前缀稳定率"
            />
            <Metric
              label="输出 tokens"
              value={`${fmt(metrics.output_tokens)}（累计 ${fmt(metrics.output_tokens_total)}）`}
              hint={
                usage?.reasoning_tokens != null
                  ? `其中推理 ${fmt(usage.reasoning_tokens)}`
                  : "供应商未单列推理 tokens"
              }
            />
          </dl>
        </div>
      )}

      {/* 掩码节省 */}
      <div className="mt-5 rounded border border-line bg-black/20 p-3">
        <p className="text-xs font-semibold text-emerald-300">
          观测掩码节省：{fmt(audit.saved_by_masking)} tokens
        </p>
        <p className="mt-1 text-[11px] text-slate-500">
          已折叠冗长工具观测 {audit.masked_tool_obs} 条（距当前轮 &gt; 2 轮且
          &gt; 300 tokens 的 ToolMessage 折叠为占位摘要）
        </p>
        {audit.truncated_items.length > 0 && (
          <div className="mt-2">
            <p className="text-[11px] font-medium text-warn">
              预算截断 {audit.truncated_items.length} 项：
            </p>
            <ul className="mt-1 space-y-0.5">
              {audit.truncated_items.map((t, i) => (
                <li key={i} className="text-[11px] text-slate-500">
                  [{t.layer}] {t.item_id}（-{fmt(t.dropped_tokens)} tokens）｜
                  {t.reason}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}
