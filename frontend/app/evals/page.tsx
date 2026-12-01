"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  FileWarning,
  Gauge,
  GitCompareArrows,
  History,
  LoaderCircle,
  Play,
  RefreshCcw,
  SearchCheck
} from "lucide-react";

import { PageTitle, PrimaryButton } from "@/components/ui/card";
import { EvalNavigation } from "@/components/evals/navigation";
import { apiGet, apiPost } from "@/lib/api";
import type { Repository } from "@/lib/types";

type MetricDetail = {
  score: number | null;
  threshold: number;
  scored_cases: number;
};

type RetrievedSource = {
  id?: string;
  source_id?: string;
  source_type?: string;
  title?: string;
  score?: number;
};

type RagCaseResult = {
  id: string;
  question: string;
  reference?: string;
  response?: string;
  recall_at_k?: number | null;
  retrieval_error?: string;
  generation_error?: string;
  retrieved_contexts: string[];
  results?: RetrievedSource[];
  ragas?: { faithfulness?: number } | null;
  ragas_errors?: { faithfulness?: string };
  ragas_skipped_reason?: string | null;
};

type EvalSet = {
  id?: string;
  name?: string;
  label?: string;
  description?: string;
  source?: string;
  sha256?: string | null;
  case_count?: number | null;
};

type EvalResult = {
  kind?: string;
  status?: string;
  execution_status?: string;
  quality_status?: string;
  evaluation_complete?: boolean;
  passed?: boolean;
  run_mode?: string;
  rescore_of?: string | null;
  target?: { name?: string; repo_id?: string; execution?: string };
  evaluation_set?: EvalSet;
  pipeline?: { top_k?: number; protocol?: string };
  retrieval?: { recall_at_k?: number | null };
  progress?: {
    stage?: string;
    message?: string;
    current_case?: number;
    completed_cases?: number;
    total_cases?: number;
    updated_at?: string;
  };
  ragas?: {
    requested?: boolean;
    available?: boolean;
    complete?: boolean;
    passed?: boolean | null;
    version?: string | null;
    judge_model?: string | null;
    error?: string | null;
    case_errors?: number;
    metrics?: { faithfulness?: MetricDetail };
  };
  cases?: RagCaseResult[];
};

type EvalResponse = { eval_id: string; status: string; result: EvalResult };
type EvalHistoryItem = EvalResponse & { name: string; created_at?: string | null; metrics?: { retrieval_recall_at_k?: number; faithfulness?: number } };

type EvalSuite = {
  id: string;
  name: string;
  label: string;
  description: string;
  schema_version: number;
  case_count: number | null;
  sha256: string | null;
  source: "fixed";
  ready: boolean;
  missing_sources: string[];
  recommended: boolean;
};

type EvalComparison = {
  base_eval_id: string;
  candidate_eval_id: string;
  comparable: boolean;
  incompatibility_reasons: string[];
  metric_deltas: Array<{ name: string; base: number; candidate: number; delta: number }>;
  release_gate_passed: boolean;
};

type IssueDraftResponse = { draft_id: string; status: string; title: string };

const ACTIVE_STATUSES = new Set(["queued", "running"]);

const RAG_EVAL_KIND = "single_rag_ragas";
const METRIC_LABELS: Record<string, string> = {
  retrieval_recall_at_k: "Recall@K",
  faithfulness: "Faithfulness"
};

type ImportedCases = { name: string; cases: Record<string, unknown>[] };

function parseEvaluationFile(raw: string, name: string): ImportedCases {
  const value: unknown = JSON.parse(raw);
  const cases = Array.isArray(value)
    ? value
    : value && typeof value === "object" && "cases" in value
      ? value.cases
      : undefined;
  if (!Array.isArray(cases) || cases.length < 1 || cases.length > 100) {
    throw new Error("评测文件须包含 1 到 100 条用例，可提交 JSON 数组或带 cases 数组的对象。");
  }
  for (const [index, item] of cases.entries()) {
    if (!item || typeof item.question !== "string" || !item.question.trim()
      || typeof item.reference !== "string" || !item.reference.trim()) {
      throw new Error(`第 ${index + 1} 条用例需要 question 和 reference。`);
    }
  }
  return { name: name.replace(/\.json$/i, ""), cases };
}

export default function EvalsPage() {
  const [repos, setRepos] = useState<Repository[]>([]);
  const [repoId, setRepoId] = useState("");
  const [suites, setSuites] = useState<EvalSuite[]>([]);
  const [suiteId, setSuiteId] = useState("");
  const [imported, setImported] = useState<ImportedCases | null>(null);
  const [topK, setTopK] = useState(5);
  const [result, setResult] = useState<EvalResponse | null>(null);
  const [history, setHistory] = useState<EvalHistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [activeEvalId, setActiveEvalId] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [draftId, setDraftId] = useState("");
  const [baselineId, setBaselineId] = useState("");
  const [comparison, setComparison] = useState<EvalComparison | null>(null);
  const [comparing, setComparing] = useState(false);

  const loadHistory = useCallback(async (targetRepoId: string) => {
    const items = await apiGet<EvalHistoryItem[]>(`/api/evals?repo_id=${encodeURIComponent(targetRepoId)}&limit=100`).catch(() => []);
    return items.filter((item) => item.result.kind === RAG_EVAL_KIND).slice(0, 50);
  }, []);

  useEffect(() => {
    apiGet<Repository[]>("/api/repos")
      .then((items) => {
        setRepos(items);
        setRepoId(items[0]?.id || "");
      })
      .catch(() => setRepos([]));
  }, []);

  useEffect(() => {
    let cancelled = false;
    setError("");
    setNotice("");
    setDraftId("");
    setImported(null);
    setComparison(null);
    setBaselineId("");
    setResult(null);
    setActiveEvalId("");
    setLoading(false);
    setHistory([]);
    setSuites([]);
    setSuiteId("");
    if (!repoId) return;

    Promise.all([
      apiGet<EvalSuite[]>(`/api/evals/suites?repo_id=${encodeURIComponent(repoId)}`).catch(() => []),
      loadHistory(repoId)
    ]).then(([suiteItems, historyItems]) => {
      if (cancelled) return;
      setSuites(suiteItems);
      setHistory(historyItems);
      const recommended = suiteItems.find((item) => item.recommended && item.ready) || suiteItems.find((item) => item.ready);
      setSuiteId(recommended?.id || "");
      const active = historyItems.find((item) => ACTIVE_STATUSES.has(item.result.status || item.status));
      const latest = active || historyItems[0];
      if (latest) setResult(latest);
      if (active) {
        setActiveEvalId(active.eval_id);
        setLoading(true);
      }
    });
    return () => { cancelled = true; };
  }, [repoId, loadHistory]);

  useEffect(() => {
    if (!activeEvalId) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let failures = 0;

    async function poll() {
      try {
        const data = await apiGet<EvalResponse>(`/api/evals/${activeEvalId}`);
        if (cancelled) return;
        failures = 0;
        setResult(data);
        const nextStatus = data.result.status || data.status;
        if (ACTIVE_STATUSES.has(nextStatus)) {
          timer = setTimeout(poll, 2000);
          return;
        }
        const historyItems = await loadHistory(data.result.target?.repo_id || repoId);
        if (cancelled) return;
        setHistory(historyItems);
        setLoading(false);
        setActiveEvalId("");
      } catch (reason) {
        if (cancelled) return;
        failures += 1;
        if (failures < 3) {
          timer = setTimeout(poll, 2500);
          return;
        }
        setLoading(false);
        setActiveEvalId("");
        setError(`进度查询失败，后台任务可能仍在运行。刷新页面可以恢复。${reason instanceof Error ? ` ${reason.message}` : ""}`);
      }
    }

    void poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [activeEvalId, loadHistory, repoId]);

  const selectedSuite = suites.find((item) => item.id === suiteId);
  const status = result?.result.status || result?.status;
  const active = ACTIVE_STATUSES.has(status || "");
  const cases = result?.result.cases || [];
  const rescoreAvailable = Boolean(
    result && !active && cases.some((item) =>
      item.retrieved_contexts.length && item.response && !item.generation_error && item.ragas?.faithfulness == null
    )
  );

  const baselineOptions = useMemo(() => {
    if (!result) return [];
    return history.filter((item) => item.eval_id !== result.eval_id && !ACTIVE_STATUSES.has(item.result.status || item.status));
  }, [history, result]);

  useEffect(() => {
    if (!result || baselineId || !baselineOptions.length) return;
    const currentHash = result.result.evaluation_set?.sha256;
    const compatible = baselineOptions.find((item) => item.result.evaluation_set?.sha256 === currentHash);
    setBaselineId((compatible || baselineOptions[0])?.eval_id || "");
  }, [baselineId, baselineOptions, result]);

  function beginJob(data: EvalResponse, message: string) {
    setResult(data);
    setActiveEvalId(data.eval_id);
    setLoading(true);
    setError("");
    setNotice(message);
    setComparison(null);
    setBaselineId("");
  }

  async function importCases(file: File) {
    setImported(null);
    setError("");
    try {
      if (file.size > 2_000_000) throw new Error("评测文件不能超过 2 MB。");
      const next = parseEvaluationFile(await file.text(), file.name);
      setImported(next);
      setSuiteId("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "无法读取评测文件");
    }
  }

  async function runEval() {
    if (!repoId || (!suiteId && !imported)) {
      setError("请选择仓库，再导入自备评测用例或选择已配置的评测集。");
      return;
    }
    setLoading(true);
    setError("");
    setNotice("");
    setDraftId("");
    try {
      const data = await apiPost<EvalResponse>("/api/evals/rag/run", {
        name: `${imported?.name || suiteId}-${new Date().toISOString().slice(0, 19)}`,
        repo_id: repoId,
        ...(imported ? { cases: imported.cases } : { suite_id: suiteId }),
        run_judge: true,
        top_k: topK
      });
      beginJob(data, "评测任务已提交。");
    } catch (reason) {
      setLoading(false);
      setError(reason instanceof Error ? reason.message : "RAGAS 评测运行失败");
    }
  }

  async function rescoreEval() {
    if (!result || !rescoreAvailable) return;
    setLoading(true);
    setError("");
    try {
      const data = await apiPost<EvalResponse>(`/api/evals/${result.eval_id}/rescore`, {});
      beginJob(data, "已复用原问题、回答和证据，只重试异常或缺失的 Judge 指标。");
    } catch (reason) {
      setLoading(false);
      setError(reason instanceof Error ? reason.message : "异常指标重评分失败");
    }
  }

  async function createIssueDraft() {
    if (!result) return;
    setError("");
    setNotice("");
    try {
      const data = await apiPost<IssueDraftResponse>(`/api/evals/${result.eval_id}/issue-draft`, {});
      setDraftId(data.draft_id);
      setNotice(`已创建安全 Issue 草稿：${data.title}`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Issue 草稿创建失败");
    }
  }

  async function compareRuns() {
    if (!result || !baselineId) return;
    setComparing(true);
    setError("");
    try {
      const data = await apiGet<EvalComparison>(
        `/api/evals/compare?base_eval_id=${encodeURIComponent(baselineId)}&candidate_eval_id=${encodeURIComponent(result.eval_id)}`
      );
      setComparison(data);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "评测对比失败");
    } finally {
      setComparing(false);
    }
  }

  return (
    <>
      <PageTitle
        title="RAG 质量评测"
        description="每题执行一次 RAG 检索，先算来源级 Recall，再用同一批证据生成回答并评估 Faithfulness。"
      />
      <EvalNavigation active="rag" />

      <section className="grid gap-4 lg:grid-cols-[360px_minmax(0,1fr)]">
        <div className="rounded-md border border-line bg-white p-5">
          <div className="flex items-center gap-2 text-sm font-semibold text-ink">
            <Gauge className="h-4 w-4 text-teal-700" />评测配置
          </div>
          <label className="mt-4 block text-sm font-medium text-slate-700">
            仓库知识上下文
            <select className="mt-2 w-full rounded-md border border-line bg-white px-3 py-2 outline-none focus:border-teal-500 focus:ring-2 focus:ring-teal-100" value={repoId} disabled={loading} onChange={(event) => setRepoId(event.target.value)}>
              <option value="">请选择仓库</option>
              {repos.map((repo) => <option key={repo.id} value={repo.id}>{repo.full_name}</option>)}
            </select>
          </label>

          <label className="mt-4 block text-sm font-medium text-slate-700">
            导入评测用例
            <input className="mt-2 w-full rounded-md border border-line bg-white px-3 py-2 text-sm"
              type="file" accept=".json,application/json" disabled={loading || !repoId}
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = "";
                if (file) void importCases(file);
              }} />
          </label>
          <p className="mt-2 text-xs text-slate-500">
            每条填写 question 和 reference。要计算 Recall@K，再填写 expected_source_ids。
          </p>
          {imported && <p className="mt-2 text-sm text-teal-800">{imported.name} · {imported.cases.length} 条用例</p>}
          {suites.length > 0 && (
            <label className="mt-4 block text-sm font-medium text-slate-700">
            评测集
            <select className="mt-2 w-full rounded-md border border-line bg-white px-3 py-2 outline-none focus:border-teal-500 focus:ring-2 focus:ring-teal-100" value={suiteId} onChange={(event) => { setImported(null); setSuiteId(event.target.value); }}>
              <option value="">请选择评测集</option>
              {suites.map((suite) => (
                <option key={suite.id} value={suite.id} disabled={!suite.ready}>
                  {suite.label}{suite.recommended ? "（推荐）" : ""}{suite.ready ? "" : "（来源未就绪）"}
                </option>
              ))}
            </select>
          </label>
          )}

          {selectedSuite && (
            <div className="mt-3 rounded-md border border-teal-100 bg-teal-50 p-3 text-xs leading-5 text-teal-900">
              <div className="font-semibold">固定回归评测集</div>
              <p className="mt-1">{selectedSuite.description}</p>
              <div className="mt-2 text-[11px] opacity-80">
                {selectedSuite.case_count ?? 0} 条用例
                {selectedSuite.sha256 ? ` · Hash ${selectedSuite.sha256.slice(0, 12)}` : ""}
              </div>
              {!selectedSuite.ready && <p className="mt-2 text-rose-700">缺少来源：{selectedSuite.missing_sources.join("、")}</p>}
            </div>
          )}

          <label className="mt-4 block text-sm font-medium text-slate-700">
            Top-K
            <select className="mt-2 w-full rounded-md border border-line bg-white px-3 py-2" value={topK} onChange={(event) => setTopK(Number(event.target.value))}>
              {[3, 5, 8, 10].map((value) => <option key={value} value={value}>{value}</option>)}
            </select>
          </label>

          <div className="mt-5 space-y-2 text-sm text-slate-600">
            {["每题一次检索", "来源级 Recall@K", "Ragas Faithfulness", "保存逐题证据和评测版本"].map((label) => (
              <div key={label} className="flex items-center gap-2"><CheckCircle2 className="h-4 w-4 text-teal-600" />{label}</div>
            ))}
          </div>

          <PrimaryButton onClick={runEval} disabled={loading || !repoId || (!suiteId && !imported) || selectedSuite?.ready === false} className="mt-6 w-full gap-2">
            {loading ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {loading ? "后台任务运行中…" : "运行 RAG 评测"}
          </PrimaryButton>
        </div>

        <div className="min-w-0 rounded-md border border-line bg-white p-5">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line pb-4">
            <div>
              <div className="text-sm font-semibold text-ink">本次评测结果</div>
              <div className="mt-1 text-xs text-slate-500">
                {result
                  ? `Eval ${result.eval_id.slice(0, 8)} · ${result.result.evaluation_set?.label || "未记录评测集"} · Top-K ${result.result.pipeline?.top_k || "-"}`
                  : "运行后查看分数、回答和检索证据"}
              </div>
            </div>
            {result && <StatusGroup result={result.result} active={active} />}
          </div>

          {error && <div className="mt-4 rounded-md border border-rose-200 bg-rose-50 p-3 text-sm leading-6 text-rose-800">{error}</div>}
          {notice && (
            <div className="mt-4 rounded-md border border-sky-200 bg-sky-50 p-3 text-sm leading-6 text-sky-800">
              {notice}{draftId && <> · <Link href="/action-drafts" className="font-semibold underline">打开安全草稿</Link></>}
            </div>
          )}

          {active && result ? (
            <ProgressPanel progress={result.result.progress} runMode={result.result.run_mode} />
          ) : result ? (
            <>
              {result.result.ragas?.error && (
                <div className="mt-4 flex gap-2 rounded-md border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div><div className="font-semibold">评测运行异常</div><div className="mt-1 text-xs">{result.result.ragas.error}</div></div>
                </div>
              )}

              <div className="mt-4 flex flex-wrap gap-2">
                <button onClick={rescoreEval} disabled={!rescoreAvailable || loading} className="inline-flex items-center gap-2 rounded-md border border-sky-200 bg-sky-50 px-3 py-2 text-sm font-medium text-sky-800 transition hover:bg-sky-100 disabled:cursor-not-allowed disabled:opacity-40">
                  <RefreshCcw className="h-4 w-4" />仅重试异常评分
                </button>
                <button onClick={createIssueDraft} disabled={loading} className="inline-flex items-center gap-2 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm font-medium text-amber-800 transition hover:bg-amber-100 disabled:opacity-40">
                  <FileWarning className="h-4 w-4" />生成修复 Issue 草稿
                </button>
              </div>

              <div className="mt-4 grid gap-3 sm:grid-cols-3">
                <Summary label="检索 Recall@K" value={result.result.retrieval?.recall_at_k} />
                <MetricCard
                  label="Faithfulness"
                  description="最终回答是否忠于检索证据"
                  detail={result.result.ragas?.metrics?.faithfulness}
                />
                <Summary label="用例数" value={cases.length} suffix=" 条" />
              </div>
            </>
          ) : <div className="flex min-h-72 items-center justify-center text-sm text-slate-500">等待运行 RAG 评测</div>}
        </div>
      </section>

      {result && !active && cases.length > 0 && <CaseDiagnostics cases={cases} />}

      {result && !active && (
        <section className="mt-4 rounded-md border border-line bg-white p-5">
          <div className="flex items-center gap-2 font-semibold text-ink"><GitCompareArrows className="h-4 w-4 text-teal-700" />回归对比</div>
          <p className="mt-2 text-sm text-slate-600">选择一次历史运行作为基线。评测集 Hash、Judge、Ragas 和 Top-K 不一致时，系统会明确拒绝把结果当作严格对照。</p>
          <div className="mt-4 flex flex-col gap-2 sm:flex-row">
            <select className="min-w-0 flex-1 rounded-md border border-line bg-white px-3 py-2 text-sm" value={baselineId} onChange={(event) => { setBaselineId(event.target.value); setComparison(null); }}>
              <option value="">请选择基线运行</option>
              {baselineOptions.map((item) => <option key={item.eval_id} value={item.eval_id}>{item.name} · {item.created_at ? new Date(item.created_at).toLocaleString("zh-CN") : "-"}</option>)}
            </select>
            <button onClick={compareRuns} disabled={!baselineId || comparing} className="inline-flex items-center justify-center gap-2 rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white disabled:opacity-40">
              {comparing ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <GitCompareArrows className="h-4 w-4" />}生成对比
            </button>
          </div>
          {comparison && <ComparisonPanel comparison={comparison} />}
        </section>
      )}

      <section className="mt-4 rounded-md border border-line bg-white p-5">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 font-semibold text-ink"><History className="h-4 w-4 text-teal-700" />历史评测</div>
          <span className="text-xs text-slate-500">点击记录恢复完整结果</span>
        </div>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[760px] text-left text-sm">
            <thead className="border-b border-line text-xs text-slate-500"><tr><th className="pb-2 font-medium">运行</th><th className="pb-2 font-medium">评测集</th><th className="pb-2 font-medium">时间</th><th className="pb-2 font-medium">检索 Recall@K</th><th className="pb-2 font-medium">Faithfulness</th><th className="pb-2 font-medium">完整性</th><th className="pb-2 font-medium">质量</th></tr></thead>
            <tbody>
              {history.map((item) => {
                const metrics = item.metrics || {};
                const itemStatus = item.result.status || item.status;
                return (
                  <tr key={item.eval_id} className="cursor-pointer border-b border-line/70 transition hover:bg-panel" onClick={() => {
                    setResult({ eval_id: item.eval_id, status: item.status, result: item.result });
                    setComparison(null);
                    setBaselineId("");
                    setNotice("");
                    setDraftId("");
                    if (ACTIVE_STATUSES.has(itemStatus)) {
                      setActiveEvalId(item.eval_id);
                      setLoading(true);
                    }
                  }}>
                    <td className="py-3 font-medium text-ink">{item.name}</td>
                    <td className="py-3 text-slate-600">{item.result.evaluation_set?.label || "未记录"}</td>
                    <td className="py-3 text-slate-500">{item.created_at ? new Date(item.created_at).toLocaleString("zh-CN") : "-"}</td>
                    <Score value={metrics.retrieval_recall_at_k} />
                    <Score value={metrics.faithfulness} />
                    <td className="py-3">{ACTIVE_STATUSES.has(itemStatus) ? <RunningLabel /> : item.result.evaluation_complete ? <PassLabel text="完整" /> : <FailLabel text="不完整" />}</td>
                    <td className="py-3"><QualityLabel status={item.result.quality_status || (item.result.passed ? "passed" : "failed")} /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {history.length === 0 && <div className="py-6 text-sm text-slate-500">当前仓库暂无评测记录。</div>}
        </div>
      </section>
    </>
  );
}

function StatusGroup({ result, active }: { result: EvalResult; active: boolean }) {
  if (active) return <RunningLabel />;
  return (
    <div className="flex flex-wrap justify-end gap-2">
      {result.execution_status === "error"
        ? <FailLabel text="运行失败" />
        : <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700">运行完成</span>}
      <QualityLabel status={result.quality_status || (result.passed ? "passed" : "failed")} />
      {result.evaluation_complete
        ? <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700">评测完整</span>
        : <span className="rounded-full bg-rose-50 px-3 py-1 text-xs font-semibold text-rose-700">评测不完整</span>}
    </div>
  );
}

function QualityLabel({ status }: { status: string }) {
  if (status === "passed") return <PassLabel text="质量通过" />;
  if (status === "incomplete" || status === "partial" || status === "not_evaluated") return <span className="rounded-full bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-700">质量待判定</span>;
  return <FailLabel text="质量未通过" />;
}

function CaseDiagnostics({ cases }: { cases: RagCaseResult[] }) {
  const ordered = [...cases].sort((left, right) => Number(casePassed(left)) - Number(casePassed(right)));
  return (
    <section className="mt-4 rounded-md border border-line bg-white p-5">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 font-semibold text-ink"><SearchCheck className="h-4 w-4 text-teal-700" />逐题诊断</div>
        <span className="text-xs text-slate-500">失败用例优先排列，点击展开完整运行现场</span>
      </div>
      <div className="mt-4 space-y-3">
        {ordered.map((item) => {
          const passed = casePassed(item);
          const sources = item.results ?? [];
          const judgeError = item.ragas_errors?.faithfulness;
          return (
            <details key={item.id} className={`group rounded-md border ${passed ? "border-emerald-200" : "border-rose-200"} bg-white`} open={!passed}>
              <summary className="flex cursor-pointer list-none items-start justify-between gap-4 p-4">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2"><span className="font-semibold text-ink">{item.id}</span>{passed ? <PassLabel /> : <FailLabel />}{judgeError && <span className="rounded-full bg-violet-50 px-2 py-1 text-[11px] text-violet-700">Judge 异常</span>}</div>
                  <p className="mt-2 text-sm leading-6 text-slate-700">{item.question}</p>
                  <div className="mt-2 flex flex-wrap gap-2">
                    <ScoreChip label="Recall@K" value={item.recall_at_k ?? undefined} />
                    <ScoreChip label="Faithfulness" value={item.ragas?.faithfulness} />
                  </div>
                </div>
                <ChevronDown className="mt-1 h-5 w-5 shrink-0 text-slate-400 transition group-open:rotate-180" />
              </summary>
              <div className="border-t border-line px-4 pb-5 pt-4">
                <div className="grid gap-4 xl:grid-cols-2">
                  <TextPanel title="参考答案" content={item.reference || "未记录"} />
                  <TextPanel title="实际答案" content={item.response || "未生成答案"} />
                </div>

                {judgeError && (
                  <div className="mt-4 rounded-md border border-violet-200 bg-violet-50 p-3 text-xs text-violet-900">
                    <div className="font-semibold">Judge 错误</div>
                    <div className="mt-1">{judgeError}</div>
                  </div>
                )}

                {(item.retrieval_error || item.generation_error || item.ragas_skipped_reason) &&
                  <p className="mt-4 text-xs text-slate-600">{item.retrieval_error || item.generation_error || item.ragas_skipped_reason}</p>}

                <div className="mt-4">
                  <div className="rounded-md border border-line p-3">
                    <div className="text-xs font-semibold text-slate-700">检索来源 · {sources.length}</div>
                    <div className="mt-2 space-y-2">
                      {sources.map((source, index) => (
                        <div key={`${source.source_id || source.id}-${index}`} className="rounded bg-panel px-3 py-2 text-xs text-slate-700">
                          <span className="font-medium">{index + 1}. {source.title || source.source_id || "未知来源"}</span>
                          <span className="ml-2 text-slate-400">{source.source_type || "-"}{typeof source.score === "number" ? ` · ${source.score.toFixed(4)}` : ""}</span>
                        </div>
                      ))}
                      {!sources.length && <p className="text-xs text-slate-500">没有检索来源。</p>}
                    </div>
                  </div>
                </div>

                <details className="mt-4 rounded-md border border-line bg-panel p-3">
                  <summary className="cursor-pointer text-xs font-semibold text-slate-700">查看完整检索上下文 · {item.retrieved_contexts.length} 条</summary>
                  <div className="mt-3 space-y-2">
                    {item.retrieved_contexts.map((context, index) => <pre key={index} className="max-h-64 overflow-auto whitespace-pre-wrap rounded bg-white p-3 text-xs leading-5 text-slate-600">[{index + 1}] {context}</pre>)}
                  </div>
                </details>
              </div>
            </details>
          );
        })}
      </div>
    </section>
  );
}

function ComparisonPanel({ comparison }: { comparison: EvalComparison }) {
  return (
    <div className={`mt-4 rounded-md border p-4 ${comparison.comparable ? comparison.release_gate_passed ? "border-emerald-200 bg-emerald-50/50" : "border-amber-200 bg-amber-50/50" : "border-rose-200 bg-rose-50/50"}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="font-semibold text-ink">{comparison.comparable ? "评测配置可比" : "不能作为严格 A/B 对照"}</div>
        <span className={`rounded-full px-3 py-1 text-xs font-medium ${comparison.release_gate_passed ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"}`}>{comparison.release_gate_passed ? "回归门禁通过" : "回归门禁未通过"}</span>
      </div>
      {!!comparison.incompatibility_reasons.length && <p className="mt-2 text-sm text-rose-700">{comparison.incompatibility_reasons.join("；")}</p>}
      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[620px] text-left text-xs"><thead className="border-b border-line text-slate-500"><tr><th className="pb-2">指标</th><th className="pb-2">基线</th><th className="pb-2">候选</th><th className="pb-2">变化</th></tr></thead><tbody>{comparison.metric_deltas.filter((item) => Object.hasOwn(METRIC_LABELS, item.name)).map((item) => <tr key={item.name} className="border-b border-line/60"><td className="py-2 font-medium text-slate-700">{METRIC_LABELS[item.name] || item.name}</td><td className="py-2">{formatMetric(item.base)}</td><td className="py-2">{formatMetric(item.candidate)}</td><td className={`py-2 font-medium ${item.delta > 0 ? "text-emerald-700" : item.delta < 0 ? "text-rose-700" : "text-slate-500"}`}>{item.delta > 0 ? "+" : ""}{(item.delta * 100).toFixed(1)} pp</td></tr>)}</tbody></table>
      </div>
    </div>
  );
}

function ProgressPanel({ progress, runMode }: { progress?: EvalResult["progress"]; runMode?: string }) {
  const [now, setNow] = useState(() => Date.now());
  const completed = progress?.completed_cases || 0;
  const total = progress?.total_cases || 0;
  const percent = total > 0 ? Math.min(100, Math.round((completed / total) * 100)) : 8;
  const updated = progress?.updated_at ? new Date(progress.updated_at).toLocaleTimeString("zh-CN") : "刚刚";
  const updatedAt = progress?.updated_at ? new Date(progress.updated_at).getTime() : now;
  const stageSeconds = Math.max(0, Math.floor((now - updatedAt) / 1000));

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="flex min-h-72 items-center justify-center py-8">
      <div className="w-full max-w-xl rounded-md border border-sky-200 bg-sky-50/60 p-6">
        <div className="flex items-start gap-3">
          <LoaderCircle className="mt-0.5 h-5 w-5 shrink-0 animate-spin text-sky-700" />
          <div className="min-w-0 flex-1"><div className="font-semibold text-ink">{runMode === "rescore" ? "正在复用现场重试 Judge 指标" : "正在后台评测 RAG"}</div><p className="mt-2 text-sm leading-6 text-slate-600">{progress?.message || "后台任务正在启动。"}</p></div>
        </div>
        <div className="mt-5 h-2 overflow-hidden rounded-full bg-sky-100"><div className="h-full rounded-full bg-sky-600 transition-all duration-500" style={{ width: `${percent}%` }} /></div>
        <div className="mt-2 flex items-center justify-between text-xs text-slate-500"><span>{total > 0 ? `已完成 ${completed}/${total}` : "正在准备"}</span><span>阶段持续 {stageSeconds} 秒 · 更新于 {updated}</span></div>
        <div className="mt-4 rounded-md border border-sky-100 bg-white/80 p-3 text-xs leading-5 text-slate-600">{runMode === "rescore" ? "重评分复用已保存的回答和证据，不会重新检索或生成回答。" : "每道题检索一次，计算 Recall，再生成回答并评估 Faithfulness。"}</div>
      </div>
    </div>
  );
}

function MetricCard({ label, description, detail }: { label: string; description: string; detail?: MetricDetail }) {
  const score = detail?.score;
  const ok = detail != null && typeof score === "number" && score >= detail.threshold;
  const unavailable = typeof score !== "number";
  return (
    <div className={`rounded-md border p-3 ${unavailable ? "border-slate-200 bg-slate-50" : ok ? "border-emerald-200 bg-emerald-50/50" : "border-rose-200 bg-rose-50/60"}`}>
      <div className="flex items-center justify-between gap-2"><span className="text-xs font-medium text-slate-700">{label}</span>{unavailable ? <AlertTriangle className="h-4 w-4 text-slate-400" /> : ok ? <CheckCircle2 className="h-4 w-4 text-emerald-600" /> : <AlertTriangle className="h-4 w-4 text-rose-600" />}</div>
      <div className="mt-2 text-2xl font-semibold text-ink">{unavailable ? "—" : `${Math.round(score * 100)}%`}</div>
      <div className="mt-1 text-[11px] leading-4 text-slate-500">{description}</div>
      {detail && <div className="mt-2 text-[11px] text-slate-500">门槛 ≥ {Math.round(detail.threshold * 100)}% · {detail.scored_cases} 条</div>}
    </div>
  );
}

function TextPanel({ title, content }: { title: string; content: string }) {
  return <div className="rounded-md border border-line bg-panel p-3"><div className="text-xs font-semibold text-slate-700">{title}</div><div className="mt-2 whitespace-pre-wrap text-sm leading-6 text-slate-700">{content}</div></div>;
}

function ScoreChip({ label, value }: { label: string; value?: number }) {
  return <span className="rounded-full bg-slate-100 px-2 py-1 text-[10px] text-slate-600">{label} {typeof value === "number" ? `${Math.round(value * 100)}%` : "—"}</span>;
}

function Summary({ label, value, suffix = "%", digits = 0 }: { label: string; value?: number | null; suffix?: string; digits?: number }) {
  const display = typeof value === "number" ? `${(suffix === "%" ? value * 100 : value).toFixed(digits)}${suffix}` : "—";
  return <div className="rounded-md border border-line bg-white p-3"><div className="text-xs text-slate-500">{label}</div><div className="mt-1 text-xl font-semibold text-ink">{display}</div></div>;
}

function Score({ value }: { value?: number }) {
  return <td className="py-3 pr-4 font-medium text-slate-700">{typeof value === "number" ? `${Math.round(value * 100)}%` : "—"}</td>;
}

function PassLabel({ text = "通过" }: { text?: string }) {
  return <span className="rounded-full bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-700">{text}</span>;
}

function FailLabel({ text = "未通过" }: { text?: string }) {
  return <span className="rounded-full bg-rose-50 px-2.5 py-1 text-xs font-medium text-rose-700">{text}</span>;
}

function RunningLabel() {
  return <span className="rounded-full bg-sky-50 px-2.5 py-1 text-xs font-medium text-sky-700">运行中</span>;
}

function casePassed(item: RagCaseResult) {
  return !item.retrieval_error && !item.generation_error
    && item.recall_at_k !== 0 && item.ragas?.faithfulness != null && !item.ragas_errors?.faithfulness;
}

function formatMetric(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}
