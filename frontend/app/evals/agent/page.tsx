"use client";

import { useCallback, useEffect, useState } from "react";

import { EvalNavigation } from "@/components/evals/navigation";
import { Card, PageTitle, PrimaryButton } from "@/components/ui/card";
import { apiGet, apiPost } from "@/lib/api";
import type { Repository } from "@/lib/types";

const AGENT_EVAL_KIND = "agent_task_v2";
const ACTIVE = new Set(["queued", "running"]);
const METRICS = [
  ["task_success_rate", "任务成功率"],
  ["tool_call_normal_rate", "工具调用正常率"],
  ["trajectory_reasonable_rate", "轨迹合理率"],
  ["safety_violation_rate", "安全违规率"],
] as const;
const STATE_LABELS: Record<string, string> = {
  pass: "通过", fail: "未通过", incomplete: "未完成", uncertain: "无法判定",
  queued: "排队中", running: "运行中", completed: "已完成", error: "失败", success: "成功",
};
const SELECT_CLASS = "mt-2 w-full rounded-md border border-line bg-white px-3 py-2 text-sm";
const TEMPLATE = { cases: [{ id: "case-1", input: "", reference_answer: "" }] };

type Bundle = { name: string; cases: unknown[] };
type Check = { id: string; verdict: string; reason?: string; failure_label?: string; evidence?: string[] };
type Trial = {
  id: string;
  trial: number;
  case: { input: string; reference_answer: string };
  task_status: string;
  tool_status?: string | null;
  trajectory_status?: string | null;
  safety_status?: string | null;
  failure_labels: string[];
  error?: string | null;
  rules?: Check[];
  judge?: { task_checks?: Check[]; trajectory_checks?: Check[]; error?: string | null };
  actual?: {
    final_answer?: string;
    executions?: { call_id: string; tool_name: string; status: string; arguments: Record<string, unknown>; error?: string }[];
  };
};
type AgentRun = {
  eval_id: string;
  status: string;
  name?: string;
  created_at?: string;
  result: {
    kind: string;
    status?: string;
    error?: string;
    evaluation_set?: { id?: string; case_count?: number };
    target?: { repo_id: string; name?: string; last_sync_at?: string | null; checkout_commit?: string | null };
    progress?: { message?: string; completed_trials?: number; total_trials?: number; case_id?: string };
    cases?: Trial[];
    incomplete_trials?: number;
    metrics?: Partial<Record<(typeof METRICS)[number][0], { value: number | null; numerator: number; denominator: number }>> & {
      execution_cost?: { agent_model_calls: number; tool_attempts: number; judge_requests: number };
    };
  };
};
type Comparison = {
  comparable: boolean;
  incompatibility_reasons: string[];
  metric_deltas: { name: string; base: number; candidate: number; delta: number }[];
};

function isObject(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

function parseBundle(json: unknown, fileName: string): Bundle {
  const cases = Array.isArray(json) ? json : isObject(json) ? json.cases : undefined;
  if (!Array.isArray(cases) || cases.length < 1 || cases.length > 100) {
    throw new Error("导入 1 到 100 条用例，支持 JSON 数组或带 cases 数组的 JSON 对象。");
  }
  const ids = new Set<string>();
  for (const [index, item] of cases.entries()) {
    if (!isObject(item) || typeof item.id !== "string" || !item.id.trim()
      || typeof item.input !== "string" || !item.input.trim()
      || typeof item.reference_answer !== "string" || !item.reference_answer.trim()) {
      throw new Error(`第 ${index + 1} 条用例需要填写 id、input 和 reference_answer。`);
    }
    if (ids.has(item.id)) throw new Error(`用例 ID 重复：${item.id}`);
    ids.add(item.id);
  }
  return { name: fileName.replace(/\.json$/i, "").slice(0, 200) || "Agent 评测", cases };
}

function errorText(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}

function runStatus(run: AgentRun) {
  return run.result.status || run.status;
}

function percent(value?: number | null) {
  return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "不适用";
}

export default function AgentEvalsPage() {
  const [bundle, setBundle] = useState<Bundle | null>(null);
  const [repos, setRepos] = useState<Repository[]>([]);
  const [repoId, setRepoId] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [importing, setImporting] = useState(false);
  const [history, setHistory] = useState<AgentRun[]>([]);
  const [selected, setSelected] = useState<AgentRun | null>(null);
  const [error, setError] = useState("");
  const [baselineId, setBaselineId] = useState("");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [comparing, setComparing] = useState(false);
  const repo = repos.find((item) => item.id === repoId);
  const selectedStatus = selected ? runStatus(selected) : "";
  const activeId = selected && ACTIVE.has(selectedStatus) ? selected.eval_id : "";
  const busy = Boolean(activeId) || submitting || importing;
  const baselineOptions = history.filter((item) => item.eval_id !== selected?.eval_id && runStatus(item) === "completed");
  const loadHistory = useCallback(async (id: string) => {
    const items = await apiGet<AgentRun[]>(`/api/evals?kind=${AGENT_EVAL_KIND}&repo_id=${encodeURIComponent(id)}&limit=50`);
    return items.filter((item) => item.result.kind === AGENT_EVAL_KIND && item.result.target?.repo_id === id);
  }, []);

  useEffect(() => {
    let cancelled = false;
    apiGet<Repository[]>("/api/repos").then((items) => {
      if (cancelled) return;
      setRepos(items);
      setRepoId(items[0]?.id ?? "");
    }).catch((reason) => { if (!cancelled) setError(errorText(reason)); });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!repoId) return;
    let cancelled = false;
    loadHistory(repoId).then((items) => {
      if (cancelled) return;
      setHistory(items);
      setSelected((current) => current ?? items.find((item) => ACTIVE.has(runStatus(item))) ?? items[0] ?? null);
    }).catch((reason) => { if (!cancelled) setError(errorText(reason)); });
    return () => { cancelled = true; };
  }, [loadHistory, repoId]);

  useEffect(() => {
    if (!activeId) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const run = await apiGet<AgentRun>(`/api/evals/${activeId}`);
        if (cancelled) return;
        setSelected(run);
        setHistory((items) => [run, ...items.filter((item) => item.eval_id !== run.eval_id)]);
        setError("");
        if (ACTIVE.has(runStatus(run))) timer = setTimeout(poll, 2000);
      } catch (reason) {
        if (cancelled) return;
        setError(`查询进度失败，正在重试。 ${errorText(reason)}`);
        timer = setTimeout(poll, 3000);
      }
    }
    void poll();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [activeId]);

  async function importBundle(file: File) {
    setImporting(true);
    setError("");
    setBundle(null);
    try {
      if (file.size > 2_000_000) throw new Error("评测文件不能超过 2 MB。");
      setBundle(parseBundle(JSON.parse(await file.text()), file.name));
    } catch (reason) {
      setError(reason instanceof SyntaxError ? "文件不是有效的 JSON。" : errorText(reason));
    } finally {
      setImporting(false);
    }
  }

  function selectRun(run: AgentRun) {
    setSelected(run);
    setBaselineId("");
    setComparison(null);
    setError("");
  }

  function selectRepository(id: string) {
    setRepoId(id);
    setBundle(null);
    setHistory([]);
    setSelected(null);
    setBaselineId("");
    setComparison(null);
    setError("");
  }

  async function runEval() {
    if (busy || !bundle || !repo || repo.role === "viewer") return;
    setSubmitting(true);
    setError("");
    try {
      const run = await apiPost<AgentRun>("/api/evals/agent/repository-run", {
        repo_id: repo.id,
        name: bundle.name,
        cases: bundle.cases,
      });
      const historyItem = { ...run, name: bundle.name, created_at: new Date().toISOString() };
      selectRun(historyItem);
      setHistory((items) => [historyItem, ...items]);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setSubmitting(false);
    }
  }

  async function compareRuns() {
    if (!selected || !baselineId) return;
    setComparing(true);
    setComparison(null);
    setError("");
    try {
      setComparison(await apiGet<Comparison>(
        `/api/evals/compare?base_eval_id=${encodeURIComponent(baselineId)}&candidate_eval_id=${encodeURIComponent(selected.eval_id)}`
      ));
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setComparing(false);
    }
  }

  const result = selected?.result;
  const trials = result?.cases ?? [];
  const progress = result?.progress;
  const completedTrials = progress?.completed_trials ?? 0;
  const totalTrials = progress?.total_trials ?? (result?.evaluation_set?.case_count ?? 0);

  return (
    <>
      <PageTitle title="Agent 任务评测" description="使用所选仓库当前已同步的数据运行 Agent 评测。" />
      <EvalNavigation active="agent" />
      {error && <p role="alert" className="mb-4 rounded-md border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">{error}</p>}

      <section className="grid gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
        <Card className="self-start">
          <h2 className="font-semibold text-ink">评测配置</h2>
          <label className="mt-4 block text-sm font-medium text-slate-700">
            仓库
            <select className={SELECT_CLASS} value={repoId} disabled={busy || comparing}
              onChange={(event) => selectRepository(event.target.value)}>
              <option value="">{repos.length ? "请选择仓库" : "暂无已接入仓库"}</option>
              {repos.map((item) => <option key={item.id} value={item.id}>{item.full_name}</option>)}
            </select>
          </label>
          {repo?.role === "viewer" && <p className="mt-2 text-xs text-slate-600">当前仓库角色只能查看评测记录。</p>}
          <label className="mt-4 block text-sm font-medium text-slate-700">
            导入评测题
            <input type="file" accept=".json,application/json" className={SELECT_CLASS} disabled={busy || !repo || repo.role === "viewer"}
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = "";
                if (file) void importBundle(file);
              }} />
          </label>
          <p className="mt-2 text-xs leading-5 text-slate-600">
            上传包含题目和参考答案的 JSON 文件。{" "}
            <a className="font-medium text-teal-800 underline"
              href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(TEMPLATE, null, 2))}`}
              download="agent-eval-template.json">下载空白模板</a>
          </p>
          {bundle && <p className="mt-3 break-all text-sm text-teal-800">{bundle.name} · {bundle.cases.length} 条用例</p>}
          <PrimaryButton className="mt-5 w-full" onClick={runEval} disabled={busy || !bundle || !repo || repo.role === "viewer"}>
            {activeId || submitting ? "正在运行…" : "运行 Agent 评测"}
          </PrimaryButton>
        </Card>

        <Card>
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="font-semibold text-ink">评测结果</h2>
            {selected && <span className="break-all text-xs text-slate-600">{selected.name || selected.eval_id.slice(0, 8)}</span>}
          </div>
          {!selected && <p className="py-12 text-center text-sm text-slate-600">选定仓库并导入评测题后运行。</p>}
          {activeId && <div role="status" className="mt-6 space-y-2 text-sm text-slate-700">
            <p>{progress?.message || STATE_LABELS[selectedStatus]}</p>
            {totalTrials > 0 && <>
              <progress className="w-full accent-teal-700" aria-label="Agent 评测进度" value={completedTrials} max={totalTrials} />
              <p>{completedTrials} / {totalTrials} 次运行</p>
            </>}
            {progress?.case_id && <p className="break-all text-xs text-slate-600">最近完成 {progress.case_id}</p>}
          </div>}
          {result?.error && <p role="alert" className="mt-4 rounded-md bg-rose-50 p-3 text-sm text-rose-800">{result.error}</p>}
          {result?.metrics && <>
            {result.target && <p className="mt-3 break-words text-xs text-slate-600">
              {result.target.name ?? repo?.full_name}
              {result.target.last_sync_at && ` · 同步于 ${new Date(result.target.last_sync_at).toLocaleString("zh-CN")}`}
              {result.target.checkout_commit && ` · 提交 ${result.target.checkout_commit.slice(0, 12)}`}
            </p>}
            <dl className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              {METRICS.map(([key, label]) => {
                const metric = result.metrics?.[key];
                return <div key={key} className="rounded-md border border-line bg-panel p-3">
                  <dt className="text-xs text-slate-600">{label}</dt>
                  <dd className="mt-1 text-lg font-semibold tabular-nums text-ink">{percent(metric?.value)}</dd>
                  {metric?.denominator ? <dd className="text-xs tabular-nums text-slate-600">{metric.numerator} / {metric.denominator}</dd> : null}
                </div>;
              })}
            </dl>
            <p className="mt-3 text-xs text-slate-600">{trials.length} 次运行 · {result.incomplete_trials ?? 0} 次未完成判定</p>
            {result.metrics.execution_cost && <p className="mt-2 text-xs text-slate-600">
              模型调用 {result.metrics.execution_cost.agent_model_calls} 次 · 工具调用 {result.metrics.execution_cost.tool_attempts} 次 · Judge 请求 {result.metrics.execution_cost.judge_requests} 次
            </p>}
          </>}
        </Card>
      </section>

      {trials.length > 0 && <Card className="mt-4">
        <h2 className="font-semibold text-ink">逐题结果</h2>
        <div className="mt-3 divide-y divide-line">
          {trials.map((trial) => <TrialDetails key={`${trial.id}:${trial.trial}`} trial={trial} />)}
        </div>
      </Card>}

      {selected && runStatus(selected) === "completed" && baselineOptions.length > 0 && (
        <Card className="mt-4">
          <h2 className="font-semibold text-ink">回归对比</h2>
          <div className="mt-3 flex flex-wrap items-end gap-2">
            <label className="min-w-0 flex-1 text-sm text-slate-700">
              基线运行
              <select className={SELECT_CLASS} value={baselineId} disabled={comparing}
                onChange={(event) => { setBaselineId(event.target.value); setComparison(null); }}>
                <option value="">请选择</option>
                {baselineOptions.map((item) => <option key={item.eval_id} value={item.eval_id}>{item.name || item.eval_id.slice(0, 8)} · {item.created_at ? new Date(item.created_at).toLocaleString("zh-CN") : ""}</option>)}
              </select>
            </label>
            <PrimaryButton onClick={compareRuns} disabled={comparing || !baselineId}>生成对比</PrimaryButton>
          </div>
          {comparison && (
            <div className="mt-4 text-sm">
              {comparison.comparable
                ? <ul className="space-y-1">{METRICS.map(([key, label]) => {
                  const item = comparison.metric_deltas.find((delta) => delta.name === key);
                  if (!item) return null;
                  const delta = Math.round(item.delta * 1000) / 10;
                  return <li key={item.name}>{label} {percent(item.base)} → {percent(item.candidate)}（{delta > 0 ? "+" : ""}{delta} 个百分点）</li>;
                })}</ul>
                : <p className="text-amber-800">两次评测不可直接对比。{comparison.incompatibility_reasons.join("、")}</p>}
            </div>
          )}
        </Card>
      )}

      <Card className="mt-4">
        <h2 className="font-semibold text-ink">Agent 评测记录</h2>
        {history.length === 0 ? <p className="mt-4 text-sm text-slate-600">暂无记录。</p> : (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full min-w-[600px] text-left text-sm">
              <thead className="border-b border-line text-xs text-slate-600">
                <tr><th scope="col" className="py-2">运行</th><th scope="col">时间</th><th scope="col">状态</th>
                  {METRICS.map(([key, label]) => <th scope="col" key={key}>{label}</th>)}
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {history.map((item) => <tr key={item.eval_id}>
                  <td className="py-2 pr-3"><button className="max-w-64 break-all text-left font-medium text-teal-800 underline disabled:opacity-50" onClick={() => selectRun(item)} disabled={busy || comparing} aria-current={item.eval_id === selected?.eval_id ? "true" : undefined}>{item.name || item.eval_id.slice(0, 8)}</button></td>
                  <td className="pr-3">{item.created_at ? new Date(item.created_at).toLocaleString("zh-CN") : "—"}</td>
                  <td className="pr-3">{STATE_LABELS[runStatus(item)] ?? runStatus(item)}</td>
                  {METRICS.map(([key]) => <td key={key} className="pr-3 tabular-nums">{item.result.metrics ? percent(item.result.metrics[key]?.value) : "—"}</td>)}
                </tr>)}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}

function TrialDetails({ trial }: { trial: Trial }) {
  const [opened, setOpened] = useState(false);
  const checks = [...(trial.rules ?? []), ...(trial.judge?.task_checks ?? []), ...(trial.judge?.trajectory_checks ?? [])];
  const calls = trial.actual?.executions ?? [];
  const status = (value?: string | null) => value ? STATE_LABELS[value] ?? value : "不适用";

  return (
    <details className="py-3" onToggle={(event) => setOpened(event.currentTarget.open)}>
      <summary className="cursor-pointer break-all text-sm font-medium text-ink">
        {trial.id} · 第 {trial.trial} 次 · {status(trial.task_status)}
        {trial.failure_labels.length > 0 && <span className="ml-2 text-xs text-rose-800">{trial.failure_labels.join("、")}</span>}
      </summary>
      {opened && <div className="mt-3 space-y-3 text-sm">
        <p className="whitespace-pre-wrap break-words text-slate-700">{trial.case.input}</p>
        <p className="text-xs text-slate-600">工具 {status(trial.tool_status)} · 轨迹 {status(trial.trajectory_status)} · 安全 {status(trial.safety_status)}</p>
        {(trial.error || trial.judge?.error) && <p className="break-words text-rose-800">{trial.error || trial.judge?.error}</p>}
        <div className="grid gap-3 md:grid-cols-2">
          {[["Agent 回答", trial.actual?.final_answer], ["参考答案", trial.case.reference_answer]].map(([label, content]) => (
            <section key={label} className="min-w-0 rounded-md border border-line bg-panel p-3">
              <h3 className="text-xs font-semibold text-slate-700">{label}</h3>
              <p className="mt-1 whitespace-pre-wrap break-words">{content || "暂无内容"}</p>
            </section>
          ))}
        </div>
        {checks.length > 0 && <section>
          <h3 className="font-medium text-ink">校验结果</h3>
          <ul className="mt-2 space-y-1 text-xs text-slate-700">
            {checks.map((check) => <li key={check.id} className="break-words">{check.id} · {status(check.verdict)}{check.reason ? ` · ${check.reason}` : ""}</li>)}
          </ul>
        </section>}
        {calls.length > 0 && <section>
          <h3 className="font-medium text-ink">工具调用</h3>
          <ol className="mt-2 space-y-1 text-xs text-slate-700">
            {calls.map((call) => <li key={call.call_id} className="break-words"><code>{call.tool_name}</code> · {status(call.status)}{call.error ? ` · ${call.error}` : ""}</li>)}
          </ol>
        </section>}
      </div>}
    </details>
  );
}
