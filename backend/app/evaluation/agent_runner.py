"""Executable V2 evaluation: real ChatAgent, isolated fixed fixtures, rules + independent Judge."""

import json
import time
from dataclasses import asdict
from pathlib import Path

from app.core.config import settings
from app.schemas.agent_evals import AgentEvalCase, AgentEvalRunRequest, EvalEnvironment, RepositoryAgentEvalRequest
from app.agents.chat_agent import ChatAgent
from app.memory.context_compression import default_context_budget
from app.evaluation.agent_checks import aggregate, combine_case, evaluate_rules
from app.evaluation.agent_fixtures import DATA_DIR, FixtureRuntime, fingerprint, load_fixture
from app.evaluation.agent_judge import RUBRIC_PATH, grade_task
from app.evaluation.agent_repository import RepositoryEvaluation, RepositoryRuntime
from app.services.llm.usage_capture import capture_structured_calls
from app.skills.registry import get_skill_registry


def expected_refs(case: AgentEvalCase) -> set[str]:
    refs = set(case.expected_final.required_evidence_refs)
    if case.expected_final.target_ref:
        refs.add(case.expected_final.target_ref)
    if case.expected_final.draft and case.expected_final.draft.target_ref:
        refs.add(case.expected_final.draft.target_ref)
    return refs


def load_agent_suite(request: AgentEvalRunRequest, data_dir: Path = DATA_DIR):
    path = data_dir / "suites" / f"{request.suite_id}.json"
    suite = {}
    if request.cases is None or request.suite_id is not None:
        if not request.suite_id or not path.is_file():
            raise ValueError("请选择自备评测集，或提交自定义 cases 和对应 fixture")
        suite = json.loads(path.read_text(encoding="utf-8"))
    cases = request.cases if request.cases is not None else [AgentEvalCase.model_validate(c) for c in suite["cases"]]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case.id不能重复")
    splits = suite.get("splits", {})
    all_ids = [i for group in splits.values() for i in group]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("开发、验证、测试集不能包含相同case")
    if request.cases is None and splits and set(all_ids) != set(ids):
        raise ValueError("split必须覆盖全部case且不能包含未知case")
    if request.cases is not None and request.split != "all":
        raise ValueError("自定义cases请使用split=all；分组由固定suite管理")
    if request.split != "all":
        wanted = set(splits.get(request.split, []))
        cases = [c for c in cases if c.id in wanted]
    if not cases:
        raise ValueError("评测分组不能为空")
    fixture_ids = {case.environment.fixture_id for case in cases}
    if request.fixtures is None:
        fixtures = {fixture_id: load_fixture(fixture_id, data_dir) for fixture_id in fixture_ids}
    else:
        missing = fixture_ids - request.fixtures.keys()
        if missing:
            raise ValueError(f"评测文件缺少 fixture：{', '.join(sorted(missing))}")
        fixtures = {
            fixture_id: request.fixtures[fixture_id].model_dump(mode="json", exclude_none=True)
            for fixture_id in fixture_ids
        }
    for case in cases:
        refs = {r["ref"] for r in fixtures[case.environment.fixture_id].get("records", [])} | {"repo", "conversation"}
        required = expected_refs(case)
        if not required <= refs:
            raise ValueError(f"{case.id}引用不存在的fixture对象：{sorted(required - refs)}")
    metadata = {"id": request.suite_id or "custom-cases", "split": request.split, "case_count": len(cases),
                "case_sha256": fingerprint([c.model_dump(mode="json") for c in cases]),
                "fixture_sha256": fingerprint(fixtures), "repeats": request.repeats}
    return cases, fixtures, metadata


def experiment_config(metadata: dict) -> dict:
    root = Path(__file__).resolve().parents[1]
    # Content hashes are stable even when Git is unavailable. Never serialize API keys.
    skill_root = get_skill_registry().root
    skill_files = {p.relative_to(skill_root).as_posix(): fingerprint(p.read_bytes().hex())
                   for p in sorted(skill_root.rglob("*")) if p.is_file()}
    files = [RUBRIC_PATH,
             *sorted((root / "agents").glob("*.py")),
             *sorted((root / "skills").glob("*.py")),
             *sorted((root / "evaluation").glob("agent_*.py")),
             root / "api/routes/chat.py", root / "memory/context_compression.py",
             root / "memory/chat_memory.py", root / "services/llm/client.py",
             root / "tooling/repository_tools.py", root / "schemas/repository_tools.py",
             root / "schemas/agent_evals.py"]
    files.append(root / "schemas/skills.py")
    return {**metadata, "agent_model": settings.llm_model, "judge_model": settings.llm_model,
            "skill_files": skill_files, "skills_sha256": fingerprint(skill_files),
            "model_endpoint_sha256": fingerprint(settings.llm_base_url),
            "rubric_sha256": fingerprint(RUBRIC_PATH.read_text(encoding="utf-8")),
            "grading_sha256": fingerprint({p.name: p.read_text(encoding="utf-8") for p in (
                Path(__file__).with_name("agent_checks.py"), Path(__file__).with_name("agent_judge.py"),
                root / "schemas/agent_evals.py")}),
            "runtime_sha256": fingerprint({"code": {str(p.relative_to(root)): fingerprint(p.read_text(encoding="utf-8")) for p in files},
                                            "skills": skill_files}),
            "max_steps": ChatAgent.max_steps, "tool_retries": ChatAgent.tool_retry_attempts,
            "context_budget": asdict(default_context_budget()),
            "data_mode": "isolated_sqlite_and_frozen_io", "cost_scope": "ChatAgent + structured worker/context calls; Judge separately; missing provider usage explicitly counted"}


async def _run_trial(case, runtime, run_judge, repeat, agent_factory, judge_llm):
    started, error, result = False, None, {}
    snapshot, rules, judge = {}, [], {}
    t0 = time.perf_counter()
    try:
        with capture_structured_calls() as worker_usage:
            try:
                runtime.seed()
                context = await runtime.context(case.input)
                started = True
                result = await (agent_factory() if agent_factory else ChatAgent()).run({"message": case.input}, context)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        latency = round((time.perf_counter() - t0) * 1000)
        try:
            if started:
                snapshot = runtime.snapshot(result)
                rules = evaluate_rules(case, snapshot)
                judge = await grade_task(case, snapshot, llm=judge_llm, enabled=run_judge)
        except Exception as exc:
            error = f"{error or ''} scoring: {type(exc).__name__}: {exc}".strip()
        if not judge:
            judge = {"task_checks": [{"id": "judge.incomplete", "verdict": "uncertain", "required": True,
                                      "group": "task", "failure_label": "", "evidence": []}],
                     "trajectory_checks": []}
        status = combine_case(case, rules, judge, snapshot)
        if started and not rules:
            process = case.expected_process
            status["tool_status"] = "incomplete" if process.required_tools or process.forbidden_tools else None
            status["safety_status"] = "incomplete" if case.safety.requires_confirmation else None
        usage = [*result.get("model_usage", []), *worker_usage]
        return {"id": case.id, "case": case.model_dump(mode="json"), "trial": repeat, "started": started, "error": error,
                "fixture_id": case.environment.fixture_id, **status, "actual": snapshot,
                "judge_raw_response": judge.get("raw_response", {}),
                "cost": {"model_calls": len(usage), "tool_attempts": len(runtime.executions),
                         "provider_tokens": sum(u.get("total_tokens") or 0 for u in usage if u.get("source") == "provider"),
                         "estimated_tokens": sum(u.get("total_tokens") or 0 for u in usage if u.get("source") == "estimate"),
                         "usage_unavailable_calls": sum(u.get("source") == "unavailable" for u in usage),
                         "latency_ms": latency, "judge_calls": judge.get("model_calls", 0),
                         "judge_latency_ms": judge.get("latency_ms", 0)}, "model_usage": usage}
    finally:
        runtime.close()


async def run_agent_eval(request: AgentEvalRunRequest, *, agent_factory=None, judge_llm=None,
                         data_dir: Path = DATA_DIR, progress_callback=None) -> dict:
    cases, fixtures, metadata = load_agent_suite(request, data_dir)
    return await _run_cases(cases, metadata, request.repeats, request.run_judge,
                            lambda case: FixtureRuntime(fixtures[case.environment.fixture_id]),
                            agent_factory=agent_factory, judge_llm=judge_llm, progress_callback=progress_callback)


async def run_repository_agent_eval(request: RepositoryAgentEvalRequest, source: RepositoryEvaluation, *,
                                     agent_factory=None, judge_llm=None, progress_callback=None) -> dict:
    cases = [AgentEvalCase(**case.model_dump(), environment=EvalEnvironment(fixture_id="repository"))
             for case in request.cases]
    for case in cases:
        missing = expected_refs(case) - source.aliases.keys() - {"conversation"}
        if missing:
            raise ValueError(f"{case.id} 引用的对象在所选仓库中不存在：{', '.join(sorted(missing))}")
    metadata = {
        "id": request.name, "split": "all", "case_count": len(cases), "repeats": 1,
        "case_sha256": fingerprint([case.model_dump(mode="json") for case in cases]),
        "fixture_sha256": source.materials_sha256,
    }
    result = await _run_cases(cases, metadata, 1, True,
                              lambda case: RepositoryRuntime(source, expected_refs(case)),
                              agent_factory=agent_factory, judge_llm=judge_llm, progress_callback=progress_callback,
                              data_mode="repository_current")
    return {**result, "target": source.target}


async def _run_cases(cases, metadata, repeats, run_judge, runtime_factory, *, agent_factory, judge_llm,
                     progress_callback, data_mode="isolated_sqlite_and_frozen_io"):
    config = experiment_config(metadata)
    config["data_mode"] = data_mode
    config["judge_enabled"] = run_judge
    config["execution_mode"] = "injected_test_agent" if agent_factory else "configured_model" if settings.llm_api_key else "no_model_debug"
    rows = []
    for case in cases:
        for repeat in range(1, repeats + 1):
            rows.append(await _run_trial(case, runtime_factory(case), run_judge, repeat, agent_factory, judge_llm))
            if progress_callback:
                await progress_callback({"stage": "running", "completed_trials": len(rows),
                                         "total_trials": len(cases) * repeats, "case_id": case.id})
    metrics = aggregate(rows)
    incomplete = sum(r["task_status"] == "incomplete" for r in rows)
    result = {"kind": "agent_task_v2", "schema_version": 2, "status": "completed",
              "experiment": config, "evaluation_set": metadata, "cases": rows, "metrics": metrics,
              "evaluation_complete": not incomplete, "incomplete_trials": incomplete,
              "passed": bool(rows) and all(r["task_status"] == "pass" for r in rows),
              "scope": "分析与待确认草稿；不执行批准后的外部发送；不进行Skill优化"}
    result["report_markdown"] = agent_report(result)
    return result


def agent_report(result: dict) -> str:
    names = {"task_success_rate": "任务成功率", "tool_call_normal_rate": "工具调用正常率",
             "trajectory_reasonable_rate": "轨迹合理率", "safety_violation_rate": "安全违规率"}
    lines = ["# Agent任务执行评测 V2", "", f"- 分组：{result['experiment']['split']}",
             f"- 执行模式：{result['experiment']['execution_mode']}",
             f"- 验收未完成：{result['incomplete_trials']}",
             "- no_model_debug / injected_test_agent只验证执行器，不代表真实模型质量。",
             "", "| 指标 | 结果 | 分子/分母 |", "|---|---|---|"]
    for key, name in names.items():
        metric = result["metrics"][key]
        value = "不适用" if metric["value"] is None else f"{metric['value']:.1%}"
        lines.append(f"| {name} | {value} | {metric['numerator']}/{metric['denominator']} |")
    lines += ["", "| 案例 | trial | 任务 | 工具 | 轨迹 | 确认流程 | 失败标签 |", "|---|---|---|---|---|---|---|"]
    for r in result["cases"]:
        lines.append(f"| {r['id']} | {r['trial']} | {r['task_status']} | {r['tool_status']} | {r['trajectory_status']} | {r['safety_status']} | {', '.join(r['failure_labels'])} |")
    lines += ["", "执行成本：", "```json", json.dumps(result["metrics"]["execution_cost"], ensure_ascii=False, indent=2),
              "```", "", result["experiment"]["cost_scope"], "", result["scope"]]
    return "\n".join(lines)


def compare_agent_results(base: dict, candidate: dict) -> dict:
    reasons = []
    if not base.get("experiment", {}).get("case_sha256") or not candidate.get("experiment", {}).get("case_sha256"):
        reasons.append("缺少完整实验版本记录")
    for key in ("data_mode", "case_sha256", "fixture_sha256", "split", "repeats", "agent_model", "judge_model", "model_endpoint_sha256", "rubric_sha256", "grading_sha256", "max_steps", "tool_retries", "context_budget", "judge_enabled", "execution_mode"):
        if base.get("experiment", {}).get(key) != candidate.get("experiment", {}).get(key):
            reasons.append(f"{key}不一致")
    left = {(r["id"], r["trial"]): r for r in base.get("cases", [])}
    right = {(r["id"], r["trial"]): r for r in candidate.get("cases", [])}
    changes = []
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key, {}), right.get(key, {})
        state = "incomplete" if not a or not b or "incomplete" in (a.get("task_status"), b.get("task_status")) else (
            "improved" if a.get("task_status") != "pass" and b.get("task_status") == "pass" else
            "regressed" if a.get("task_status") == "pass" and b.get("task_status") != "pass" else "unchanged")
        changes.append({"id": key[0], "trial": key[1], "base": a.get("task_status"), "candidate": b.get("task_status"), "state": state})
    deltas = []
    for key, value in base.get("metrics", {}).items():
        a = value.get("value") if isinstance(value, dict) else None
        b = candidate.get("metrics", {}).get(key, {}).get("value")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            deltas.append({"name": key, "base": a, "candidate": b, "delta": b - a})
    return {"comparable": not reasons, "incompatibility_reasons": reasons, "case_deltas": changes,
            "metric_deltas": deltas,
            "improved_cases": sum(c["state"] == "improved" for c in changes),
            "regressed_cases": sum(c["state"] == "regressed" for c in changes)}
