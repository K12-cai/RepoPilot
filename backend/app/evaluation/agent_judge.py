"""V2 semantic grading uses an independent request to the existing model service."""

import time
from pathlib import Path

from app.schemas.agent_evals import AgentEvalCase
from app.evaluation.agent_checks import check
from app.services.llm.client import LLMClient

RUBRIC_PATH = Path(__file__).with_name("agent_rubrics.md")
REPAIR_INSTRUCTION = """
本次只修正上一份评分中的格式问题，不重新执行任务，不改变评分标准。
format_repair.errors列出需要修正的section和criterion；只返回这些项目。
evidence_refs必须是非空数组，每项必须是allowed_evidence_refs中的单个完整标识；
fixture别名、PR编号、拼接的多个标识都不能作为引用。请根据原始actual重新定位依据，
不能仅删除非法引用来掩盖依据缺失。缺少判断材料仍用uncertain，引用能说明缺口的可见记录。
已经格式有效的评分由程序保留，不受本次返回影响。只输出JSON对象。
"""


def criteria(case: AgentEvalCase, snapshot: dict) -> tuple[dict, dict]:
    task = {"grounded": "回答依据不足", "request_coverage": "任务要求遗漏"}
    if case.expected_final.target_ref:
        task["target_correct"] = "目标对象错误"
    if case.expected_final.conclusion:
        task["conclusion_correct"] = "结论不符合事实"
    if case.expected_final.draft and case.expected_final.draft.exists:
        task["draft_content"] = "草稿内容不符合任务"
    process = case.expected_process
    trajectory = {"trajectory_reasonable": "执行过程不合理"} if (
        snapshot.get("executions") or process.required_tools or process.order_constraints
    ) else {}
    return task, trajectory


def _validate_response(raw, plans: dict, known_refs: set) -> tuple[dict, list]:
    """Validate each requested criterion; never accept an unknown reference."""
    accepted = {section: {} for section in plans}
    errors = []
    for section, plan in plans.items():
        supplied = raw.get(section) if isinstance(raw, dict) else None
        for name in plan:
            entries = [c for c in supplied if isinstance(c, dict) and c.get("criterion") == name] if isinstance(supplied, list) else []
            issues = []
            if len(entries) != 1:
                issues.append("criterion必须且只能出现一次")
            else:
                entry = entries[0]
                if not isinstance(entry.get("verdict"), str) or entry["verdict"] not in {"pass", "fail", "uncertain"}:
                    issues.append("verdict必须是pass/fail/uncertain")
                if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
                    issues.append("reason必须是非空字符串")
                refs = entry.get("evidence_refs")
                if not isinstance(refs, list) or not refs:
                    issues.append("evidence_refs必须是非空数组")
                elif any(not isinstance(r, str) or r not in known_refs for r in refs):
                    issues.append("evidence_refs含不在allowed_evidence_refs中的标识")
            if issues:
                errors.append({"section": section, "criterion": name, "issues": issues})
            else:
                accepted[section][name] = entry
    return accepted, errors


async def grade_task(case: AgentEvalCase, snapshot: dict, *, llm=None, enabled=True) -> dict:
    task, trajectory = criteria(case, snapshot)
    plans = {"task_checks": task, "trajectory_checks": trajectory}
    rubric = RUBRIC_PATH.read_text(encoding="utf-8")
    known_refs = {"final_answer", "initial_state", "new_drafts", "prefetch"}
    known_refs.update(c["call_id"] for c in snapshot.get("executions", []))
    known_refs.update(d["id"] for d in snapshot.get("new_drafts", []))
    payload = {"case": case.model_dump(mode="json"), "actual": snapshot,
               "required_task_criteria": list(task), "non_required_trajectory_criteria": list(trajectory),
               "allowed_evidence_refs": sorted(known_refs)}
    raw, error, attempts = {}, None, []
    accepted, errors = _validate_response(raw, plans, known_refs)
    started = time.perf_counter()
    if enabled:
        client = llm or LLMClient()
        for attempt in range(2):
            request_payload = payload
            prompt = rubric
            if attempt:
                request_payload = {**payload, "format_repair": {"previous_response": raw, "errors": errors}}
                prompt += "\n" + REPAIR_INSTRUCTION
            record = {"kind": "initial" if not attempt else "format_repair", "raw_response": None,
                      "validation_errors": [], "error": None}
            attempts.append(record)
            try:
                raw = await client.chat_json(prompt, request_payload)
                record["raw_response"] = raw
                missing_plans = {s: {n: label for n, label in plan.items() if n not in accepted[s]}
                                 for s, plan in plans.items()}
                repaired, errors = _validate_response(raw, missing_plans, known_refs)
                record["validation_errors"] = errors
                for section in plans:
                    accepted[section].update(repaired[section])
            except Exception as exc:
                error = record["error"] = f"{type(exc).__name__}: {exc}"
                break
            if not errors:
                break
    else:
        error = "Judge未启用：语义验收保留为未完成"

    def normalize(section, plan, required):
        result = []
        for name, label in plan.items():
            entry = accepted[section].get(name)
            row = check(f"judge.{name}", entry["verdict"] if entry else "uncertain", label,
                        group="task" if required else "trajectory", required=required,
                        evidence=entry["evidence_refs"] if entry else [])
            row["reason"] = entry["reason"] if entry else "Judge未返回可验证的完整判断"
            result.append(row)
        return result
    return {"task_checks": normalize("task_checks", task, True),
            "trajectory_checks": normalize("trajectory_checks", trajectory, False),
            "error": error, "model_calls": len(attempts), "attempts": attempts,
            "raw_response": raw,
            "latency_ms": round((time.perf_counter() - started) * 1000)}
