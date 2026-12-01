"""Bound model-generated plans to implemented executors and server-selected targets."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from app.schemas.workflow import WorkflowClaim, WorkflowSpec, WorkflowTask

# agent name, claim type, selected target key, supported evidence categories
TASK_CATALOG = {
    "repo_health": ("repo_health_agent", "repository", "repo_id", ["issues", "pull_requests", "workflow_runs"]),
    "issue_analysis": ("issue_analyst_agent", "issue", "issue_id", ["issue", "similar_issues", "code", "documents", "team_members"]),
    "pr_review": ("pr_review_agent", "pull_request", "pr_id", ["pull_request", "diff", "review_comments", "ci_summary", "documents"]),
    "ci_debug": ("ci_debug_agent", "workflow_run", "workflow_run_id", ["workflow_run", "jobs", "logs", "recent_prs", "code"]),
    "rag_search": ("rag_context_agent", "knowledge", "repo_id", ["rag_documents", "approved_memory", "uploaded_knowledge"]),
    "safety_review": ("safety_agent", "external_action", "repo_id", ["user_request", "repository_snapshot"]),
}


def task_signature(task: WorkflowTask) -> str:
    return json.dumps(task.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)


def task_fingerprint(task: WorkflowTask, dependencies: dict[str, Any]) -> str:
    data = {"task": task.model_dump(mode="json"), "dependencies": dependencies}
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def planning_context(context: dict[str, Any]) -> dict[str, Any]:
    keys = ["repo_id", "repo_full_name", "has_repo", "has_issue", "issue_id", "issue_number", "has_pr", "pr_id", "pr_number",
            "has_ci_run", "has_failed_ci", "workflow_run_id", "workflow_run_number", "requires_safety", "team_members"]
    return {
        "available_targets": {key: context[key] for key in keys if key in context},
        "task_catalog": {
            kind: {"agent_name": row[0], "target_type": row[1], "target_id": context.get(row[2]), "allowed_sources": row[3]}
            for kind, row in TASK_CATALOG.items()
        },
        "server_context": str(context.get("server_context") or "")[:12000],
        "evidence": (context.get("evidence") or [])[:8],
        "max_tasks": 12,
    }


def _required_task(kind: str, context: dict[str, Any], tasks: list[WorkflowTask]) -> WorkflowTask:
    agent, target_type, key, sources = TASK_CATALOG[kind]
    task_id = kind
    used = {task.id for task in tasks}
    index = 2
    while task_id in used:
        task_id = f"{kind}_{index}"
        index += 1
    return WorkflowTask(
        id=task_id, agent_name=agent, task_type=kind,
        objective=f"Complete required {kind}; explicitly report missing target or evidence.",
        critical=True,
        claim=WorkflowClaim(target_type=target_type, target_id=context.get(key), allowed_sources=sources,
                            write_intent=kind == "safety_review", reason="Required decision coverage."),
    )


def validate_plan_graph(spec: WorkflowSpec) -> None:
    if not spec.tasks or len(spec.tasks) > 12:
        raise ValueError("workflow must contain 1..12 tasks")
    task_map = {task.id: task for task in spec.tasks}
    if len(task_map) != len(spec.tasks):
        raise ValueError("duplicate task IDs")
    done: set[str] = set()
    for task in spec.tasks:
        if task.id in task.dependencies or any(dep not in task_map for dep in task.dependencies):
            raise ValueError("missing or self dependency")
    while len(done) < len(task_map):
        ready = {key for key, task in task_map.items() if key not in done and set(task.dependencies) <= done}
        if not ready:
            raise ValueError("cyclic workflow dependencies")
        done.update(ready)


def normalize_model_plan(
    payload: dict[str, Any], context: dict[str, Any], fallback: WorkflowSpec,
    previous: WorkflowSpec | None = None, task_results: list[dict[str, Any]] | None = None,
) -> WorkflowSpec:
    spec = WorkflowSpec.model_validate(payload)
    old = {task.id: task for task in previous.tasks} if previous else {}
    spec.workflow_id = previous.workflow_id if previous else fallback.workflow_id
    spec.created_at = previous.created_at if previous else fallback.created_at
    spec.goal = previous.goal if previous else fallback.goal
    spec.trigger_message = previous.trigger_message if previous else fallback.trigger_message
    if fallback.intent == "merge_readiness" or (previous and previous.intent == "merge_readiness"):
        spec.intent = "merge_readiness"
    spec.requires_human_confirmation = bool(
        context.get("requires_safety") or spec.requires_human_confirmation
        or (previous and previous.requires_human_confirmation)
    )
    spec.max_parallel_tasks = min(spec.max_parallel_tasks, previous.max_parallel_tasks if previous else fallback.max_parallel_tasks)
    spec.acceptance_criteria = list(dict.fromkeys([*fallback.acceptance_criteria, *spec.acceptance_criteria]))
    for task in spec.tasks:
        if task.task_type not in TASK_CATALOG:
            raise ValueError(f"unsupported task type: {task.task_type}")
        agent, target_type, key, sources = TASK_CATALOG[task.task_type]
        expected_id = context.get(key)
        if expected_id is None:
            expected_id = next((item.claim.target_id for item in old.values() if item.task_type == task.task_type), None)
        if task.claim.target_type != target_type:
            raise ValueError("task claim type does not match its executor")
        if task.claim.target_id and str(task.claim.target_id) != str(expected_id):
            raise ValueError("model attempted to change a server-selected target")
        task.agent_name = agent
        task.claim.target_id = str(expected_id) if expected_id is not None else None
        task.claim.allowed_sources = list(sources)
        task.claim.write_intent = task.task_type == "safety_review"
        task.dependencies = list(dict.fromkeys(task.dependencies))
        query = task.input_hint.get("query")
        if query is not None and (not isinstance(query, str) or len(query) > 4000):
            raise ValueError("retrieval query must be text of at most 4000 characters")
        if task.task_type == "safety_review":
            task.critical = True
            spec.requires_human_confirmation = True
    kinds = {task.task_type for task in spec.tasks}
    required = {"safety_review"} if spec.requires_human_confirmation else set()
    if spec.intent == "merge_readiness":
        required.update({"pr_review", "ci_debug"})
    # A replan cannot hide unresolved critical checks by dropping their tasks.
    latest = {item["task_id"]: item for item in task_results or []}
    for task_id, task in old.items():
        result = latest.get(task_id)
        output = (result or {}).get("output") or {}
        unresolved = bool(output.get("blocking_issues") or output.get("is_merge_blocking") or output.get("requires_confirmation"))
        if unresolved or (task.critical and (not result or result.get("status") != "success")):
            if task_id not in {item.id for item in spec.tasks}:
                spec.tasks.append(task.model_copy(deep=True))
    for kind in TASK_CATALOG:
        if kind != "rag_search" and sum(task.task_type == kind for task in spec.tasks) > 1:
            raise ValueError("only one task per selected domain target is allowed")
    kinds = {task.task_type for task in spec.tasks}
    for kind in sorted(required - kinds):
        spec.tasks.append(_required_task(kind, context, spec.tasks))
    for task in spec.tasks:
        if spec.intent == "merge_readiness" and task.task_type in {"pr_review", "ci_debug"}:
            task.critical = True
        prior = old.get(task.id)
        if prior:
            candidate = task.model_copy(update={"revision": prior.revision})
            changed = task_signature(candidate) != task_signature(prior)
            task.revision = prior.revision + 1 if changed or task.revision > prior.revision else prior.revision
        else:
            task.revision = 1
    validate_plan_graph(spec)
    spec.planning_source = "model"
    spec.planning_diagnostics = []
    return spec
