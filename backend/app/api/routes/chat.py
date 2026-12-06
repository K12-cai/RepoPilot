import uuid
import json
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
from typing import Any
from contextlib import aclosing

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, selectinload

from app.services.permissions import actor_id, owned_conversations, repo_ids_for, require_owned_conversation, require_repo
from app.core.config import settings
from app.rag.source_policy import RAG_SOURCE_TYPES
from app.memory.context_compression import ContextBudgetError, dumps_compact, estimate_tokens
from app.db.models import ConversationMemory, ActionDraft, AgentRun, AgentTaskRun, AgentWorkflowRun, ChatMessage, Conversation, Document, Issue, PullRequest, Repository, WorkflowRun
from app.db.session import get_db
from app.schemas.chat import ChatHistoryMessage, ChatPlanExecuteRequest, ChatRequest, ChatResponse, PromptRecommendationRequest, PromptRecommendationResponse
from app.agents.ci_debug_agent import CIDebugAgent
from app.agents.chat_agent import ChatAgent, encode_sse
from app.agents.issue_agent import IssueAgent
from app.agents.planner_agent import PlannerAgent
from app.agents.pr_review_agent import PRReviewAgent
from app.agents.recommendation_agent import RecommendationAgent
from app.agents.report_agent import ReportAgent
from app.agents.safety_agent import SafetyAgent
from app.agents.workflow_orchestrator import WorkflowOrchestrator
from app.memory.chat_memory import ContextAssembler, EvidenceStore, MessageStore, ProgressiveContextManager, SessionSealer
from app.tooling.code_search import query_terms, search_checkout_code
from app.memory.conversations import ensure_conversation, touch_conversation
from app.memory.memory_policy import current_memory_clause
from app.memory.memory_hub import record_recall_event
from app.tooling.mcp_client import StdioMcpClient
from app.schemas.repository_tools import RagSearchArgs
from app.rag.knowledge_base import retrieve_knowledge
from app.rag.vector_store import add_document
from app.schemas.workflow import WorkflowSpec, WorkflowTask, WorkflowTaskResult
from app.skills import get_skill_registry
from app.skills.runtime import load_skill_tool, task_context
from app.services.permissions import ensure_demo_user, write_audit_log
from app.tooling.tool_outputs import READ_TOOL_OUTPUT, ToolOutputStore
from app.tooling.repository_tools import (
    RepositoryTools, TargetResolutionError, ci_matches_pr, issue_payload, pr_payload, run_payload, merge_request,
)
from app.db.models import ChatExecution
from app.services.chat_checkpoints import ChatToolResultStore, chat_execution_lock, open_checkpointer, snapshot_context

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parents[4]
BACKEND_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".next",
    ".nuxt",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    "coverage",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
WORKSPACE_SECRET_FILENAMES = {".env", ".env.local", ".env.production", ".npmrc", ".pypirc"}
WORKSPACE_TEXT_FILENAMES = {"Dockerfile", "Makefile", "README", "LICENSE", "package.json", "requirements.txt", "pyproject.toml"}
WORKSPACE_TEXT_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".json",
    ".md",
    ".mdx",
    ".txt",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".sql",
    ".sh",
    ".ps1",
    ".bat",
    ".cmd",
    ".html",
    ".css",
    ".scss",
}


@router.get("/workflow-runs")
async def list_workflow_runs(
    repo_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    query = db.query(AgentWorkflowRun)
    if actor_id(db):
        query = query.filter(AgentWorkflowRun.repo_id.in_(repo_ids_for(db)), AgentWorkflowRun.conversation_id.in_(owned_conversations(db)))
    if repo_id is not None:
        require_repo(db, repo_id)
        query = query.filter(AgentWorkflowRun.repo_id == repo_id)
    rows = query.order_by(AgentWorkflowRun.created_at.desc()).limit(limit).all()
    workflow_ids = [row.id for row in rows]
    tasks = (
        db.query(AgentTaskRun)
        .filter(AgentTaskRun.workflow_id.in_(workflow_ids))
        .order_by(AgentTaskRun.started_at.asc(), AgentTaskRun.task_id.asc())
        .all()
        if workflow_ids
        else []
    )
    tasks_by_workflow: dict[uuid.UUID, list[AgentTaskRun]] = {}
    for task in tasks:
        tasks_by_workflow.setdefault(task.workflow_id, []).append(task)
    return [
        {
            "id": str(row.id),
            "repo_id": str(row.repo_id) if row.repo_id else None,
            "conversation_id": str(row.conversation_id) if row.conversation_id else None,
            "goal": row.goal,
            "status": row.status,
            "spec": row.spec_json or {},
            "observation": row.observation_json or {},
            "final_answer": row.final_answer,
            "metrics": row.metrics or {},
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "completed_at": row.completed_at.isoformat() if row.completed_at else None,
            "tasks": [
                {
                    "id": str(task.id),
                    "task_id": task.task_id,
                    "agent_name": task.agent_name,
                    "task_type": task.task_type,
                    "status": task.status,
                    "summary": str((task.result_json or {}).get("summary") or ""),
                    "error": task.error,
                    "started_at": task.started_at.isoformat() if task.started_at else None,
                    "completed_at": task.completed_at.isoformat() if task.completed_at else None,
                }
                for task in tasks_by_workflow.get(row.id, [])
            ],
        }
        for row in rows
    ]


@router.get("/history", response_model=list[ChatHistoryMessage])
async def chat_history(
    repo_id: uuid.UUID = Query(...),
    conversation_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    before_message_id: uuid.UUID | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    _repo_or_404(db, repo_id)
    conversation = ensure_conversation(db, repo_id, conversation_id)
    conversation_id = conversation.id
    db.commit()
    rows = [
        item
        for item in MessageStore(db).timeline(
            repo_id,
            conversation_id,
            limit=limit,
            before_message_id=before_message_id,
        )
        if item.role in {"user", "assistant"}
    ]
    return [
        {
            "id": str(item.id),
            "conversation_id": str(item.conversation_id) if item.conversation_id else None,
            "role": item.role,
            "content": item.content,
            "route": item.route,
            "tool_calls": item.tool_calls or [],
            "agent_events": (item.meta or {}).get("agent_events", []),
            "compression_stats": (item.meta or {}).get("compression_stats", {}),
            "progressive_compaction": (item.meta or {}).get("progressive_compaction", {}),
            "model_usage": (item.meta or {}).get("model_usage", []),
            "context_diagnostics": (item.meta or {}).get("context_diagnostics", {}),
            "created_at": item.created_at.isoformat() if item.created_at else None,
            "run_id": (item.meta or {}).get("run_id"),
            "resumable": bool((item.meta or {}).get("resumable")),
        }
        for item in rows
    ]


def _repo_or_404(db: Session, repo_id: uuid.UUID) -> Repository:
    return require_repo(db, repo_id, "repo:read")


def _client_context(value: dict[str, Any] | None, db: Session | None = None, repo: Repository | None = None) -> dict[str, Any]:
    server_owned = {
        "repo_id",
        "user_id",
        "context_blocks",
        "conversation_id",
        "tools",
        "server_context",
        "server_messages",
        "evidence",
        "compression_stats",
        "progressive_compaction",
        "project_memory",
        "registered_skills",
        "skill_description_by_tool",
        "repository_runtime",
    }
    result = {key: item for key, item in (value or {}).items() if key not in server_owned and not key.startswith("_")}
    if db is not None and repo is not None:
        # A browser can still hold notes superseded in a different tab or session.
        documents = db.query(Document).filter(
            Document.repo_id == repo.id, Document.source_type == "memory_note", current_memory_clause(),
        ).order_by(Document.created_at.asc()).all()
        result["project_memory"] = [{"title": doc.title, "content": doc.content[:360]} for doc in documents]
    return result


def _item_time(item: Any) -> datetime:
    return item.updated_at or item.created_at or datetime.min


def _join_items(items: list[str], empty_text: str) -> str:
    return "; ".join(items) if items else empty_text


def _risky_action(message: str) -> str | None:
    lowered = message.lower()
    if any(token in lowered for token in ["comment", "reply", "post", "评论", "回复"]):
        return "comment"
    if any(token in lowered for token in ["create issue", "new issue"]):
        return "create_issue"
    if any(token in lowered for token in ["send", "send_report"]):
        return "send_report"
    if any(token in lowered for token in ["close issue", "label", "write"]):
        return "write_back"
    return None


def _date_window_from_context(context: dict[str, Any]) -> tuple[datetime, datetime]:
    end_at = datetime.now(timezone.utc)
    time_range = str(context.get("time_range") or "7d").lower()
    days = int(time_range[:-1]) if time_range.endswith("d") and time_range[:-1].isdigit() else 7
    start_at = end_at - timedelta(days=max(1, days) - 1)
    if context.get("start_date"):
        start_at = datetime.fromisoformat(str(context["start_date"])).replace(tzinfo=timezone.utc)
    if context.get("end_date"):
        end_at = datetime.fromisoformat(str(context["end_date"])).replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
    return start_at, end_at


def _within(value: datetime | None, start_at: datetime, end_at: datetime) -> bool:
    if not value:
        return False
    current = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return start_at <= current <= end_at


def _repo_payload(repo_id: uuid.UUID, db: Session) -> tuple[list[Issue], list[PullRequest], list[WorkflowRun]]:
    issues = db.query(Issue).filter(Issue.repo_id == repo_id).all()
    prs = (
        db.query(PullRequest)
        .options(selectinload(PullRequest.files), selectinload(PullRequest.review_comments))
        .filter(PullRequest.repo_id == repo_id)
        .all()
    )
    runs = db.query(WorkflowRun).filter(WorkflowRun.repo_id == repo_id).all()
    return issues, prs, runs


def _recommendation_payload(
    repo: Repository | None,
    issues: list[Issue],
    prs: list[PullRequest],
    runs: list[WorkflowRun],
    exclude: list[str],
    limit: int,
) -> dict[str, Any]:
    return {
        "repo": {"id": str(repo.id), "full_name": repo.full_name} if repo else None,
        "issues": [
            {
                "id": str(item.id),
                "number": item.number,
                "title": item.title,
                "state": item.state,
                "labels": item.labels or [],
                "assignees": item.assignees or [],
                "created_at": item.created_at,
                "updated_at": item.updated_at,
                "closed_at": item.closed_at,
            }
            for item in issues
        ],
        "pull_requests": [
            {
                "id": str(item.id),
                "number": item.number,
                "title": item.title,
                "state": item.state,
                "author": item.author,
                "created_at": item.created_at,
                "updated_at": item.updated_at,
                "merged_at": item.merged_at,
            }
            for item in prs
        ],
        "workflow_runs": [
            {
                "id": str(item.id),
                "name": item.name,
                "status": item.status,
                "conclusion": item.conclusion,
                "created_at": item.created_at,
                "updated_at": item.updated_at,
            }
            for item in runs
        ],
        "exclude": exclude,
        "limit": limit,
    }


def _repo_health_answer(repo: Repository, issues: list[Issue], prs: list[PullRequest], runs: list[WorkflowRun]) -> str:
    open_issues = [item for item in issues if item.state == "open"]
    open_prs = [item for item in prs if item.state == "open"]
    merged_prs = [item for item in prs if item.merged_at]
    failed_runs = [item for item in runs if item.conclusion == "failure"]
    latest_issues = sorted(open_issues, key=_item_time, reverse=True)[:3]
    latest_prs = sorted(prs, key=_item_time, reverse=True)[:3]
    issue_titles = _join_items([f"#{item.number} {item.title}" for item in latest_issues], "没有打开的 Issue")
    pr_titles = _join_items([f"#{item.number} {item.title}" for item in latest_prs], "没有 PR 记录")
    ci_text = f"已同步 {len(failed_runs)} 次失败 CI 运行" if failed_runs else "还没有同步到失败 CI 运行"
    return (
        f"当前仓库：{repo.full_name}\n\n"
        f"- Issues：{len(open_issues)} 个打开。近期关注：{issue_titles}。\n"
        f"- PRs：{len(open_prs)} 个打开，{len(merged_prs)} 个已合并。近期 PR：{pr_titles}。\n"
        f"- CI：{ci_text}。\n\n"
        "建议下一步：先看最新打开的 Issue，或检查最新 PR 风险；如果同步后出现失败 CI，可以让我继续排障。"
    )


async def _semantic_search(repo: Repository, message: str, context: dict[str, Any], db: Session) -> tuple[str, list[dict[str, str]], list[dict[str, Any]]]:
    results, _, _ = await retrieve_knowledge(
        db,
        repo.id,
        message,
        source_types=context.get("source_types"),
        top_k=context.get("top_k", 5),
        metadata_filters=context.get("metadata_filters"),
    )
    if not results:
        return "没有找到足够相似的历史记录。可以尝试放宽标签、路径或时间过滤条件。", [], []
    lines = ["找到以下相关历史记录："]
    citations: list[dict[str, str]] = []
    for index, item in enumerate(results, start=1):
        meta = item.get("metadata") or {}
        number = meta.get("number")
        prefix = f"#{number} " if number else ""
        lines.append(f"- [{index}] {item['source_type']} {prefix}{item['title']}：相似度 {item['score']}")
        snippet = str(item.get("snippet") or "").strip()
        if snippet:
            lines.append(f"  证据：{snippet}")
        citations.append({"type": item["source_type"], "id": item["source_id"], "title": item["title"]})
    return "\n".join(lines), citations, results


def _checkout_root() -> Path:
    root = Path(settings.repo_checkout_dir)
    if not root.is_absolute():
        root = BACKEND_ROOT / root
    return root.resolve()


def _repo_checkout_path(repo: Repository) -> Path:
    local_path = getattr(repo, "local_path", None)
    if local_path:
        path = Path(os.path.expandvars(os.path.expanduser(str(local_path))))
        if not path.is_absolute():
            path = BACKEND_ROOT / path
        resolved = path.resolve()
        if resolved.exists():
            return resolved

    safe_name = repo.full_name.replace("/", "__").replace("\\", "__")
    checkout_root = _checkout_root()
    expected = (checkout_root / f"{repo.id}-{safe_name}").resolve()
    if getattr(repo, "imported_by_user_id", None) or expected.exists():
        return expected

    # 仓库记录可能被删除后重建，而本地 clone 仍保留旧 UUID。
    # 复用同名 checkout，避免工作区工具静默失去源码访问能力。
    candidates = [
        path
        for path in checkout_root.glob(f"*-{safe_name}")
        if path.is_dir() and path.resolve() != expected
    ]
    if candidates:
        candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        return candidates[0].resolve()
    return expected


def _workspace_root(repo: Repository | None) -> Path:
    if repo is None:
        return PROJECT_ROOT
    checkout_path = _repo_checkout_path(repo)
    if not checkout_path.exists():
        raise ValueError(
            f"{repo.full_name} 的仓库代码还没有克隆到本地。"
            "读取源码前，请先同步仓库或重新连接仓库。"
        )
    return checkout_path


def _workspace_relative(path: Path, workspace_root: Path) -> str:
    return path.relative_to(workspace_root).as_posix()


def _workspace_path(workspace_root: Path, raw_path: str | None = None) -> Path:
    normalized_path = str(raw_path or ".").strip()
    if normalized_path in {"", ".", "./", "/", "\\"}:
        normalized_path = "."
    elif not re.match(r"^[a-zA-Z]:", normalized_path):
        normalized_path = normalized_path.lstrip("/\\") or "."
    candidate = (workspace_root / normalized_path).resolve()
    try:
        candidate.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError("路径位于项目工作区之外。") from exc
    if any(part in WORKSPACE_SKIP_DIRS for part in candidate.relative_to(workspace_root).parts):
        raise ValueError("路径位于被跳过的工作区目录中。")
    if candidate.name in WORKSPACE_SECRET_FILENAMES:
        raise ValueError("不会向对话 Agent 暴露敏感配置文件。")
    return candidate


def _is_workspace_text(path: Path) -> bool:
    if path.name in WORKSPACE_SECRET_FILENAMES or path.suffix.lower() in {".log", ".db", ".sqlite", ".sqlite3"}:
        return False
    return path.name in WORKSPACE_TEXT_FILENAMES or path.suffix.lower() in WORKSPACE_TEXT_EXTENSIONS or path.name.lower().endswith("dockerfile")


def _iter_workspace_files(root: Path, workspace_root: Path, max_files: int = 1000):
    if root.is_file():
        yield root
        return
    count = 0
    for path in root.rglob("*"):
        if count >= max_files:
            break
        if path.is_symlink() or not path.is_file():
            continue
        relative_parts = path.relative_to(workspace_root).parts
        if any(part in WORKSPACE_SKIP_DIRS for part in relative_parts):
            continue
        if not _is_workspace_text(path):
            continue
        count += 1
        yield path


def _read_workspace_text(path: Path, max_bytes: int = 250_000) -> str:
    if not path.exists() or not path.is_file():
        raise ValueError("未找到工作区文件。")
    if not _is_workspace_text(path):
        raise ValueError("只能读取非敏感的文本工作区文件。")
    data = path.read_bytes()
    if len(data) > max_bytes or b"\x00" in data[:4096]:
        raise ValueError("文件过大，或看起来是二进制文件。")
    for encoding in ["utf-8-sig", "utf-8", "gb18030", "latin-1"]:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法将工作区文件解码为文本。")


def _draft_for_action(action: str, message: str, repo: Repository, issues: list[Issue], prs: list[PullRequest], runs: list[WorkflowRun]) -> tuple[str, list[dict[str, str]]]:
    citations: list[dict[str, str]] = [{"type": "repository", "id": str(repo.id), "title": repo.full_name}]
    latest_issue = sorted(issues, key=_item_time, reverse=True)[0] if issues else None
    latest_pr = sorted(prs, key=_item_time, reverse=True)[0] if prs else None
    failed_runs = [run for run in runs if run.conclusion == "failure"]
    if action == "create_issue":
        return f"## Issue 草稿\n标题：{message.strip()[:120]}\n\n### 背景\n请补充影响范围、复现步骤和预期行为。\n\n### 验收标准\n- 预期行为清晰\n- 包含验证步骤\n", citations
    if action == "comment" and latest_pr:
        citations.append({"type": "pull_request", "id": str(latest_pr.id), "title": latest_pr.title})
        return f"## PR 评论草稿\n针对 PR #{latest_pr.number}：{latest_pr.title}\n\n合并前请确认测试覆盖、未解决的 Review 评论，以及是否存在高风险文件。\n", citations
    if action == "comment" and latest_issue:
        citations.append({"type": "issue", "id": str(latest_issue.id), "title": latest_issue.title})
        return f"## Issue 评论草稿\n针对 Issue #{latest_issue.number}：{latest_issue.title}\n\n请补充复现步骤、影响范围、预期行为，以及当前是否有临时绕过方案。\n", citations
    if action == "send_report":
        draft = (
            "## 报告发送草稿\n"
            f"仓库：{repo.full_name}\n\n"
            f"- 打开的 Issue：{len([issue for issue in issues if issue.state == 'open'])}\n"
            f"- 打开的 PR：{len([pr for pr in prs if pr.state == 'open'])}\n"
            f"- 失败 CI 运行：{len(failed_runs)}\n\n"
            "发送前请确认收件人、日期范围和敏感日志内容。\n"
        )
        return draft, citations
    return f"## 写操作草稿\n这可能会写入 GitHub 或外部渠道。MVP 模式只生成动作草稿。\n\n用户请求：{message.strip()}\n", citations


def _safe_confidence(value: Any, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _skipped_workflow_result(task: WorkflowTask, summary: str) -> WorkflowTaskResult:
    return WorkflowTaskResult(
        task_id=task.id,
        agent_name=task.agent_name,
        task_type=task.task_type,
        status="skipped",
        summary=summary,
        confidence=0.0,
    )


def _agent_context(context: dict[str, Any]) -> dict[str, Any]:
    return task_context(context)


WorkflowTargetResolutionError = TargetResolutionError


_WORKFLOW_TARGET_PATTERNS: dict[str, tuple[str, ...]] = {
    "issue": (
        r"(?<![A-Za-z0-9_])issue(?![A-Za-z0-9_])\s*(?:#|＃|no\.?|number|id)?\s*(\d+)",
        r"(?:工单|议题)\s*(?:#|＃|编号)?\s*(\d+)",
    ),
    "pull_request": (
        r"(?<![A-Za-z0-9_])(?:pr|pull[\s_-]*request)(?![A-Za-z0-9_])\s*(?:#|＃|no\.?|number|id)?\s*(\d+)",
        r"合并请求\s*(?:#|＃|编号)?\s*(\d+)",
    ),
    "workflow_run": (
        r"(?<![A-Za-z0-9_])(?:ci|workflow[\s_-]*run)(?![A-Za-z0-9_])\s*(?:#|＃|no\.?|number|id)?\s*(\d+)",
        r"(?<![A-Za-z0-9_])run(?![A-Za-z0-9_])\s*(?:#|＃|id)\s*(\d+)",
        r"(?:CI\s*运行|工作流运行|流水线)\s*(?:#|＃|编号|ID)?\s*(\d+)",
    ),
}

_WORKFLOW_TARGET_LABELS = {
    "issue": "Issue",
    "pull_request": "PR",
    "workflow_run": "CI/Workflow Run",
}


def _requested_workflow_target_number(message: str, target_type: str) -> int | None:
    numbers = {
        int(match.group(1))
        for pattern in _WORKFLOW_TARGET_PATTERNS[target_type]
        for match in re.finditer(pattern, message, flags=re.IGNORECASE)
    }
    if len(numbers) > 1:
        references = "、".join(f"#{number}" for number in sorted(numbers))
        raise WorkflowTargetResolutionError(
            f"一次工作流只能为一个 {_WORKFLOW_TARGET_LABELS[target_type]} 建立明确 claim；检测到多个目标：{references}。"
        )
    return next(iter(numbers), None)


def _target_by_number(
    items: list[Any],
    number: int | None,
    *,
    target_type: str,
    number_attribute: str,
) -> Any | None:
    if number is None:
        return None
    target = next((item for item in items if getattr(item, number_attribute, None) == number), None)
    if target is None:
        raise WorkflowTargetResolutionError(
            f"当前仓库没有同步 {_WORKFLOW_TARGET_LABELS[target_type]} #{number}，已停止生成计划；不会回退到最新对象。"
        )
    return target


def _build_engineering_workflow_runtime(
    repo: Repository,
    db: Session,
    message: str,
    context: dict[str, Any],
    *, target_args: dict[str, Any] | None = None, repository_tools: RepositoryTools | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    issues, prs, runs = _repo_payload(repo.id, db)
    failed_runs = [run for run in runs if run.conclusion == "failure"]
    repository_tools = repository_tools or RepositoryTools(db, repo)
    target_args = target_args or {}
    authority = context.get("_request_message") or message
    selected_pr = repository_tools.resolve("pr", target_args, authority, optional=True)
    selected_issue = repository_tools.resolve("issue", target_args, authority, optional=True)
    selected_run = repository_tools.resolve("run", target_args, authority, optional=True)
    # An unambiguous single object can serve legacy plan-only callers; never pick
    # the newest of multiple objects without an explicit or previously resolved target.
    if selected_pr is None and len(prs) == 1:
        selected_pr = prs[0]
    if selected_pr:
        related_issues = repository_tools.related_issues(selected_pr)
        related_runs = repository_tools.related_runs(selected_pr)
        selected_issue = selected_issue or (related_issues[0] if related_issues else None)
        if selected_run and selected_pr.head_sha and not ci_matches_pr(selected_run, selected_pr):
            raise TargetResolutionError("指定CI不属于当前PR提交，不能作为本次合并证据。")
        selected_run = selected_run or next((r for r in related_runs if r.conclusion == "failure"), None) or next(iter(related_runs), None)
    else:
        selected_issue = selected_issue or (issues[0] if len(issues) == 1 else None)
        candidates = failed_runs if any(t in message.lower() for t in ("最近失败", "latest failed")) else runs
        if any(t in message.lower() for t in ("ci", "流水线", "工作流运行")) or len(candidates) == 1:
            selected_run = selected_run or (sorted(candidates, key=_item_time, reverse=True)[0] if candidates else None)
    requested_issue_number = _requested_workflow_target_number(message, "issue")
    requested_pr_number = _requested_workflow_target_number(message, "pull_request")
    requested_run_number = _requested_workflow_target_number(message, "workflow_run")

    def claimed_target(task: WorkflowTask, target_type: str, items: list[Any], fallback: Any | None) -> Any | None:
        if task.claim.target_type != target_type:
            raise WorkflowTargetResolutionError(
                f"任务 {task.id} 的 claim 类型为 {task.claim.target_type!r}，预期为 {target_type!r}。"
            )
        if not task.claim.target_id:
            return fallback
        try:
            target_id = uuid.UUID(str(task.claim.target_id))
        except (TypeError, ValueError) as exc:
            raise WorkflowTargetResolutionError(f"任务 {task.id} 的 claim.target_id 不是有效 UUID。") from exc
        target = next((item for item in items if item.id == target_id), None)
        if target is None:
            raise WorkflowTargetResolutionError(
                f"任务 {task.id} 的 claim 目标不存在或不属于仓库 {repo.full_name}；不会回退到最新对象。"
            )
        selected = {"issue": selected_issue, "pull_request": selected_pr, "workflow_run": selected_run}.get(target_type)
        if selected is not None and target.id != selected.id:
            raise WorkflowTargetResolutionError("工作流目标与本轮已确认目标不一致。")
        return target

    safe_context = _agent_context(context)
    safe_context["conversation_evidence"] = repository_tools.evidence(target_args.get("evidence_refs"))
    workflow_context = {
        **safe_context,
        "repo_id": str(repo.id),
        "repo_full_name": repo.full_name,
        "has_repo": True,
        "has_issue": selected_issue is not None,
        "issue_id": str(selected_issue.id) if selected_issue else None,
        "issue_number": selected_issue.number if selected_issue else None,
        "issue_explicit": requested_issue_number is not None,
        "has_pr": selected_pr is not None,
        "pr_id": str(selected_pr.id) if selected_pr else None,
        "pr_number": selected_pr.number if selected_pr else None,
        "pr_explicit": requested_pr_number is not None,
        "has_ci_run": selected_run is not None,
        "has_failed_ci": selected_run is not None and selected_run.conclusion == "failure",
        "workflow_run_id": str(selected_run.id) if selected_run else None,
        "workflow_run_number": selected_run.github_run_id if selected_run else None,
        "workflow_run_explicit": requested_run_number is not None,
        "requires_safety": bool(_risky_action(message)),
        "team_members": safe_context.get("team_members") or [],
    }

    def worker_context(task: WorkflowTask, runtime: dict[str, Any]) -> dict[str, Any]:
        return {
            **safe_context,
            "workflow_dependencies": runtime.get("workflow_dependencies") or {},
            "workflow_objective": task.objective,
            "workflow_input_hint": task.input_hint,
        }

    async def run_repo_health(task: WorkflowTask, spec: WorkflowSpec, workflow_context: dict[str, Any]) -> WorkflowTaskResult:
        answer = _repo_health_answer(repo, issues, prs, runs)
        open_issue_count = len([item for item in issues if item.state == "open"])
        open_pr_count = len([item for item in prs if item.state == "open"])
        return WorkflowTaskResult(
            task_id=task.id,
            agent_name=task.agent_name,
            task_type=task.task_type,
            status="success",
            summary=f"{repo.full_name}: {open_issue_count} open issues, {open_pr_count} open PRs, {len(failed_runs)} failed CI runs.",
            output={
                "answer": answer,
                "open_issues": open_issue_count,
                "open_prs": open_pr_count,
                "failed_ci": len(failed_runs),
            },
            evidence_count=len(issues) + len(prs) + len(runs),
            confidence=0.82,
            citations=[{"type": "repository", "id": str(repo.id), "title": repo.full_name}],
        )

    async def run_issue_task(task: WorkflowTask, spec: WorkflowSpec, workflow_context: dict[str, Any]) -> WorkflowTaskResult:
        issue = claimed_target(task, "issue", issues, selected_issue)
        if issue is None:
            return _skipped_workflow_result(task, "No synced issue is available.")
        result = await IssueAgent().run(
            {
                "id": str(issue.id),
                "title": issue.title,
                "body": issue.body,
                "labels": issue.labels,
                "number": issue.number,
                "state": issue.state,
                "assignees": issue.assignees,
                "author": issue.author,
            },
            worker_context(task, workflow_context),
        )
        return WorkflowTaskResult(
            task_id=task.id,
            agent_name=task.agent_name,
            task_type=task.task_type,
            status="success",
            summary=f"Issue #{issue.number}: {result.get('conclusion')} / {result.get('priority')} / owner {result.get('suggested_owner')}.",
            output=result,
            evidence_count=len(result.get("evidence") or []),
            confidence=_safe_confidence(result.get("confidence"), 0.62),
            citations=[{"type": "issue", "id": str(issue.id), "title": issue.title}],
        )

    async def run_pr_task(task: WorkflowTask, spec: WorkflowSpec, workflow_context: dict[str, Any]) -> WorkflowTaskResult:
        pull_request = claimed_target(task, "pull_request", prs, selected_pr)
        if pull_request is None:
            return _skipped_workflow_result(task, "No synced pull request is available.")
        payload, related_context, _issues, _runs = repository_tools.bundle(pull_request)
        pr_context = {
            **worker_context(task, workflow_context),
            "repo_id": str(repo.id),
            **related_context,
        }
        result = await PRReviewAgent().run(
            payload,
            pr_context,
        )
        return WorkflowTaskResult(
            task_id=task.id,
            agent_name=task.agent_name,
            task_type=task.task_type,
            status="success",
            summary=f"PR #{pull_request.number}: {result.get('merge_recommendation')} with {len(result.get('risk_points') or [])} risk points.",
            output=result,
            evidence_count=len(pull_request.files) + len(pull_request.review_comments),
            confidence=_safe_confidence(result.get("confidence"), 0.62),
            citations=[{"type": "pull_request", "id": str(pull_request.id), "title": pull_request.title}],
        )

    async def run_ci_task(task: WorkflowTask, spec: WorkflowSpec, workflow_context: dict[str, Any]) -> WorkflowTaskResult:
        workflow_run = claimed_target(task, "workflow_run", runs, selected_run)
        if workflow_run is None:
            summary = (
                "已同步的记录里没有这个 PR 当前提交对应的 CI。"
                if selected_pr else "当前没有可用的已同步 CI 运行记录。"
            )
            return _skipped_workflow_result(task, summary)
        check_runs = [workflow_run]
        if selected_pr and not requested_run_number and not target_args.get("run_id"):
            check_runs = repository_tools.related_runs(selected_pr) or [workflow_run]
        outputs = []
        for run in check_runs:
            payload = run_payload(run)
            worker = {**worker_context(task, workflow_context), "repo_id": str(repo.id)}
            if run.conclusion == "failure":
                output = await CIDebugAgent().run(payload, worker)
            else:
                succeeded = run.status == "completed" and run.conclusion == "success"
                output = {
                    "failure_summary": f"{run.name}: status={run.status}, conclusion={run.conclusion or '未完成'}",
                    "failure_type": "none" if succeeded else "unknown",
                    "is_merge_blocking": False,
                    "blocking_reason": "本次检查已成功。" if succeeded else "尚未取得成功检查证据，不能据此确认可以合并。",
                    "confidence": 0.95 if succeeded else 0.4,
                }
            outputs.append(output)
        blocking = next((o for o in outputs if o.get("is_merge_blocking")), None)
        result = dict(blocking or outputs[0])
        result["is_merge_blocking"] = any(o.get("is_merge_blocking") for o in outputs)
        result["checked_runs"] = [run_payload(r, False) for r in check_runs]
        result["needs_more_context"] = any(r.status != "completed" or r.conclusion not in {"success", "failure"} for r in check_runs)
        result["confidence"] = min(float(o.get("confidence", 0.5)) for o in outputs)
        return WorkflowTaskResult(
            task_id=task.id, agent_name=task.agent_name, task_type=task.task_type, status="success",
            summary=f"CI {workflow_run.name}: checked {len(check_runs)} current runs, merge blocking={result['is_merge_blocking']}.",
            output=result,
            evidence_count=len(check_runs), confidence=result["confidence"],
            citations=[repository_tools.citation(r, "workflow_run") for r in check_runs],
        )

    async def run_rag_task(task: WorkflowTask, spec: WorkflowSpec, workflow_context: dict[str, Any]) -> WorkflowTaskResult:
        query = str(task.input_hint.get("query") or task.objective or message or spec.goal)
        answer, citations, results = await _semantic_search(repo, query, {}, db)
        record_recall_event(
            db,
            repo_id=repo.id,
            conversation_id=uuid.UUID(str(context["conversation_id"])) if context.get("conversation_id") else None,
            tool_name="workflow.rag_search",
            query=query,
            results=results,
            citations=citations,
            scope="project",
            mode="hybrid",
            metadata={"route": "workflow_rag_task", "task_id": task.id},
        )
        return WorkflowTaskResult(
            task_id=task.id,
            agent_name=task.agent_name,
            task_type=task.task_type,
            status="success",
            summary=f"Retrieved {len(citations)} related historical records.",
            output={"answer": answer, "citations": citations, "results": results, "query": query},
            evidence_count=len(citations),
            confidence=0.68 if citations else 0.45,
            citations=citations,
        )

    async def run_safety_task(task: WorkflowTask, spec: WorkflowSpec, workflow_context: dict[str, Any]) -> WorkflowTaskResult:
        action = _risky_action(message) or "write_back"
        draft, citations = _draft_for_action(action, message or spec.goal, repo, issues, prs, runs)
        result = await SafetyAgent().run(
            {"action": action, "draft": draft},
            worker_context(task, workflow_context),
        )
        return WorkflowTaskResult(
            task_id=task.id,
            agent_name=task.agent_name,
            task_type=task.task_type,
            status="success",
            summary=f"Safety risk={result.get('risk_level')}, confirmation required={result.get('requires_confirmation')}.",
            output=result,
            evidence_count=1,
            confidence=0.9,
            citations=citations,
        )

    return workflow_context, {
        "repo_health": run_repo_health,
        "issue_analysis": run_issue_task,
        "pr_review": run_pr_task,
        "ci_debug": run_ci_task,
        "rag_search": run_rag_task,
        "safety_review": run_safety_task,
    }


def _persist_engineering_workflow(
    db: Session,
    repo: Repository | None,
    conversation: Conversation | None,
    report: dict[str, Any],
) -> uuid.UUID:
    spec = report.get("spec") or {}
    task_by_id = {
        str(task.get("id")): task
        for task in spec.get("tasks", [])
        if isinstance(task, dict) and task.get("id")
    }
    workflow = AgentWorkflowRun(
        repo_id=repo.id if repo else None,
        conversation_id=conversation.id if conversation else None,
        goal=str(spec.get("goal") or ""),
        spec_json=spec,
        observation_json=report.get("observation") or {},
        final_answer=str(report.get("final_answer") or ""),
        metrics=report.get("metrics") or {},
        status="error" if int((report.get("metrics") or {}).get("error_count") or 0) else "success",
        completed_at=datetime.now(timezone.utc),
    )
    db.add(workflow)
    db.flush()
    for result in report.get("task_results") or []:
        if not isinstance(result, dict):
            continue
        task_id = str(result.get("task_id") or "")
        task = task_by_id.get(task_id, {})
        db.add(
            AgentTaskRun(
                workflow_id=workflow.id,
                task_id=task_id,
                agent_name=str(result.get("agent_name") or ""),
                task_type=str(result.get("task_type") or ""),
                claim_json=task.get("claim") if isinstance(task.get("claim"), dict) else {},
                input_json={"objective": task.get("objective"), "dependencies": task.get("dependencies", [])},
                result_json=result,
                status=str(result.get("status") or "unknown"),
                error=result.get("error"),
            )
        )
    return workflow.id


def _build_conversation_tools(repo: Repository | None, conversation: Conversation | None, db: Session, *, workflow_rag_runner=None, semantic_searcher=None, repository_tools=None) -> dict[str, Any]:
    repository = repository_tools or (RepositoryTools(db, repo, conversation) if repo else None)

    def request_message(args, context):
        return str(context.get("_request_message") or args.get("message") or "")

    def bind_target(kind, args, context):
        if repository is None:
            raise TargetResolutionError("请先连接仓库。")
        return repository.resolve(kind, args, request_message(args, context))
    mcp_client = StdioMcpClient()

    def agent_context(context: dict[str, Any]) -> dict[str, Any]:
        return task_context(context)

    async def call_memory_mcp(tool_name: str, input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        arguments = dict(input_data)
        if repo:
            arguments["repo_id"] = str(repo.id)
        if conversation:
            arguments["conversation_id"] = str(conversation.id)
        if tool_name == "repopilot_search_evidence":
            arguments.setdefault("query", input_data.get("message") or "")
        result = await mcp_client.call_tool(tool_name, arguments)
        text_parts = [
            str(item.get("text") or "")
            for item in result.get("content", [])
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return {
            "route": tool_name.replace("repopilot_", ""),
            "tool_calls": [{"tool_name": tool_name, "arguments": arguments, "status": "success"}],
            "answer": "\n".join(text_parts).strip(),
            "citations": [],
        }

    async def search_evidence_mcp(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        return await call_memory_mcp("repopilot_search_evidence", input_data, context)

    async def get_thread_context_mcp(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        return await call_memory_mcp("repopilot_get_thread_context", input_data, context)

    async def read_session_events_mcp(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        return await call_memory_mcp("repopilot_read_session_events", input_data, context)

    async def read_tool_output(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        if repo is None or conversation is None:
            return {"route": "tool_output_read", "answer": "读取工具原文需要当前仓库会话。", "citations": []}
        # Scope is server-selected; model-provided repo/conversation IDs are ignored.
        return ToolOutputStore(db.get_bind()).read(
            str(input_data.get("tool_output_id") or ""),
            repo_id=repo.id,
            conversation_id=conversation.id,
            offset=int(input_data.get("offset") or 0),
            max_chars=int(input_data.get("max_chars") or 1000),
        )

    def read_page(text: str, input_data: dict[str, Any], source_id: str, *, route: str, title: str) -> dict[str, Any]:
        offset = int(input_data.get("offset") or 0)
        limit = int(input_data.get("max_chars") or 1000)
        answer = text[offset:offset + limit]
        return {"route": route, "answer": answer, "page": {
            "id": source_id, "title": title, "offset": offset, "next_offset": offset + len(answer),
            "total_chars": len(text), "has_more": offset + len(answer) < len(text),
        }, "citations": []}

    async def read_conversation_memory(input_data: dict[str, Any], _context: dict[str, Any]) -> dict[str, Any]:
        if repo is None or conversation is None:
            raise TargetResolutionError("未找到会话记忆")
        require_repo(db, repo.id)
        require_owned_conversation(db, repo.id, conversation.id)
        memory = db.query(ConversationMemory).filter_by(repo_id=repo.id, conversation_id=conversation.id).first()
        if memory is None:
            raise TargetResolutionError("未找到会话记忆")
        fields = ("summary", "facts", "decisions", "open_questions", "tasks", "user_preferences", "repo_context", "citations")
        field = input_data.get("field")
        data = {name: getattr(memory, name) for name in fields if not field or field == name}
        return read_page(dumps_compact(data), input_data, str(memory.id), route="conversation_memory_read", title="会话记忆")

    async def read_document(input_data: dict[str, Any], _context: dict[str, Any]) -> dict[str, Any]:
        if repo is None:
            raise TargetResolutionError("未找到知识片段")
        require_repo(db, repo.id)
        document_id = uuid.UUID(str(input_data["document_id"]))
        doc = db.query(Document).filter(
            Document.id == document_id, Document.repo_id == repo.id,
            Document.source_type.in_(RAG_SOURCE_TYPES), current_memory_clause(),
        ).one_or_none()
        if doc is None:
            raise TargetResolutionError("未找到知识片段")
        return read_page(doc.content, input_data, str(doc.id), route="document_read", title=doc.title)

    async def list_workspace_files(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        workspace_root = _workspace_root(repo)
        root = _workspace_path(workspace_root, str(input_data.get("path") or "."))
        limit = min(max(int(input_data.get("limit") or 80), 1), 200)
        raw_pattern = str(input_data.get("pattern") or "").strip().lower()
        rows: list[str] = []
        for path in _iter_workspace_files(root, workspace_root):
            relative = _workspace_relative(path, workspace_root)
            if raw_pattern and raw_pattern not in relative.lower():
                continue
            rows.append(relative)
            if len(rows) >= limit:
                break
        answer = "\n".join(rows) if rows else "没有找到匹配的工作区文件。"
        return {
            "route": "workspace_list_files",
            "tool_calls": [{"tool_name": "workspace.list_files", "arguments": {"path": str(input_data.get("path") or "."), "pattern": raw_pattern, "limit": limit}, "status": "success"}],
            "answer": answer,
            "citations": [{"type": "workspace", "id": str(workspace_root), "title": repo.full_name if repo else "项目工作区"}],
        }

    async def read_workspace_file(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(input_data.get("path") or "").strip()
        if not raw_path:
            raise ValueError("path 为必填项")
        workspace_root = _workspace_root(repo)
        path = _workspace_path(workspace_root, raw_path)
        text = _read_workspace_text(path)
        lines = text.splitlines()
        start_line = max(int(input_data.get("start_line") or 1), 1)
        line_count = min(max(int(input_data.get("line_count") or 160), 1), 400)
        end_line = min(start_line + line_count - 1, len(lines))
        numbered = [f"{line_number}: {lines[line_number - 1]}" for line_number in range(start_line, end_line + 1)]
        relative = _workspace_relative(path, workspace_root)
        return {
            "route": "workspace_read_file",
            "tool_calls": [{"tool_name": "workspace.read_file", "arguments": {"path": relative, "start_line": start_line, "line_count": line_count}, "status": "success"}],
            "answer": f"{relative}:{start_line}-{end_line}\n" + "\n".join(numbered),
            "citations": [{"type": "workspace_file", "id": relative, "title": relative}],
        }

    async def search_workspace_code(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        query = str(input_data.get("query") or input_data.get("message") or "").strip()
        if not query_terms(query):
            raise ValueError("query 为必填项")
        workspace_root = _workspace_root(repo)
        relative_path = str(input_data.get("path") or ".")
        _workspace_path(workspace_root, relative_path)
        limit = min(max(int(input_data.get("limit") or 12), 1), 50)
        matches = search_checkout_code(workspace_root, query, limit=limit, relative_path=relative_path)
        rows = [item["snippet"] for item in matches]
        citations = [
            {"type": "workspace_file", "id": item["source_id"], "title": item["title"]}
            for item in matches
        ]
        return {
            "route": "workspace_search_code",
            "tool_calls": [{"tool_name": "workspace.search_code", "arguments": {"query": query, "path": relative_path, "limit": limit}, "status": "success"}],
            "answer": "\n".join(rows) if rows else "没有找到匹配的工作区代码。",
            "citations": citations,
        }

    async def repo_health(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        if repo is None:
            return {"route": "unknown", "tool_calls": [], "answer": "当前还没有可用仓库，请先连接仓库。", "citations": []}
        issues, prs, runs = _repo_payload(repo.id, db)
        return {
            "route": "repo_health",
            "tool_calls": [{"tool_name": "repo_health.generate_summary", "arguments": {"repo_id": str(repo.id)}, "status": "success"}],
            "answer": _repo_health_answer(repo, issues, prs, runs),
            "citations": [{"type": "repository", "id": str(repo.id), "title": repo.full_name}],
        }

    async def semantic_search(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        if repo is None:
            return await repo_health(input_data, context)
        original_message = str(input_data.get("message") or "").strip()
        query = str(input_data.get("query") or original_message).strip()
        if not query:
            raise ValueError("query 为必填项")
        args = RagSearchArgs.model_validate({**input_data, "query": query})
        filters = args.metadata_filters.model_dump(mode="json", exclude_none=True)
        if args.metadata_filters.start_date and args.metadata_filters.end_date:
            if args.metadata_filters.start_date > args.metadata_filters.end_date:
                raise ValueError("start_date 必须不晚于 end_date")
        options = {"source_types": args.source_types, "metadata_filters": filters, "top_k": args.top_k}
        answer, citations, results = await (semantic_searcher or _semantic_search)(repo, query, options, db)
        record_recall_event(
            db,
            repo_id=repo.id,
            conversation_id=conversation.id if conversation else None,
            tool_name="rag.search_similar_documents",
            query=query,
            results=results,
            citations=citations,
            scope="conversation" if conversation else "project",
            mode="hybrid",
            metadata={
                **options,
                "original_message": original_message,
                "query_rewritten": bool(original_message and query != original_message),
            },
        )
        return {
            "route": "semantic_search",
            "tool_calls": [
                {
                    "tool_name": "rag.search_similar_documents",
                    "arguments": {"query": query, **options},
                    "status": "success",
                }
            ],
            "answer": answer,
            "citations": citations,
            "retrieved_contexts": [
                str(item.get("snippet") or "")
                for item in results
                if str(item.get("snippet") or "").strip()
            ],
            "retrieval_results": [
                {
                    "id": str(item.get("id") or ""),
                    "source_id": str(item.get("source_id") or ""),
                    "source_type": str(item.get("source_type") or ""),
                    "title": str(item.get("title") or ""),
                    "score": item.get("score"),
                    "snippet": str(item.get("snippet") or ""),
                    "retrieval": item.get("retrieval") or {},
                }
                for item in results
            ],
        }

    async def analyze_issue(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        issue = bind_target("issue", input_data, context)
        extras = repository.evidence(input_data.get("evidence_refs"))
        result = await IssueAgent().run(issue_payload(issue), agent_context(context) | {"conversation_evidence": extras})
        return {"route": "issue_analysis", "analysis": result,
                "tool_calls": [{"tool_name": "issue_agent.analyze_issue", "arguments": {"issue_id": str(issue.id)}, "status": "success"}],
                "answer": f"Issue #{issue.number}：" + json.dumps(result, ensure_ascii=False, default=str),
                "citations": [repository.citation(issue, "issue")]}

    async def analyze_pr(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        pr = bind_target("pr", input_data, context)
        if merge_request(request_message(input_data, context)) and str(pr.id) not in repository.reviews:
            raise TargetResolutionError(f"合并判断必须先调用workflow.run_engineering_review，pr_id={pr.id}；单独PR代码审查不足以完成合并判断。")
        payload, related, related_issues, related_runs = repository.bundle(pr)
        extra = repository.evidence(input_data.get("evidence_refs"))
        result = await PRReviewAgent().run(payload, agent_context(context) | related | {"conversation_evidence": extra})
        return {"route": "pr_review", "analysis": result,
                "tool_calls": [{"tool_name": "pr_review_agent.analyze_pr", "arguments": {"pr_id": str(pr.id)}, "status": "success"}],
                "answer": f"PR #{pr.number}：" + json.dumps(result, ensure_ascii=False, default=str),
                "citations": [repository.citation(pr, "pull_request"),
                              *[repository.citation(i, "issue") for i in related_issues],
                              *[repository.citation(r, "workflow_run") for r in related_runs]]}

    async def analyze_ci(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        run = bind_target("run", input_data, context)
        payload = run_payload(run)
        if run.conclusion == "success" or run.status != "completed":
            return repository.reply("ci_debug_agent.analyze_workflow_run", {"run_id": str(run.id)}, payload,
                                    [repository.citation(run, "workflow_run")])
        result = await CIDebugAgent().run(payload, agent_context(context) | {"repo_id": str(repo.id),
                                          "conversation_evidence": repository.evidence(input_data.get("evidence_refs"))})
        return {"route": "ci_debug", "analysis": result,
                "tool_calls": [{"tool_name": "ci_debug_agent.analyze_workflow_run", "arguments": {"run_id": str(run.id)}, "status": "success"}],
                "answer": json.dumps(result, ensure_ascii=False, default=str),
                "citations": [repository.citation(run, "workflow_run")]}

    async def generate_report(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        if repo is None:
            return await repo_health(input_data, context)
        issues, prs, runs = _repo_payload(repo.id, db)
        start_at, end_at = _date_window_from_context(context)
        scoped_issues = [item for item in issues if any(_within(value, start_at, end_at) for value in [item.created_at, item.updated_at, item.closed_at])]
        scoped_prs = [item for item in prs if any(_within(value, start_at, end_at) for value in [item.created_at, item.updated_at, item.merged_at])]
        scoped_runs = [item for item in runs if any(_within(value, start_at, end_at) for value in [item.created_at, item.updated_at])]
        result = await ReportAgent().run(
            {
                "issues": [{"number": item.number, "title": item.title, "state": item.state, "closed_at": item.closed_at} for item in scoped_issues],
                "pull_requests": [{"number": item.number, "title": item.title, "state": item.state, "merged_at": item.merged_at} for item in scoped_prs],
                "workflow_runs": [{"name": item.name, "conclusion": item.conclusion} for item in scoped_runs],
                "metrics": {
                    "issues": len(scoped_issues),
                    "pull_requests": len(scoped_prs),
                    "merged_prs": len([item for item in scoped_prs if item.merged_at]),
                    "open_prs": len([item for item in scoped_prs if item.state == "open"]),
                    "failed_ci": len([item for item in scoped_runs if item.conclusion == "failure"]),
                },
            },
            {"repo_id": str(repo.id), "repo_name": repo.full_name, "start_date": start_at.date().isoformat(), "end_date": end_at.date().isoformat()},
        )
        add_document(
            db,
            repo.id,
            "weekly_report",
            None,
            f"研发周报 {start_at.date().isoformat()} - {end_at.date().isoformat()}",
            result["report_markdown"],
            {
                "display_title": f"研发周报 {start_at.date().isoformat()} - {end_at.date().isoformat()}",
                "start_date": start_at.date().isoformat(),
                "end_date": end_at.date().isoformat(),
                "repo_name": repo.full_name,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "source": "chat",
            },
            commit=False,
        )
        return {
            "route": "weekly_report",
            "tool_calls": [{"tool_name": "report_agent.generate_weekly_report", "arguments": {"repo_id": str(repo.id)}, "status": "success"}],
            "answer": result["report_markdown"],
            "citations": [{"type": "repository", "id": str(repo.id), "title": repo.full_name}],
        }

    async def check_safety(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        if repo is None:
            return await repo_health(input_data, context)
        original = request_message(input_data, context)
        if any(t in original.lower() for t in ("不要创建", "不创建", "只解释", "只咨询", "do not create", "only explain")):
            raise TargetResolutionError("用户仅咨询或明确禁止创建草稿，本次不创建。")
        action = input_data.get("action") or _risky_action(original) or "write_back"
        selected_pr = repository.resolve("pr", input_data, original, optional=True)
        selected_issue = repository.resolve("issue", input_data, original, optional=True)
        if action == "close_issue" and selected_issue is None:
            raise TargetResolutionError("关闭Issue必须提供明确Issue目标，不能使用PR或仓库代替。")
        if action in {"comment", "close_issue", "write_back"} and not selected_pr and not selected_issue:
            raise TargetResolutionError("起草前必须通过repo.get_*确定目标，不能默认选择最新对象。")
        review = repository.reviews.get(str(selected_pr.id)) if selected_pr else None
        if selected_pr and merge_request(original) and (not review or review["head_sha"] != selected_pr.head_sha):
            raise TargetResolutionError("请先完成该PR当前提交的工程工作流，再准备评论草稿。")
        issues = [selected_issue] if selected_issue else []
        prs = [selected_pr] if selected_pr else []
        runs = repository.related_runs(selected_pr) if selected_pr else []
        fallback_draft, citations = _draft_for_action(action, original, repo, issues, prs, runs)
        draft = str(input_data.get("draft_text") or (review or {}).get("answer") or fallback_draft)
        safety = await SafetyAgent().run({"action": action, "draft": draft}, agent_context(context))
        target_type, target_id = "repository", None
        metadata: dict[str, Any] = {"source": "chat", "message": original}
        if action in {"comment", "write_back"} and selected_pr:
            target_type, target_id = "pull_request", selected_pr.id
            metadata["pr_number"] = selected_pr.number
            metadata["head_sha"] = selected_pr.head_sha
        elif action in {"comment", "close_issue", "write_back"} and selected_issue:
            target_type, target_id = "issue", selected_issue.id
            metadata["issue_number"] = selected_issue.number
        draft_type = {
            "comment": "pr_comment" if target_type == "pull_request" else "issue_comment",
            "create_issue": "create_issue",
            "send_report": "send_report",
            "write_back": "comment",
        }.get(action, action)
        user = db.info.get("actor") or ensure_demo_user(db)
        action_draft = ActionDraft(
            repo_id=repo.id,
            draft_type=draft_type,
            target_type=target_type,
            target_id=target_id,
            title=f"{draft_type} 草稿",
            content=str(safety.get("draft") or draft),
            risk_level=str(safety.get("risk_level") or "medium"),
            created_by=user.id,
            meta=metadata,
        )
        db.add(action_draft)
        db.flush()
        write_audit_log(
            db,
            user=user,
            repo_id=repo.id,
            action="action_draft.create_from_chat",
            target_type=target_type,
            target_id=str(target_id) if target_id else None,
            request_json={"action": action, "draft_type": draft_type},
            result_json={"draft_id": str(action_draft.id)},
        )
        return {
            "route": "safety_draft",
            "tool_calls": [{"tool_name": "safety_agent.classify_action_risk", "arguments": {"action": action, "draft_id": str(action_draft.id)}, "status": "success"}],
            "answer": f"这个请求可能写入 GitHub 或发送到外部渠道，已生成待确认安全草稿。\n\n草稿 ID：{action_draft.id}\n\n{str(safety.get('draft') or draft)}",
            "citations": citations,
        }

    async def run_engineering_workflow(input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        if repo is None:
            return await repo_health(input_data, context)

        message = str(input_data.get("message") or input_data.get("query") or "").strip()
        workflow_context, task_runners = _build_engineering_workflow_runtime(
            repo, db, message, context, target_args=input_data, repository_tools=repository)
        if workflow_rag_runner:
            task_runners["rag_search"] = workflow_rag_runner
        report = await WorkflowOrchestrator(task_runners).run({"message": message or "Run an engineering workflow."}, workflow_context)
        selected_pr_id = workflow_context.get("pr_id")
        if selected_pr_id:
            pr = db.get(PullRequest, uuid.UUID(selected_pr_id))
            repository.targets["pr_id"] = selected_pr_id
            repository.reviews[selected_pr_id] = {"head_sha": pr.head_sha, "answer": report.get("final_answer", "")}
        context["_engineering_review_completed"] = True
        workflow_run_id = _persist_engineering_workflow(db, repo, conversation, report)
        report["metrics"]["workflow_run_id"] = str(workflow_run_id)
        return _engineering_workflow_response(repo, workflow_run_id, report)

    return {
        "skills.load": load_skill_tool,
        **(repository.tools() if repository else {}),
        "workspace.list_files": list_workspace_files,
        "workspace.read_file": read_workspace_file,
        "workspace.search_code": search_workspace_code,
        "repo_health.generate_summary": repo_health,
        "rag.search_similar_documents": semantic_search,
        "issue_agent.analyze_issue": analyze_issue,
        "pr_review_agent.analyze_pr": analyze_pr,
        "ci_debug_agent.analyze_workflow_run": analyze_ci,
        "report_agent.generate_weekly_report": generate_report,
        "safety_agent.classify_action_risk": check_safety,
        "workflow.run_engineering_review": run_engineering_workflow,
        "repopilot_search_evidence": search_evidence_mcp,
        "repopilot_get_thread_context": get_thread_context_mcp,
        "repopilot_read_session_events": read_session_events_mcp,
        READ_TOOL_OUTPUT: read_tool_output,
        "repopilot_read_conversation_memory": read_conversation_memory,
        "repopilot_read_document": read_document,
    }


def _skill_runtime_context() -> dict[str, Any]:
    registry = get_skill_registry()
    return {
        "_skill_registry": registry,
        "registered_skills": registry.prompt_context(),
        "skill_trace_by_tool": registry.trace_metadata_by_tool(),
        "skill_description_by_tool": registry.tool_description_suffixes(),
    }


def _engineering_workflow_response(repo: Repository, workflow_run_id: uuid.UUID, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "route": "engineering_workflow",
        "tool_calls": [
            {
                "tool_name": "workflow.run_engineering_review",
                "arguments": {"repo_id": str(repo.id), "workflow_run_id": str(workflow_run_id)},
                "status": "success",
            },
            *report.get("tool_calls", []),
        ],
        "answer": report.get("final_answer") or "",
        "citations": report.get("citations") or [],
        "agent_events": report.get("agent_events") or [],
    }


def _workflow_plan_answer(spec: WorkflowSpec) -> str:
    lines = [
        "已创建执行计划，确认后我会按这个 WorkflowSpec 执行。",
        "",
        f"目标：{spec.goal}",
        "",
        "任务：",
    ]
    for index, task in enumerate(spec.tasks, start=1):
        deps = f"；依赖：{', '.join(task.dependencies)}" if task.dependencies else ""
        critical = "；关键任务" if task.critical else ""
        lines.append(f"{index}. {task.agent_name} / {task.task_type}: {task.objective}{deps}{critical}")
    if spec.acceptance_criteria:
        lines.extend(["", "验收标准："])
        lines.extend(f"- {item}" for item in spec.acceptance_criteria)
    return "\n".join(lines)


async def _conversation_plan(payload: ChatRequest, db: Session) -> dict[str, Any]:
    repo = require_repo(db, payload.repo_id, "agent:run")
    conversation = ensure_conversation(db, repo.id, payload.conversation_id)
    db.commit()
    context = {
        **_client_context(payload.context, db, repo),
        **_skill_runtime_context(),
        "repo_id": str(repo.id),
        "conversation_id": str(conversation.id),
    }
    workflow_context, _task_runners = _build_engineering_workflow_runtime(repo, db, payload.message, context)
    spec_data = await PlannerAgent().run({"message": payload.message}, workflow_context)
    spec = WorkflowSpec.model_validate(spec_data)
    spec_json = spec.model_dump(mode="json")
    return {
        "route": "engineering_plan",
        "conversation_id": str(conversation.id),
        "answer": _workflow_plan_answer(spec),
        "plan": spec_json,
        "tool_calls": [
            {
                "tool_name": "planner_agent.create_workflow_spec",
                "arguments": {"repo_id": str(repo.id), "workflow_id": spec.workflow_id},
                "status": "success",
            }
        ],
        "agent_events": [
            {
                "type": "workflow_spec",
                "workflow_id": spec.workflow_id,
                "goal": spec.goal,
                "tasks": [
                    {
                        "id": task.id,
                        "agent_name": task.agent_name,
                        "task_type": task.task_type,
                        "dependencies": task.dependencies,
                        "claim": task.claim.model_dump(mode="json"),
                    }
                    for task in spec.tasks
                ],
            }
        ],
    }


def _workflow_execution_trace_events(report: dict[str, Any], workflow_tool_id: str) -> list[dict[str, Any]]:
    events = [
        {
            "event": "tool_result",
            "data": {
                "tool_use_id": workflow_tool_id,
                "tool_name": "workflow.run_engineering_review",
                "status": "success",
                "route": "engineering_workflow",
                "content": {
                    "answer_preview": "Confirmed plan executed.",
                    "citations_count": len(report.get("citations") or []),
                },
            },
        }
    ]
    for item in report.get("agent_events") or []:
        if not isinstance(item, dict):
            continue
        event_type = item.get("type")
        if event_type == "workflow_task_result":
            events.append(
                {
                    "event": "tool_result",
                    "data": {
                        "tool_use_id": f"{item.get('workflow_id')}_{item.get('task_id')}",
                        "tool_name": f"workflow.{item.get('task_type')}",
                        "status": item.get("status") or "success",
                        "route": "engineering_workflow",
                        "content": {
                            "answer_preview": item.get("summary") or "",
                            "citations_count": item.get("evidence_count") or 0,
                        },
                    },
                }
            )
        elif event_type == "workflow_replan":
            events.append(
                {
                    "event": "tool_result",
                    "data": {
                        "tool_use_id": f"{item.get('workflow_id')}_replan_{item.get('iteration')}",
                        "tool_name": "planner_agent.replan_workflow_spec",
                        "status": "success",
                        "route": "engineering_workflow",
                        "content": {
                            "answer_preview": (
                                f"Replan #{item.get('iteration')}: {item.get('reason')}; "
                                f"added tasks={', '.join(str(task) for task in item.get('added_tasks') or []) or 'none'}"
                            ),
                            "citations_count": 0,
                        },
                    },
                }
            )
        elif event_type == "workflow_observer_result":
            events.append(
                {
                    "event": "tool_result",
                    "data": {
                        "tool_use_id": f"{item.get('workflow_id')}_observer",
                        "tool_name": "workflow.observer",
                        "status": "success",
                        "route": "engineering_workflow",
                        "content": {
                            "answer_preview": f"Observer confidence={item.get('overall_confidence')}, findings={len(item.get('findings') or [])}",
                            "citations_count": 0,
                        },
                    },
                }
            )
    return events


async def _prepare_turn_evidence(db: Session, repo: Repository, conversation: Conversation, message: str):
    store = EvidenceStore(db)
    store.rebuild_repo(repo, conversation)
    db.commit()
    evidence = await store.search_with_rag(repo.id, conversation.id, message, limit=8)
    return lambda *_args, **_kwargs: evidence


async def _conversation_plan_execute_sse(payload: ChatPlanExecuteRequest, db: Session):
    repo = require_repo(db, payload.repo_id, "agent:run")

    conversation = ensure_conversation(db, repo.id, payload.conversation_id)
    if conversation:
        db.commit()
    evidence_search = await _prepare_turn_evidence(db, repo, conversation, payload.message)
    compaction_stats = await ProgressiveContextManager(db, evidence_search=evidence_search).ensure_headroom(repo, conversation, payload.message)
    if compaction_stats.get("attempted"):
        db.commit()
    message_store = MessageStore(db)
    user_message = message_store.append(repo_id=repo.id, conversation_id=conversation.id, role="user", content=payload.message)
    db.commit()
    assembled = ContextAssembler(db, evidence_search=evidence_search).assemble(repo, conversation, payload.message)
    context = {
        **_client_context(payload.context, db, repo),
        **_skill_runtime_context(),
        "repo_id": str(repo.id),
        "conversation_id": str(conversation.id),
        "server_context": assembled.system_context,
        "server_messages": assembled.history_messages,
        "evidence": assembled.evidence,
        "compression_stats": assembled.compression_stats,
        "progressive_compaction": compaction_stats,
    }
    workflow_tool_id = f"confirmed_{payload.workflow_spec.get('workflow_id') or uuid.uuid4().hex[:8]}"
    try:
        spec = WorkflowSpec.model_validate(payload.workflow_spec)
        yield encode_sse(
            {
                "event": "tool_use",
                "data": {
                    "id": workflow_tool_id,
                    "tool_name": "workflow.run_engineering_review",
                    "arguments": {"repo_id": str(repo.id), "workflow_id": spec.workflow_id, "confirmed_plan": True},
                },
            }
        )
        workflow_context, task_runners = _build_engineering_workflow_runtime(repo, db, payload.message, context)
        report = await WorkflowOrchestrator(task_runners).run_spec(spec, workflow_context)
        workflow_run_id = _persist_engineering_workflow(db, repo, conversation, report)
        report["metrics"]["workflow_run_id"] = str(workflow_run_id)
        for event in _workflow_execution_trace_events(report, workflow_tool_id):
            yield encode_sse(event)

        result = _engineering_workflow_response(repo, workflow_run_id, report)
        run_id = uuid.uuid4()
        result["run_id"] = str(run_id)
        result["compression_stats"] = assembled.compression_stats
        result["progressive_compaction"] = compaction_stats
        for index in range(0, len(result["answer"]), 48):
            yield encode_sse({"event": "delta", "data": {"content": result["answer"][index : index + 48]}})

        assistant_message = message_store.append(
            repo_id=repo.id,
            conversation_id=conversation.id,
            role="assistant",
            content=result["answer"],
            route=result["route"],
            tool_calls=result["tool_calls"],
            meta={
                "run_id": str(run_id),
                "agent_events": result.get("agent_events", []),
                "model_usage": result.get("model_usage", []),
                "context_diagnostics": result.get("context_diagnostics", {}),
                "compression_stats": assembled.compression_stats,
                "progressive_compaction": compaction_stats,
            },
        )
        result["message_id"] = str(assistant_message.id)
        db.add(AgentRun(id=run_id, repo_id=repo.id, conversation_id=conversation.id, user_message=payload.message, route=result["route"], tool_calls=result["tool_calls"], final_answer=result["answer"], status="success"))
        touch_conversation(db, conversation, user_message=payload.message, increment=2)
        await SessionSealer(db).seal(
            repo=repo,
            conversation=conversation,
            user_message=user_message,
            assistant_message=assistant_message,
            route=result["route"],
            tool_calls=result["tool_calls"],
            agent_events=result.get("agent_events", []),
            model_usage=result.get("model_usage", []),
            context_diagnostics=result.get("context_diagnostics", {}),
        )
        db.commit()
        yield encode_sse({"event": "final", "data": result})
    except Exception as exc:
        db.rollback()
        run_id = uuid.uuid4()
        answer = f"执行计划失败：{exc}"
        assistant_message = message_store.append(
            repo_id=repo.id,
            conversation_id=conversation.id,
            role="assistant",
            content=answer,
            route="error",
            tool_calls=[],
            meta={"run_id": str(run_id), "error": str(exc)},
        )
        db.add(AgentRun(id=run_id, repo_id=repo.id, conversation_id=conversation.id, user_message=payload.message, route="error", tool_calls=[], final_answer=answer, status="error"))
        touch_conversation(db, conversation, user_message=payload.message, increment=2)
        await SessionSealer(db).seal(
            repo=repo,
            conversation=conversation,
            user_message=user_message,
            assistant_message=assistant_message,
            route="error",
            tool_calls=[],
            agent_events=[],
        )
        db.commit()
        yield encode_sse(
            {
                "event": "final",
                "data": {
                    "run_id": str(run_id),
                    "message_id": str(assistant_message.id),
                    "route": "error",
                    "tool_calls": [],
                    "answer": answer,
                    "citations": [],
                    "agent_events": [],
                },
            }
        )


async def _prepare_chat_runtime(payload: ChatRequest, db: Session):
    repo = require_repo(db, payload.repo_id, "agent:run")
    conversation = ensure_conversation(db, repo.id, payload.conversation_id)
    db.commit()
    evidence_search = await _prepare_turn_evidence(db, repo, conversation, payload.message)
    compaction_stats: dict[str, Any] = {"attempted": False}
    message_store = MessageStore(db)
    user_message = message_store.append(repo_id=repo.id, conversation_id=conversation.id, role="user", content=payload.message)
    db.commit()
    assembler = ContextAssembler(db, evidence_search=evidence_search)
    blocks = assembler.assemble_turn(repo, conversation, payload.message, user_message.id)
    original_history = blocks["history"]
    compression_stats: dict[str, Any] = {
        "history_coverage": blocks["coverage"],
        "raw_history_estimated_tokens": estimate_tokens(dumps_compact(original_history)) if original_history else 0,
    }

    async def compact_history(budget: int) -> dict[str, Any]:
        outcome = await ProgressiveContextManager(db).compact_to_budget(repo, conversation, payload.message, user_message.id, budget)
        if outcome.get("compacted") or not compaction_stats.get("compacted"):
            compaction_stats.update(attempted=True, **outcome)
        return assembler.assemble_turn(repo, conversation, payload.message, user_message.id) if outcome.get("compacted") else blocks

    context = {
        **_client_context(payload.context),
        **_skill_runtime_context(),
        "repo_id": str(repo.id),
        "conversation_id": str(conversation.id),
        "context_blocks": blocks,
        "_compact_history": compact_history,
        "server_messages": blocks["history"],
        "evidence": evidence_search(),
        "project_memory": [item for item in evidence_search() if item["source_type"] == "memory_note"],
        "compression_stats": compression_stats,
        "progressive_compaction": compaction_stats,
        "_tool_output_store": ToolOutputStore(db.get_bind()),
    }
    _attach_chat_tools(context, repo, conversation, db)
    return repo, conversation, message_store, user_message, context


def _attach_chat_tools(context, repo, conversation, db):
    repository = RepositoryTools(db, repo, conversation)

    def restore(snapshot):
        repository.targets = dict(snapshot.get("targets") or {})
        repository.reviews = dict(snapshot.get("reviews") or {})
        repository.detail_cache = dict(snapshot.get("detail_cache") or {})

    restore(context.get("repository_runtime") or {})
    context["_snapshot_tool_runtime"] = lambda: {
        "targets": repository.targets, "reviews": repository.reviews, "detail_cache": repository.detail_cache,
    }
    context["_restore_tool_runtime"] = restore
    context["tools"] = _build_conversation_tools(repo, conversation, db, repository_tools=repository)


def _owned_execution(db: Session, run_id: uuid.UUID) -> ChatExecution:
    execution = db.get(ChatExecution, run_id, populate_existing=True)
    if execution is None or execution.user_id != actor_id(db):
        raise HTTPException(404, "未找到运行记录")
    require_repo(db, execution.repo_id, "agent:run")
    require_owned_conversation(db, execution.repo_id, execution.conversation_id)
    return execution


def _resume_chat_runtime(execution, db):
    repo = require_repo(db, execution.repo_id, "agent:run")
    conversation = require_owned_conversation(db, repo.id, execution.conversation_id)
    message_store = MessageStore(db)
    user_message = db.get(ChatMessage, execution.user_message_id)
    context = {**execution.context_json, **_skill_runtime_context()}
    evidence = context.get("evidence") or []
    assembler = ContextAssembler(db, evidence_search=lambda *_args, **_kwargs: evidence)

    async def compact_history(budget):
        outcome = await ProgressiveContextManager(db).compact_to_budget(
            repo, conversation, user_message.content, user_message.id, budget,
        )
        context.setdefault("progressive_compaction", {}).update(attempted=True, **outcome)
        if outcome.get("compacted"):
            db.commit()
        return assembler.assemble_turn(repo, conversation, user_message.content, user_message.id)

    context["_compact_history"] = compact_history
    context["_tool_output_store"] = ToolOutputStore(db.get_bind())
    _attach_chat_tools(context, repo, conversation, db)
    return repo, conversation, message_store, user_message, context


async def _finish_chat_execution(db, execution, runtime, result):
    repo, conversation, message_store, user_message, context = runtime
    result = {
        **result, "run_id": str(execution.id), "message_id": str(execution.assistant_message_id),
        "compression_stats": context.get("compression_stats") or {},
        "progressive_compaction": context.get("progressive_compaction") or {}, "resumable": False,
    }
    assistant = db.get(ChatMessage, execution.assistant_message_id)
    assistant.content = result["answer"]
    assistant.route = result["route"]
    assistant.tool_calls = result.get("tool_calls") or []
    assistant.meta = {key: result[key] for key in (
        "run_id", "resumable", "agent_events", "model_usage", "context_diagnostics",
        "compression_stats", "progressive_compaction",
    ) if key in result}
    db.add(AgentRun(
        id=execution.id, repo_id=repo.id, conversation_id=conversation.id,
        user_message=user_message.content, route=result["route"], tool_calls=result["tool_calls"],
        final_answer=result["answer"], status="success",
    ))
    touch_conversation(db, conversation)
    await SessionSealer(db).seal(
        repo=repo, conversation=conversation, user_message=user_message, assistant_message=assistant,
        route=result["route"], tool_calls=result["tool_calls"], agent_events=result.get("agent_events", []),
        model_usage=result.get("model_usage", []), context_diagnostics=result.get("context_diagnostics", {}),
    )
    execution.result_json = result
    execution.status = "completed"
    execution.error = None
    db.commit()
    return result


async def _chat_execution_events(db, *, payload=None, execution=None, streaming=True):
    if execution is not None:
        execution = _owned_execution(db, execution.id)
        conversation_id = execution.conversation_id
    else:
        repo = require_repo(db, payload.repo_id, "agent:run")
        conversation_id = ensure_conversation(db, repo.id, payload.conversation_id).id
        db.commit()
    async with chat_execution_lock(db.get_bind(), conversation_id):
        resuming = execution is not None
        if resuming:
            execution = _owned_execution(db, execution.id)
            if execution.status == "completed":
                yield {"event": "final", "data": execution.result_json}
                return
            runtime = _resume_chat_runtime(execution, db)
        else:
            runtime = await _prepare_chat_runtime(payload.model_copy(update={"conversation_id": conversation_id}), db)
            repo, conversation, message_store, user_message, context = runtime
            execution = ChatExecution(
                user_id=actor_id(db), repo_id=repo.id, conversation_id=conversation.id,
                user_message_id=user_message.id, context_json=snapshot_context(context),
            )
            db.add(execution)
            db.flush()
            assistant = message_store.append(
                repo_id=repo.id, conversation_id=conversation.id, role="assistant",
                content="本轮执行尚未完成，可继续执行。", route="running", tool_calls=[],
                meta={"run_id": str(execution.id), "resumable": True},
            )
            execution.assistant_message_id = assistant.id
            touch_conversation(db, conversation, user_message=user_message.content, increment=2)
            db.commit()
        context = runtime[-1]
        execution.status = "running"
        execution.error = None
        db.commit()
        try:
            yield {"event": "run_started", "data": {
                "run_id": str(execution.id), "message_id": str(execution.assistant_message_id), "resumed": resuming,
            }}
            async with open_checkpointer(db.get_bind()) as checkpointer:
                context.update({
                    "_run_id": str(execution.id), "_checkpointer": checkpointer,
                    "_resume": resuming, "_tool_result_store": ChatToolResultStore(db, execution.id),
                })
                async for event in ChatAgent().run_stream({"message": runtime[3].content}, context):
                    if event["event"] == "final":
                        event = {"event": "final", "data": await _finish_chat_execution(db, execution, runtime, event["data"])}
                    yield event
        except BaseException as exc:
            db.rollback()
            # A completed final response can outlive the client's connection.
            db.refresh(execution)
            if execution.status == "completed":
                raise
            execution.status = "interrupted"
            execution.error = f"{type(exc).__name__}: {exc}"
            assistant = db.get(ChatMessage, execution.assistant_message_id)
            assistant.content = "本轮执行已中断，可以从保存的进度继续执行。"
            assistant.route = "interrupted"
            db.commit()
            if not isinstance(exc, Exception) or not streaming:
                raise
            yield {"event": "final", "data": {
                "run_id": str(execution.id), "message_id": str(execution.assistant_message_id),
                "route": "interrupted", "tool_calls": [], "answer": assistant.content,
                "citations": [], "resumable": True,
            }}


async def _conversation_response(payload: ChatRequest, db: Session) -> dict[str, Any]:
    async with aclosing(_chat_execution_events(db, payload=payload, streaming=False)) as events:
        async for event in events:
            if event["event"] == "final":
                return event["data"]
    raise RuntimeError("没有生成最终回答")


async def _conversation_sse(payload: ChatRequest, db: Session):
    async for event in _chat_execution_events(db, payload=payload):
        yield encode_sse(event)


@router.get("/runs/{run_id}")
async def chat_execution_status(run_id: uuid.UUID, db: Session = Depends(get_db)):
    execution = _owned_execution(db, run_id)
    return {
        "run_id": str(execution.id), "repo_id": str(execution.repo_id),
        "conversation_id": str(execution.conversation_id), "status": execution.status,
        "resumable": execution.status != "completed", "result": execution.result_json, "error": execution.error,
    }


@router.post("/runs/{run_id}/resume", response_model=ChatResponse)
async def resume_chat(run_id: uuid.UUID, db: Session = Depends(get_db)):
    execution = _owned_execution(db, run_id)
    async with aclosing(_chat_execution_events(db, execution=execution, streaming=False)) as events:
        async for event in events:
            if event["event"] == "final":
                return event["data"]
    raise RuntimeError("没有生成最终回答")


@router.post("/runs/{run_id}/resume/stream")
async def resume_chat_stream(run_id: uuid.UUID, db: Session = Depends(get_db)):
    execution = _owned_execution(db, run_id)

    async def events():
        async for event in _chat_execution_events(db, execution=execution):
            yield encode_sse(event)

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/plan")
async def chat_plan(payload: ChatRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return await _conversation_plan(payload, db)
    except WorkflowTargetResolutionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/plan/execute/stream")
async def chat_plan_execute_stream(payload: ChatPlanExecuteRequest, db: Session = Depends(get_db)) -> StreamingResponse:
    require_repo(db, payload.repo_id, "agent:run")
    if payload.conversation_id:
        require_owned_conversation(db, payload.repo_id, payload.conversation_id)
    return StreamingResponse(_conversation_plan_execute_sse(payload, db), media_type="text/event-stream")


@router.post("", response_model=ChatResponse)
async def chat(payload: ChatRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return await _conversation_response(payload, db)
    except ContextBudgetError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/stream")
async def chat_stream(payload: ChatRequest, db: Session = Depends(get_db)) -> StreamingResponse:
    require_repo(db, payload.repo_id, "agent:run")
    if payload.conversation_id:
        require_owned_conversation(db, payload.repo_id, payload.conversation_id)
    return StreamingResponse(_conversation_sse(payload, db), media_type="text/event-stream")


@router.post("/recommendations", response_model=PromptRecommendationResponse)
async def prompt_recommendations(payload: PromptRecommendationRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    require_repo(db, payload.repo_id)
    repo = _repo_or_404(db, payload.repo_id)
    issues, prs, runs = _repo_payload(repo.id, db)
    result = await RecommendationAgent().run(
        _recommendation_payload(repo, issues, prs, runs, payload.exclude, payload.limit),
        {"repo_id": str(repo.id)},
    )
    return {
        "agent": result["agent"],
        "suggestions": result["suggestions"],
    }
