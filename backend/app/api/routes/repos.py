import asyncio
import hashlib
import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlparse
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import RepoMember, ActionDraft, AgentRun, AgentTaskRun, AgentWorkflowRun, AnalysisResult, AuditLog, ChatFeedback, ChatMessage, ChatSession, CodeRelation, CodeSymbol, Conversation, ConversationMemory, Document, EvidenceItem, Issue, KnowledgeBaseConfig, KnowledgeGraphEdge, KnowledgeSourceDocument, MemoryCandidate, PRFile, PRReviewComment, ProjectIndexState, PullRequest, RecallEvent, Repository, RetrievalTestRun, ThreadMemory, ToolOutput, WorkflowRun, Workspace
from app.db.session import get_db
from app.schemas.repos import RepoConnectRequest, RepoConnectResponse, RepoResponse, RepoSyncRequest, RepoSyncResponse
from app.core.config import settings
from app.core.security import encrypt_token
from app.services.permissions import actor_id, repo_ids_for, require_repo
from app.services.github.client import GitHubClient
from app.services.code_analysis import sync_repository_code_analysis_by_id
from app.rag.vector_store import delete_milvus_documents
from app.services.repos_sync import sync_repository, sync_repository_by_id

router = APIRouter()
logger = logging.getLogger(__name__)

SUPPORTED_CONNECT_PROVIDERS = {"github", "github_compatible"}
GITHUB_HOSTS = {"github.com", "www.github.com"}


@dataclass(frozen=True)
class GitRemoteInfo:
    owner: str
    repo: str
    clone_url: str
    host: str | None = None
    default_branch: str | None = None


def _clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _resolve_user_path(raw_path: str, field_name: str) -> Path:
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        raise HTTPException(status_code=400, detail=f"{field_name} cannot be empty.")
    expanded = os.path.expandvars(os.path.expanduser(cleaned))
    path = Path(expanded)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _git_output(args: list[str], cwd: Path) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail="未找到 git 可执行文件，无法检查本地仓库。") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise HTTPException(status_code=400, detail=f"Failed to inspect local repository: {detail}") from exc
    return result.stdout.strip()


def _parse_git_remote_url(remote_url: str) -> GitRemoteInfo:
    value = remote_url.strip()
    host: str | None = None
    path = ""
    scp_like = re.match(r"^(?:[^@]+@)?(?P<host>[^:]+):(?P<path>.+)$", value)

    if scp_like and "://" not in value:
        host = scp_like.group("host")
        path = scp_like.group("path")
    else:
        parsed = urlparse(value)
        host = parsed.hostname or parsed.netloc or None
        path = parsed.path

    parts = [item.strip() for item in path.replace("\\", "/").strip("/").split("/") if item.strip()]
    if len(parts) < 2:
        raise HTTPException(status_code=400, detail=f"Cannot parse owner/repository from git remote URL: {remote_url}")

    owner = parts[-2]
    repo = re.sub(r"\.git$", "", parts[-1], flags=re.IGNORECASE)
    if not owner or not repo:
        raise HTTPException(status_code=400, detail=f"Cannot parse owner/repository from git remote URL: {remote_url}")
    return GitRemoteInfo(owner=owner, repo=repo, clone_url=value, host=host.lower() if host else None)


def _inspect_local_repository(raw_path: str) -> tuple[Path, GitRemoteInfo]:
    path = _resolve_user_path(raw_path, "local_path")
    if not path.exists() or not path.is_dir():
        raise HTTPException(status_code=400, detail=f"Local repository path does not exist or is not a directory: {path}")

    inside_work_tree = _git_output(["rev-parse", "--is-inside-work-tree"], path).lower()
    if inside_work_tree != "true":
        raise HTTPException(status_code=400, detail=f"Local path is not inside a git repository: {path}")

    repo_root = Path(_git_output(["rev-parse", "--show-toplevel"], path)).resolve()
    remote_url = _git_output(["remote", "get-url", "origin"], repo_root)
    remote_info = _parse_git_remote_url(remote_url)
    current_branch = _git_output(["branch", "--show-current"], repo_root) or None
    return repo_root, GitRemoteInfo(
        owner=remote_info.owner,
        repo=remote_info.repo,
        clone_url=remote_info.clone_url,
        host=remote_info.host,
        default_branch=current_branch,
    )


def _infer_provider(requested_provider: str | None, remote_host: str | None) -> str:
    provider = requested_provider or "github"
    if remote_host and remote_host not in GITHUB_HOSTS and provider == "github":
        return "github_compatible"
    return provider


def _effective_api_base_url(provider: str, raw_base_url: str | None, remote_host: str | None) -> str | None:
    if provider == "github":
        return "https://api.github.com"
    base_url = _clean_text(raw_base_url)
    if base_url:
        return base_url.rstrip("/")
    if remote_host and remote_host not in GITHUB_HOSTS:
        return f"https://{remote_host}/api/v3"
    return None


def _clone_target_from_parent(raw_parent: str, repo_name: str) -> Path:
    parent = _resolve_user_path(raw_parent, "clone_parent_dir")
    if parent.exists() and not parent.is_dir():
        raise HTTPException(status_code=400, detail=f"Download parent path is not a directory: {parent}")

    target = (parent / repo_name).resolve()
    if target.exists() and not target.is_dir():
        raise HTTPException(status_code=400, detail=f"Download target exists and is not a directory: {target}")
    if target.exists() and not (target / ".git").exists() and any(target.iterdir()):
        raise HTTPException(
            status_code=400,
            detail=f"Download target already exists and is not an empty git repository: {target}",
        )
    return target


def _managed_download_parent(raw_parent: str) -> Path:
    raw_parent = raw_parent.replace("\\", "/")
    windows = PureWindowsPath(raw_parent)
    path = windows if windows.drive else PurePosixPath(raw_parent)
    root = Path(settings.repo_download_dir).resolve()
    if path.anchor:
        host_root = settings.repo_downloads_root.replace("\\", "/")
        host_path = type(path)(host_root)
        if not path.is_absolute() or not host_path.is_absolute() or not path.is_relative_to(host_path):
            raise HTTPException(400, "此绝对路径不在 Docker 已挂载的仓库下载目录内。请填写相对目录，或配置 REPO_DOWNLOADS_ROOT。")
        path = path.relative_to(host_path)
    reserved = re.compile(r"^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}-", re.IGNORECASE)
    if any(
        part.startswith(".") or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
        or reserved.match(part) or re.search(r'[<>:"|?*\x00-\x1f]', part)
        for part in path.parts
    ):
        raise HTTPException(400, "下载目录包含不允许的路径段。")
    parent = root.joinpath(*path.parts)
    if parent.resolve() != parent or not parent.is_relative_to(root):
        raise HTTPException(400, "下载目录不能经过符号链接或离开挂载目录。")
    if parent.exists() and not parent.is_dir():
        raise HTTPException(400, "下载父目录必须是文件夹。")
    return parent


def remote_key(base_url: str | None, full_name: str) -> str:
    endpoint = (base_url or "https://api.github.com").rstrip("/").lower()
    return hashlib.sha256(f"{endpoint}/{full_name.casefold()}".encode()).hexdigest()


def _check_local_grant(path: Path, user_id: UUID) -> None:
    allowed = json.loads(settings.repo_local_path_grants).get(str(user_id), [])
    if path not in {Path(item).expanduser().resolve() for item in allowed}:
        raise HTTPException(403, "此服务器目录未授权给当前用户")


async def _initial_repository_sync(repo_id: UUID, payload: RepoSyncRequest) -> None:
    result, _ = await asyncio.gather(
        sync_repository_by_id(repo_id, payload),
        sync_repository_code_analysis_by_id(repo_id),
        return_exceptions=True,
    )
    if isinstance(result, Exception):
        logger.warning("Initial GitHub data sync for %s failed: %s", repo_id, type(result).__name__)


@router.post("/connect", response_model=RepoConnectResponse)
async def connect_repo(payload: RepoConnectRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)) -> RepoConnectResponse:
    importer_id = actor_id(db)
    local_path = _clean_text(payload.local_path)
    clone_parent_dir = _clean_text(payload.clone_parent_dir)
    owner = _clean_text(payload.owner)
    repo_name = _clean_text(payload.repo)
    requested_provider = payload.provider or "github"
    token = payload.token or payload.github_token
    if token and not settings.token_encryption_key:
        raise HTTPException(503, "部署者需要先配置 TOKEN_ENCRYPTION_KEY")
    if payload.repo_url:
        parsed = urlparse(payload.repo_url.strip())
        parts = parsed.path.strip("/").removesuffix(".git").split("/")
        if (parsed.scheme.lower() != "https" or parsed.netloc.lower() not in GITHUB_HOSTS or len(parts) != 2
            or parsed.query or parsed.fragment or local_path or requested_provider != "github"):
            raise HTTPException(400, "请输入完整的 GitHub 仓库链接")
        owner, repo_name = parts
    checkout_path: Path | None = None
    checkout_mode = "managed"
    remote_info: GitRemoteInfo | None = None

    if local_path:
        if importer_id:
            _check_local_grant(_resolve_user_path(local_path, "local_path"), importer_id)
        checkout_path, remote_info = _inspect_local_repository(local_path)
        if importer_id:
            _check_local_grant(checkout_path, importer_id)
        owner = remote_info.owner
        repo_name = remote_info.repo
        checkout_mode = "local"
    elif not owner or not repo_name:
        raise HTTPException(status_code=400, detail="Provide either a local repository path or owner/repository.")

    if importer_id and not all(
        item and item not in {".", ".."} and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", item)
        for item in (owner, repo_name)
    ):
        raise HTTPException(400, "GitHub 仓库所有者或名称格式无效")
    provider = _infer_provider(requested_provider, remote_info.host if remote_info else None)
    base_url = _effective_api_base_url(provider, payload.api_base_url, remote_info.host if remote_info else None)
    if importer_id and provider != "github":
        allowed_endpoints = {item.strip().rstrip("/") for item in settings.trusted_github_api_urls.split(",") if item.strip()}
        if not base_url or base_url.rstrip("/") not in allowed_endpoints:
            raise HTTPException(403, "此 GitHub API 地址未经部署者授权")
    if provider not in SUPPORTED_CONNECT_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"{provider} is not a supported repository provider.",
        )

    download_parent = None
    if not local_path and clone_parent_dir:
        if importer_id:
            download_parent = _managed_download_parent(clone_parent_dir)
        else:
            checkout_path = _clone_target_from_parent(clone_parent_dir, repo_name or "repository")

    full_name = f"{owner}/{repo_name}"
    effective_demo_mode = payload.demo_mode
    fallback_message: str | None = None
    repo_data = {
        "id": None,
        "description": "Local repository record",
        "default_branch": remote_info.default_branch if remote_info and remote_info.default_branch else "main",
        "clone_url": remote_info.clone_url if remote_info else f"https://github.com/{owner}/{repo_name}.git",
    }
    if not payload.demo_mode:
        try:
            repo_data = await GitHubClient(token or ("" if importer_id else None), base_url).get_repo(owner or "", repo_name or "")
        except Exception as exc:
            if importer_id or token or not settings.demo_mode:
                if isinstance(exc, httpx.RequestError):
                    raise HTTPException(502, "后端暂时无法连接 GitHub，请稍后重试接入。") from exc
                raise HTTPException(status_code=400, detail=f"Repository connection failed: {exc}") from exc
            effective_demo_mode = True
            fallback_message = (
                f"GitHub verification failed without a token: {exc}. "
                "Added the repository in local cache mode; add a token or retry later for full GitHub sync."
            )

    if importer_id and repo_data.get("private") and not token:
        raise HTTPException(403, "导入私有仓库需要自己的 GitHub 凭据")

    key = remote_key(base_url, full_name)
    repo_query = db.query(Repository).filter(Repository.imported_by_user_id == importer_id, Repository.remote_key == key)
    repo = repo_query.one_or_none()
    created = repo is None
    if created:
        repo = Repository(
            id=uuid4(), owner=owner or "", name=repo_name or "", full_name=full_name,
            imported_by_user_id=importer_id, remote_key=key,
        )
        db.add(repo)
    if download_parent is not None:
        leaf = f"{repo.id}-{repo.full_name.replace('/', '__')}"
        target = download_parent / leaf
        if target.is_symlink():
            raise HTTPException(400, "仓库下载目录不能是符号链接。")
        checkout_path = _clone_target_from_parent(str(download_parent), leaf)
    elif checkout_mode == "managed" and checkout_path is None and not created and repo.checkout_mode == "managed":
        checkout_path = Path(repo.local_path) if repo.local_path else None
    repo.owner = owner or repo.owner
    repo.name = repo_name or repo.name
    repo.provider = provider
    repo.api_base_url = base_url
    if token:
        repo.github_token_encrypted = encrypt_token(token, settings.token_encryption_key)
    repo.description = repo_data.get("description")
    repo.default_branch = repo_data.get("default_branch")
    repo.clone_url = repo_data.get("clone_url") or (remote_info.clone_url if remote_info else f"https://github.com/{owner}/{repo_name}.git")
    repo.local_path = str(checkout_path) if checkout_path else None
    repo.checkout_mode = checkout_mode
    repo.github_id = repo_data.get("id")
    try:
        if created and importer_id:
            db.flush()
            db.add(RepoMember(repo_id=repo.id, user_id=importer_id, role="owner"))
        db.commit()
    except IntegrityError:
        db.rollback()
        repo = repo_query.one_or_none() if created and importer_id else None
        if repo is None:
            raise
    db.refresh(repo)
    if not effective_demo_mode:
        background_tasks.add_task(
            _initial_repository_sync,
            repo.id,
            RepoSyncRequest(
                sync_issues=payload.sync_issues,
                sync_pull_requests=payload.sync_pull_requests,
                sync_workflow_runs=payload.sync_workflow_runs,
                limit=payload.initial_sync_limit,
            ),
        )
    elif fallback_message:
        background_tasks.add_task(sync_repository_code_analysis_by_id, repo.id)
    return RepoConnectResponse(
        repo_id=repo.id,
        full_name=repo.full_name,
        provider=repo.provider,
        api_base_url=repo.api_base_url,
        clone_url=repo.clone_url,
        local_path=repo.local_path,
        checkout_mode=repo.checkout_mode,
        default_branch=repo.default_branch,
        connected=True,
        demo_mode=effective_demo_mode,
        message=(
            fallback_message
            or (
                "Local repository connected."
                if effective_demo_mode
                else "仓库已连接，代码下载和 Issue、PR、CI 同步已安排。"
            )
        ),
        sync_status=("fallback" if fallback_message else "skipped") if effective_demo_mode else "queued",
        synced={"issues": 0, "pull_requests": 0, "workflow_runs": 0},
    )


@router.get("", response_model=list[RepoResponse])
async def list_repos(db: Session = Depends(get_db)) -> list[Repository]:
    if actor_id(db) is None:
        return db.query(Repository).filter(Repository.provider != "knowledge_base").order_by(Repository.updated_at.desc()).all()
    rows = (
        db.query(Repository, RepoMember.role)
        .join(RepoMember, RepoMember.repo_id == Repository.id)
        .filter(RepoMember.user_id == actor_id(db), Repository.provider != "knowledge_base")
        .order_by(Repository.updated_at.desc())
        .all()
    )
    for repo, role in rows:
        repo.role = role
    return [repo for repo, _role in rows]


@router.post("/{repo_id}/sync", response_model=RepoSyncResponse)
async def sync_repo(
    repo_id: UUID,
    payload: RepoSyncRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> RepoSyncResponse | JSONResponse:
    repo = require_repo(db, repo_id, "repo:sync")
    background_tasks.add_task(sync_repository_code_analysis_by_id, repo.id)
    try:
        return await sync_repository(db, repo, payload)
    except httpx.RequestError:
        db.rollback()
        return JSONResponse(
            status_code=502,
            content={"detail": "后端暂时无法从 GitHub 同步 Issue、PR 或 CI。代码下载仍会单独执行。"},
            background=background_tasks,
        )
    except HTTPException as exc:
        db.rollback()
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
            background=background_tasks,
        )


@router.post("/{repo_id}/select")
async def select_repo(repo_id: UUID, db: Session = Depends(get_db)) -> dict:
    repo = require_repo(db, repo_id, "repo:read")
    repo.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"repo_id": str(repo.id), "full_name": repo.full_name, "selected": True}


@router.delete("/{repo_id}")
async def delete_repo(repo_id: UUID, db: Session = Depends(get_db)) -> dict:
    repo = require_repo(db, repo_id, "settings:manage")
    from app.services.chat_checkpoints import delete_chat_checkpoints
    delete_chat_checkpoints(db, repo_id=repo.id)

    issue_ids = [item.id for item in db.query(Issue.id).filter(Issue.repo_id == repo.id).all()]
    pr_ids = [item.id for item in db.query(PullRequest.id).filter(PullRequest.repo_id == repo.id).all()]
    run_ids = [item.id for item in db.query(WorkflowRun.id).filter(WorkflowRun.repo_id == repo.id).all()]
    conversation_ids = [item.id for item in db.query(Conversation.id).filter(Conversation.repo_id == repo.id).all()]
    session_ids = [
        item.id
        for item in db.query(ChatSession.id)
        .filter(
            or_(
                ChatSession.repo_id == repo.id,
                ChatSession.conversation_id.in_(conversation_ids) if conversation_ids else False,
            )
        )
        .all()
    ]
    workflow_ids = [
        item.id
        for item in db.query(AgentWorkflowRun.id)
        .filter(
            or_(
                AgentWorkflowRun.repo_id == repo.id,
                AgentWorkflowRun.conversation_id.in_(conversation_ids) if conversation_ids else False,
            )
        )
        .all()
    ]

    for target_type, ids in [
        ("issue", issue_ids),
        ("pull_request", pr_ids),
        ("workflow_run", run_ids),
    ]:
        if ids:
            db.query(AnalysisResult).filter(
                AnalysisResult.target_type == target_type,
                AnalysisResult.target_id.in_(ids),
            ).delete(synchronize_session=False)

    knowledge_sources = (
        db.query(KnowledgeSourceDocument)
        .filter(KnowledgeSourceDocument.repo_id == repo.id)
        .all()
    )
    stored_paths = [Path(source.stored_path) for source in knowledge_sources]

    if pr_ids:
        db.query(PRFile).filter(PRFile.pr_id.in_(pr_ids)).delete(synchronize_session=False)
        db.query(PRReviewComment).filter(PRReviewComment.pr_id.in_(pr_ids)).delete(synchronize_session=False)
    db.query(Document).filter(Document.repo_id == repo.id).delete(synchronize_session=False)
    db.query(RetrievalTestRun).filter(RetrievalTestRun.repo_id == repo.id).delete(synchronize_session=False)
    db.query(KnowledgeSourceDocument).filter(KnowledgeSourceDocument.repo_id == repo.id).delete(synchronize_session=False)
    db.query(KnowledgeBaseConfig).filter(KnowledgeBaseConfig.repo_id == repo.id).delete(synchronize_session=False)
    db.query(KnowledgeGraphEdge).filter(KnowledgeGraphEdge.repo_id == repo.id).delete(synchronize_session=False)
    db.query(ProjectIndexState).filter(ProjectIndexState.repo_id == repo.id).delete(synchronize_session=False)
    db.query(CodeRelation).filter(CodeRelation.repo_id == repo.id).delete(synchronize_session=False)
    db.query(CodeSymbol).filter(CodeSymbol.repo_id == repo.id).delete(synchronize_session=False)
    db.query(ActionDraft).filter(ActionDraft.repo_id == repo.id).delete(synchronize_session=False)
    db.query(AuditLog).filter(AuditLog.repo_id == repo.id).delete(synchronize_session=False)
    db.query(ChatFeedback).filter(ChatFeedback.repo_id == repo.id).delete(synchronize_session=False)
    db.query(MemoryCandidate).filter(
        or_(
            MemoryCandidate.repo_id == repo.id,
            MemoryCandidate.conversation_id.in_(conversation_ids) if conversation_ids else False,
            MemoryCandidate.session_id.in_(session_ids) if session_ids else False,
        )
    ).delete(synchronize_session=False)
    db.query(RecallEvent).filter(
        or_(
            RecallEvent.repo_id == repo.id,
            RecallEvent.conversation_id.in_(conversation_ids) if conversation_ids else False,
        )
    ).delete(synchronize_session=False)
    if workflow_ids:
        db.query(AgentTaskRun).filter(AgentTaskRun.workflow_id.in_(workflow_ids)).delete(synchronize_session=False)
    db.query(AgentWorkflowRun).filter(
        or_(
            AgentWorkflowRun.repo_id == repo.id,
            AgentWorkflowRun.conversation_id.in_(conversation_ids) if conversation_ids else False,
        )
    ).delete(synchronize_session=False)
    db.query(ToolOutput).filter(
        or_(
            ToolOutput.repo_id == repo.id,
            ToolOutput.conversation_id.in_(conversation_ids) if conversation_ids else False,
        )
    ).delete(synchronize_session=False)
    db.query(ChatMessage).filter(
        or_(
            ChatMessage.repo_id == repo.id,
            ChatMessage.conversation_id.in_(conversation_ids) if conversation_ids else False,
        )
    ).delete(synchronize_session=False)
    db.query(ChatSession).filter(
        or_(
            ChatSession.repo_id == repo.id,
            ChatSession.conversation_id.in_(conversation_ids) if conversation_ids else False,
        )
    ).delete(synchronize_session=False)
    db.query(ConversationMemory).filter(
        or_(
            ConversationMemory.repo_id == repo.id,
            ConversationMemory.conversation_id.in_(conversation_ids) if conversation_ids else False,
        )
    ).delete(synchronize_session=False)
    db.query(ThreadMemory).filter(ThreadMemory.repo_id == repo.id).delete(synchronize_session=False)
    db.query(EvidenceItem).filter(
        or_(
            EvidenceItem.repo_id == repo.id,
            EvidenceItem.conversation_id.in_(conversation_ids) if conversation_ids else False,
        )
    ).delete(synchronize_session=False)
    db.query(AgentRun).filter(
        or_(
            AgentRun.repo_id == repo.id,
            AgentRun.conversation_id.in_(conversation_ids) if conversation_ids else False,
        )
    ).delete(synchronize_session=False)
    db.query(Conversation).filter(Conversation.repo_id == repo.id).delete(synchronize_session=False)
    db.query(Issue).filter(Issue.repo_id == repo.id).delete(synchronize_session=False)
    db.query(PullRequest).filter(PullRequest.repo_id == repo.id).delete(synchronize_session=False)
    db.query(WorkflowRun).filter(WorkflowRun.repo_id == repo.id).delete(synchronize_session=False)
    for workspace in db.query(Workspace).all():
        next_repo_ids = [item for item in (workspace.repo_ids or []) if str(item) != str(repo.id)]
        if next_repo_ids != (workspace.repo_ids or []):
            workspace.repo_ids = next_repo_ids
    db.delete(repo)
    db.commit()

    milvus_deleted = delete_milvus_documents(repo_id=repo.id, strict=False)
    removed_files = 0
    file_cleanup_errors: list[str] = []
    for path in stored_paths:
        try:
            if path.exists() and path.is_file():
                path.unlink()
                removed_files += 1
        except OSError as exc:
            file_cleanup_errors.append(f"{path}: {exc}")

    return {
        "repo_id": str(repo_id),
        "deleted": True,
        "cleanup": {
            "milvus_deleted": milvus_deleted,
            "removed_files": removed_files,
            "file_errors": file_cleanup_errors,
        },
    }


@router.get("/{repo_id}/sync-status")
async def sync_status(repo_id: UUID, db: Session = Depends(get_db)) -> dict:
    repo = require_repo(db, repo_id, "repo:read")
    return {
        "repo_id": str(repo.id),
        "status": "completed" if repo.last_sync_at else "not_started",
        "last_sync_at": repo.last_sync_at,
        "message": "最近一次同步已成功完成。" if repo.last_sync_at else "仓库还没有同步过。",
    }
