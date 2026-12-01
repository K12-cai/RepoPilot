import hashlib
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AuditLog, Conversation, RepoMember, Repository, User
from app.db.session import get_db

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "owner": {"repo:read", "repo:sync", "agent:run", "draft:create", "draft:approve", "eval:read", "settings:manage"},
    "maintainer": {"repo:read", "repo:sync", "agent:run", "draft:create", "draft:approve", "eval:read"},
    "developer": {"repo:read", "agent:run", "draft:create", "eval:read"},
    "viewer": {"repo:read", "eval:read"},
}


def ensure_demo_user(db: Session) -> User:
    user = db.query(User).order_by(User.created_at.asc()).first()
    if user is None:
        user = User(name="demo-owner", role="owner")
        db.add(user)
        db.commit()
        db.refresh(user)
    if not getattr(user, "role", None):
        user.role = "owner"
        db.commit()
        db.refresh(user)
    return user


IDENTITY_COOKIE = "repopilot_identity"


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def cookie_user(db: Session, request: Request) -> User | None:
    token = request.cookies.get(IDENTITY_COOKIE)
    return db.scalar(select(User).where(User.identity_hash == token_hash(token))) if token else None


def require_identity(request: Request, db: Session = Depends(get_db)) -> User:
    user = cookie_user(db, request)
    if user is None:
        raise HTTPException(401, "浏览器身份已失效，请刷新页面")
    db.info["actor"] = user
    return user


def actor_id(db: Session) -> UUID | None:
    user = db.info.get("actor")
    return user.id if user else None


def repo_ids_for(db: Session, permission: str = "repo:read"):
    roles = tuple(role for role, permissions in ROLE_PERMISSIONS.items() if permission in permissions)
    return select(RepoMember.repo_id).where(RepoMember.user_id == actor_id(db), RepoMember.role.in_(roles))


def require_repo(db: Session, repo_id: UUID, permission: str = "repo:read") -> Repository:
    repo = db.get(Repository, repo_id)
    user_id = actor_id(db)
    if repo is None:
        raise HTTPException(404, "未找到仓库")
    if user_id is None:
        # Internal jobs and direct service calls already carry a trusted repository.
        return repo
    membership = db.get(RepoMember, (repo_id, user_id), populate_existing=True)
    if membership is None:
        raise HTTPException(404, "未找到仓库")
    if permission not in ROLE_PERMISSIONS.get(membership.role, set()):
        raise HTTPException(403, "当前仓库角色没有此操作权限")
    return repo


def owned_conversations(db: Session):
    return select(Conversation.id).where(Conversation.user_id == actor_id(db), Conversation.status == "active")


def require_owned_conversation(db: Session, repo_id: UUID, conversation_id: UUID | None) -> Conversation:
    conversation = db.get(Conversation, conversation_id) if conversation_id else None
    user_id = actor_id(db)
    if (
        conversation is None or conversation.repo_id != repo_id or conversation.status != "active"
        or (user_id is not None and conversation.user_id != user_id)
    ):
        raise HTTPException(404, "未找到会话")
    return conversation


def write_audit_log(
    db: Session,
    *,
    user: User | None,
    repo_id=None,
    action: str,
    target_type: str | None = None,
    target_id: str | None = None,
    status: str = "success",
    request_json: dict | None = None,
    result_json: dict | None = None,
) -> AuditLog:
    row = AuditLog(
        user_id=user.id if user else None,
        repo_id=repo_id,
        action=action,
        target_type=target_type,
        target_id=target_id,
        status=status,
        request_json=request_json or {},
        result_json=result_json or {},
    )
    db.add(row)
    db.flush()
    return row
