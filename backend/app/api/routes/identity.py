import secrets
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import RepoInvite, RepoMember, User
from app.db.session import get_db
from app.services.permissions import IDENTITY_COOKIE, cookie_user, require_identity, require_repo, token_hash
from app.core.security import encrypt_token


router = APIRouter()
ShareRole = Literal["viewer", "developer", "maintainer"]


class RoleRequest(BaseModel):
    role: ShareRole


class InviteRequest(BaseModel):
    token: str = Field(min_length=20, max_length=128)


class CredentialRequest(BaseModel):
    token: SecretStr | None = None


def identity_payload(user: User) -> dict:
    return {"user_id": user.id, "has_github_credential": bool(user.github_token_encrypted)}


@router.post("/identity/bootstrap")
def bootstrap(request: Request, response: Response, db: Session = Depends(get_db)) -> dict:
    response.headers["Cache-Control"] = "no-store"
    user = cookie_user(db, request)
    if user is None:
        token = secrets.token_urlsafe(32)
        user = User(name="anonymous", role="viewer", identity_hash=token_hash(token))
        db.add(user)
        db.commit()
        response.set_cookie(
            IDENTITY_COOKIE, token, max_age=365 * 24 * 3600, httponly=True,
            samesite="lax", secure=request.url.scheme == "https" or settings.app_env.lower() == "production", path="/api",
        )
    return identity_payload(user)


@router.patch("/identity/github-credential")
def set_github_credential(
    payload: CredentialRequest, db: Session = Depends(get_db), user: User = Depends(require_identity),
) -> dict:
    value = payload.token.get_secret_value().strip() if payload.token else ""
    if value and not settings.token_encryption_key:
        raise HTTPException(503, "部署者需要先配置 TOKEN_ENCRYPTION_KEY")
    user.github_token_encrypted = encrypt_token(value, settings.token_encryption_key) if value else None
    db.commit()
    return identity_payload(user)


@router.get("/repos/{repo_id}/members")
def members(repo_id: UUID, db: Session = Depends(get_db), _user: User = Depends(require_identity)) -> list[dict]:
    require_repo(db, repo_id, "settings:manage")
    return [
        {"user_id": row.user_id, "role": row.role}
        for row in db.scalars(select(RepoMember).where(RepoMember.repo_id == repo_id))
    ]


@router.post("/repos/{repo_id}/invites", status_code=201)
def invite(
    repo_id: UUID, payload: RoleRequest, db: Session = Depends(get_db), _user: User = Depends(require_identity),
) -> dict:
    require_repo(db, repo_id, "settings:manage")
    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(hours=24)
    db.add(RepoInvite(token_hash=token_hash(token), repo_id=repo_id, role=payload.role, expires_at=expires_at))
    db.commit()
    return {"token": token, "expires_at": expires_at}


@router.post("/invites/accept")
def accept_invite(
    payload: InviteRequest, db: Session = Depends(get_db), user: User = Depends(require_identity),
) -> dict:
    now = datetime.now(timezone.utc)
    key = token_hash(payload.token)
    updated = db.execute(
        update(RepoInvite)
        .where(RepoInvite.token_hash == key, RepoInvite.used_at.is_(None), RepoInvite.expires_at > now)
        .values(used_at=now)
    )
    if updated.rowcount != 1:
        raise HTTPException(404, "邀请已失效")
    row = db.get(RepoInvite, key)
    membership = db.get(RepoMember, (row.repo_id, user.id))
    if membership is None:
        db.add(RepoMember(repo_id=row.repo_id, user_id=user.id, role=row.role))
    db.commit()
    return {"repo_id": row.repo_id, "role": membership.role if membership else row.role}


@router.patch("/repos/{repo_id}/members/{user_id}")
def change_role(
    repo_id: UUID, user_id: UUID, payload: RoleRequest,
    db: Session = Depends(get_db), _user: User = Depends(require_identity),
) -> dict:
    member = _editable_member(db, repo_id, user_id)
    member.role = payload.role
    db.commit()
    return {"user_id": user_id, "role": member.role}


@router.delete("/repos/{repo_id}/members/{user_id}")
def remove_member(
    repo_id: UUID, user_id: UUID, db: Session = Depends(get_db), _user: User = Depends(require_identity),
) -> dict:
    db.delete(_editable_member(db, repo_id, user_id))
    db.commit()
    return {"removed": True}


def _editable_member(db: Session, repo_id: UUID, user_id: UUID) -> RepoMember:
    require_repo(db, repo_id, "settings:manage")
    member = db.get(RepoMember, (repo_id, user_id))
    if member is None:
        raise HTTPException(404, "未找到仓库成员")
    if member.role == "owner":
        raise HTTPException(409, "仓库 Owner 无法移除或降级")
    return member
