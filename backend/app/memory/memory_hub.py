import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.services.permissions import actor_id, owned_conversations
from app.db.models import (
    Document,
    EvidenceItem,
    MemoryCandidate,
    ProjectIndexState,
    RecallEvent,
    Repository,
)
from app.rag.vector_store import milvus_runtime_status
from app.memory.memory_notes import reconcile_memory_note
from app.services.llm.client import LLMClient


def record_recall_event(
    db: Session,
    *,
    repo_id: uuid.UUID | None,
    conversation_id: uuid.UUID | None,
    tool_name: str,
    query: str,
    results: list[dict[str, Any]] | None = None,
    citations: list[dict[str, Any]] | None = None,
    scope: str = "project",
    mode: str = "hybrid",
    status: str = "success",
    metadata: dict[str, Any] | None = None,
) -> RecallEvent:
    safe_results = [_recall_result_payload(item) for item in (results or [])[:12]]
    event = RecallEvent(
        repo_id=repo_id,
        conversation_id=conversation_id,
        tool_name=tool_name,
        query=query.strip(),
        scope=scope,
        mode=mode,
        status=status,
        result_count=len(results or []),
        results_json=safe_results,
        citations_json=(citations or [])[:12],
        meta=metadata or {},
    )
    db.add(event)
    db.flush()
    return event


def list_recall_events(
    db: Session,
    *,
    repo_id: uuid.UUID,
    conversation_id: uuid.UUID | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    query = db.query(RecallEvent).filter(RecallEvent.repo_id == repo_id)
    if actor_id(db):
        query = query.filter(RecallEvent.conversation_id.in_(owned_conversations(db)))
    if conversation_id:
        query = query.filter(RecallEvent.conversation_id == conversation_id)
    rows = query.order_by(RecallEvent.created_at.desc()).limit(min(max(limit, 1), 100)).all()
    return [_recall_event_payload(row) for row in rows]


def memory_status(db: Session, repo: Repository) -> dict[str, Any]:
    recalls = db.query(RecallEvent).filter(RecallEvent.repo_id == repo.id)
    candidates = db.query(MemoryCandidate.status, func.count(MemoryCandidate.id)).filter(MemoryCandidate.repo_id == repo.id)
    evidence = db.query(EvidenceItem.source_type, func.count(EvidenceItem.id)).filter(EvidenceItem.repo_id == repo.id)
    if actor_id(db):
        scope = owned_conversations(db)
        recalls = recalls.filter(RecallEvent.conversation_id.in_(scope))
        candidates = candidates.filter(MemoryCandidate.conversation_id.in_(scope))
        evidence = evidence.filter(or_(EvidenceItem.conversation_id.is_(None), EvidenceItem.conversation_id.in_(scope)))
    index_state = db.query(ProjectIndexState).filter(ProjectIndexState.repo_id == repo.id).one_or_none()
    source_counts = dict(
        db.query(Document.source_type, func.count(Document.id))
        .filter(Document.repo_id == repo.id)
        .group_by(Document.source_type)
        .all()
    )
    evidence_counts = dict(evidence.group_by(EvidenceItem.source_type).all())
    candidate_counts = dict(candidates.group_by(MemoryCandidate.status).all())
    latest_recall = recalls.order_by(RecallEvent.created_at.desc()).first()
    return {
        "repo_id": repo.id,
        "index": {
            "status": index_state.status if index_state else "missing",
            "docs_indexed": index_state.docs_indexed if index_state else 0,
            "docs_total": index_state.docs_total if index_state else 0,
            "last_scan_at": index_state.last_scan_at.isoformat() if index_state and index_state.last_scan_at else None,
            "error_message": index_state.error_message if index_state else None,
            "summary_json": index_state.summary_json if index_state else None,
        },
        "documents": {
            "total": sum(int(value) for value in source_counts.values()),
            "by_source_type": source_counts,
        },
        "evidence": {
            "total": sum(int(value) for value in evidence_counts.values()),
            "by_source_type": evidence_counts,
        },
        "recall": {
            "total": recalls.count(),
            "latest_at": latest_recall.created_at.isoformat() if latest_recall and latest_recall.created_at else None,
        },
        "candidates": {
            "total": sum(int(value) for value in candidate_counts.values()),
            "by_status": candidate_counts,
            "pending": int(candidate_counts.get("pending") or 0),
        },
        "vector": milvus_runtime_status(),
    }


def capture_memory_candidates(
    db: Session,
    *,
    repo_id: uuid.UUID | None,
    conversation_id: uuid.UUID | None,
    session_id: uuid.UUID | None,
    memory_update: dict[str, Any],
) -> list[MemoryCandidate]:
    if repo_id is None:
        return []
    specs = [
        ("decision", memory_update.get("decisions") or []),
        ("fact", memory_update.get("facts") or []),
        ("preference", memory_update.get("project_preferences") or []),
        ("repo_context", memory_update.get("repo_context") or []),
    ]
    created: list[MemoryCandidate] = []
    for kind, values in specs:
        for value in values:
            content = str(value or "").strip()
            if not content or _candidate_exists(db, repo_id, conversation_id, kind, content):
                continue
            candidate = MemoryCandidate(
                repo_id=repo_id,
                conversation_id=conversation_id,
                session_id=session_id,
                kind=kind,
                title=_candidate_title(kind, content),
                content=content,
                status="pending",
                source="session_sealer",
                meta={"memory_update_key": kind, "captured_at": datetime.now(timezone.utc).isoformat()},
            )
            db.add(candidate)
            created.append(candidate)
    if created:
        db.flush()
    return created


def list_memory_candidates(
    db: Session,
    *,
    repo_id: uuid.UUID,
    status: str | None = "pending",
    limit: int = 50,
) -> list[dict[str, Any]]:
    query = db.query(MemoryCandidate).filter(MemoryCandidate.repo_id == repo_id)
    if actor_id(db):
        query = query.filter(MemoryCandidate.conversation_id.in_(owned_conversations(db)))
    if status and status != "all":
        query = query.filter(MemoryCandidate.status == status)
    rows = query.order_by(MemoryCandidate.created_at.desc()).limit(min(max(limit, 1), 100)).all()
    return [_candidate_payload(row) for row in rows]


async def approve_memory_candidate(
    db: Session, repo: Repository, candidate_id: uuid.UUID, *, llm: LLMClient | None = None,
) -> tuple[MemoryCandidate, Document]:
    db.query(Repository).filter(Repository.id == repo.id).with_for_update().one()
    candidate = _candidate_or_none(db, repo.id, candidate_id, for_update=True)
    if candidate is None or candidate.kind == "task" or candidate.status not in {"pending", "approved"}:
        raise ValueError("candidate_not_found")
    if candidate.status == "approved":
        doc_id = (candidate.meta or {}).get("approved_document_id")
        doc = db.get(Document, uuid.UUID(doc_id)) if doc_id else None
        if doc is None:
            raise ValueError("approved_document_not_found")
        return candidate, doc
    doc, action = await reconcile_memory_note(
        db, repo, title=candidate.title, content=candidate.content,
        metadata={
            **(candidate.meta or {}),
            "display_title": candidate.title,
            "candidate_id": str(candidate.id),
            "candidate_kind": candidate.kind,
            "source": "approved_memory_candidate",
        },
        llm=llm,
    )
    candidate.status = "approved"
    candidate.reviewed_at = doc.valid_from if action != "ignore" else datetime.now(timezone.utc)
    candidate.meta = {**(candidate.meta or {}), "approved_document_id": str(doc.id), "memory_action": action}
    db.flush()
    return candidate, doc


def reject_memory_candidate(db: Session, repo: Repository, candidate_id: uuid.UUID) -> MemoryCandidate:
    candidate = _candidate_or_none(db, repo.id, candidate_id)
    if candidate is None or candidate.status != "pending":
        raise ValueError("candidate_not_found")
    candidate.status = "rejected"
    candidate.reviewed_at = datetime.now(timezone.utc)
    db.flush()
    return candidate


def _candidate_or_none(
    db: Session, repo_id: uuid.UUID, candidate_id: uuid.UUID, *, for_update: bool = False,
) -> MemoryCandidate | None:
    query = db.query(MemoryCandidate).filter(MemoryCandidate.repo_id == repo_id, MemoryCandidate.id == candidate_id)
    if actor_id(db):
        query = query.filter(MemoryCandidate.conversation_id.in_(owned_conversations(db)))
    return (query.with_for_update().populate_existing() if for_update else query).one_or_none()


def _candidate_exists(db: Session, repo_id: uuid.UUID, conversation_id: uuid.UUID | None, kind: str, content: str) -> bool:
    candidates = db.query(MemoryCandidate).filter(
        MemoryCandidate.repo_id == repo_id, MemoryCandidate.kind == kind,
        MemoryCandidate.content == content, MemoryCandidate.status.in_(["pending", "approved"]),
    ).all()
    for candidate in candidates:
        if candidate.status == "pending":
            if candidate.conversation_id == conversation_id:
                return True
            continue
        document_id = (candidate.meta or {}).get("approved_document_id")
        if document_id:
            document = db.get(Document, uuid.UUID(str(document_id)))
            if document is not None and not document.superseded and document.valid_to is None:
                return True
    return False


def _candidate_title(kind: str, content: str) -> str:
    labels = {
        "decision": "决策",
        "fact": "事实",
        "task": "任务",
        "preference": "偏好",
        "repo_context": "项目上下文",
    }
    return f"{labels.get(kind, kind)}：{_clip(content, 80)}"


def _recall_result_payload(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": str(item.get("title") or ""),
        "source_type": str(item.get("source_type") or ""),
        "source_id": str(item.get("source_id") or ""),
        "score": item.get("score"),
        "snippet": _clip(str(item.get("snippet") or ""), 260),
        "metadata": item.get("metadata") or {},
        "retrieval": item.get("retrieval") or {},
    }


def _recall_event_payload(row: RecallEvent) -> dict[str, Any]:
    return {
        "id": row.id,
        "repo_id": row.repo_id,
        "conversation_id": row.conversation_id,
        "tool_name": row.tool_name,
        "query": row.query,
        "scope": row.scope,
        "mode": row.mode,
        "status": row.status,
        "result_count": row.result_count,
        "results": row.results_json or [],
        "citations": row.citations_json or [],
        "metadata": row.meta or {},
        "created_at": row.created_at,
    }


def _candidate_payload(row: MemoryCandidate) -> dict[str, Any]:
    return {
        "id": row.id,
        "repo_id": row.repo_id,
        "conversation_id": row.conversation_id,
        "session_id": row.session_id,
        "kind": row.kind,
        "title": row.title,
        "content": row.content,
        "status": row.status,
        "source": row.source,
        "metadata": row.meta or {},
        "created_at": row.created_at,
        "reviewed_at": row.reviewed_at,
    }


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join((text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "..."
