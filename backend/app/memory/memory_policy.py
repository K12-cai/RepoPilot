"""Current project-memory visibility. SQL lifecycle fields are authoritative."""
import uuid
from typing import Any

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from app.db.models import Document


def current_memory_clause():
    return or_(
        Document.source_type != "memory_note",
        and_(Document.superseded.is_(False), Document.valid_to.is_(None)),
    )


def is_current_document(doc: Document) -> bool:
    return doc.source_type != "memory_note" or (not doc.superseded and doc.valid_to is None)


def document_metadata(doc: Document) -> dict[str, Any]:
    metadata = dict(doc.meta or {})
    if doc.source_type == "memory_note":
        metadata.update(
            created_at=doc.created_at.isoformat() if doc.created_at else None,
            valid_from=(doc.valid_from or doc.created_at).isoformat() if (doc.valid_from or doc.created_at) else None,
            valid_to=doc.valid_to.isoformat() if doc.valid_to else None,
            superseded=bool(doc.superseded),
            superseded_by=str(doc.superseded_by) if doc.superseded_by else None,
        )
    return metadata


def filter_current_memory_results(
    db: Session, repo_id: uuid.UUID | str | None, items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Reject stale vector/evidence copies, including orphaned rows after a failed SQL commit."""
    source_ids = set()
    for item in items:
        if item.get("source_type") == "memory_note":
            try:
                source_ids.add(uuid.UUID(str(item.get("source_id"))))
            except (ValueError, TypeError):
                pass
    active = {}
    if source_ids and repo_id:
        rows = db.query(Document).filter(
            Document.repo_id == uuid.UUID(str(repo_id)),
            Document.source_type == "memory_note",
            Document.source_id.in_(source_ids),
            current_memory_clause(),
        ).all()
        active = {str(doc.source_id): doc for doc in rows}
    output = []
    for item in items:
        if item.get("source_type") != "memory_note":
            output.append(item)
            continue
        doc = active.get(str(item.get("source_id")))
        if doc is not None:
            output.append({**item, "metadata": document_metadata(doc)})
    return output
