"""Durable, coalesced business-source indexing following a successful repository sync."""

import asyncio
import hashlib
import logging
import threading
import uuid
from collections import defaultdict, deque
from contextlib import contextmanager

from sqlalchemy import select, text, update
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Document, RepositoryRagIndex
from app.db.session import SessionLocal
from app.rag.embeddings import embed_knowledge_texts, embedding_contract
from app.rag.indexing import content_hash, repository_materials
from app.rag.source_policy import policy_metadata
from app.rag.vector_store import delete_milvus_documents, read_milvus_embeddings, upsert_milvus_documents

logger = logging.getLogger(__name__)
_LOCAL_LOCKS = tuple(threading.RLock() for _ in range(64))


@contextmanager
def repository_index_lock(db: Session, repo_id):
    """Hold a repo-wide lease across per-source commits (including multi-worker MySQL)."""
    bind = db.get_bind()
    if bind.dialect.name != "mysql":
        with _LOCAL_LOCKS[uuid.UUID(str(repo_id)).int % len(_LOCAL_LOCKS)]:
            yield
        return
    resource = "repopilot-rag-" + hashlib.sha256(str(repo_id).encode()).hexdigest()[:48]
    with bind.connect() as connection:
        acquired = connection.scalar(text("SELECT GET_LOCK(:resource, 30)"), {"resource": resource})
        if acquired != 1:
            raise TimeoutError("Could not acquire repository RAG index lock")
        try:
            yield
        finally:
            try:
                connection.execute(text("SELECT RELEASE_LOCK(:resource)"), {"resource": resource})
            except Exception:
                connection.invalidate()
                logger.warning("Failed to release repository RAG index lock")


def request_index_check(db: Session, repo_id) -> None:
    """Enqueue in the same transaction as the business snapshot."""
    values = dict(repo_id=repo_id, requested_generation=1, completed_generation=0, status="queued")
    dialect = db.get_bind().dialect.name
    if dialect == "mysql":
        statement = mysql_insert(RepositoryRagIndex).values(**values)
        db.execute(statement.on_duplicate_key_update(
            requested_generation=RepositoryRagIndex.requested_generation + 1, status="queued",
        ))
    elif dialect == "sqlite":
        statement = sqlite_insert(RepositoryRagIndex).values(**values)
        db.execute(statement.on_conflict_do_update(
            index_elements=[RepositoryRagIndex.repo_id],
            set_={"requested_generation": RepositoryRagIndex.requested_generation + 1, "status": "queued"},
        ))
    else:
        state = db.get(RepositoryRagIndex, repo_id, with_for_update=True)
        if state is None:
            db.add(RepositoryRagIndex(**values))
        else:
            state.requested_generation += 1
            state.status = "queued"


def _set_state(db: Session, repo_id, **fields) -> None:
    db.execute(update(RepositoryRagIndex).where(RepositoryRagIndex.repo_id == repo_id).values(**fields))
    db.commit()


def _retry_contaminated_vectors(db: Session, repo_id, pending: dict) -> set[str]:
    new_ids = [uuid.UUID(value) for value in pending.get("new_ids", [])]
    if new_ids:
        committed = set(db.scalars(select(Document.id).where(Document.repo_id == repo_id, Document.id.in_(new_ids))))
        orphaned = [value for value in new_ids if value not in committed]
        if orphaned:
            delete_milvus_documents(repo_id=repo_id, document_ids=orphaned)
    # Any previously matched vector may have been upserted before a SQL failure.
    return {str(value) for value in pending.get("touched_ids", [])}


def _reconcile_source(db: Session, repo_id, material, contract, pending: dict | None) -> None:
    source_key = [material.source_type, str(material.source_id)]
    retrying = bool(pending and pending.get("source") == source_key)
    touched = _retry_contaminated_vectors(db, repo_id, pending) if retrying else set()
    old = db.scalars(select(Document).where(
        Document.repo_id == repo_id, Document.source_type == material.source_type, Document.source_id == material.source_id,
    ).order_by(Document.created_at, Document.id)).all()
    fingerprint = material.fingerprint(contract)
    if not retrying and old and all((doc.meta or {}).get("source_index_hash") == fingerprint for doc in old):
        return

    desired = material.chunks(contract)
    embedding_meta = {f"embedding_{key}": value for key, value in contract.items()}
    available = defaultdict(deque)
    for doc in old:
        metadata = doc.meta or {}
        if all(metadata.get(key) == value for key, value in embedding_meta.items()):
            available[content_hash(doc.title, doc.content)].append(doc)

    used, new_ids, raw = set(), [], []
    reserved = {doc.id for doc in old}
    for i, chunk in enumerate(desired):
        metadata = {**chunk.metadata, **policy_metadata(material.source_type), **embedding_meta}
        candidates = available[metadata["chunk_content_hash"]]
        prior = candidates.popleft() if candidates else None
        if prior is not None:
            doc_id = prior.id
            used.add(doc_id)
        else:
            salt = 0
            while True:
                doc_id = uuid.uuid5(repo_id, f"{material.source_type}/{material.source_id}/{fingerprint}/{i}/{salt}")
                if doc_id not in reserved:
                    break
                salt += 1
            reserved.add(doc_id)
            new_ids.append(doc_id)
        old_meta = prior.meta or {} if prior is not None else {}
        update_vector = (prior is None or old_meta.get("chunk_metadata_hash") != metadata["chunk_metadata_hash"]
                         or str(doc_id) in touched)
        raw.append((Document(id=doc_id, repo_id=repo_id, source_type=material.source_type,
                             source_id=material.source_id, title=chunk.title, content=chunk.content, meta=metadata),
                    prior is not None, update_vector))

    removed = [doc.id for doc in old if doc.id not in used]
    ops = [(document, matched) for document, matched, changed in raw if changed]
    if not raw and not removed and not retrying:
        return
    manifest = {
        "source": source_key, "new_ids": [str(value) for value in new_ids],
        "touched_ids": [str(doc.id) for doc, matched in ops if matched],
    }
    # Persist IDs before any vector changes. A retry can clean partial new rows and
    # restore metadata on reused rows without inventing new Document identities.
    _set_state(db, repo_id, pending=manifest)
    vectors = read_milvus_embeddings([doc.id for doc, matched in ops if matched])
    missing = [doc for doc, _ in ops if str(doc.id) not in vectors]
    if missing:
        calculated = embed_knowledge_texts([f"{doc.title}\n{doc.content}" for doc in missing], **contract)
        if len(calculated) != len(missing):
            raise ValueError("embedding count does not match source changes")
        vectors.update((str(doc.id), vector) for doc, vector in zip(missing, calculated, strict=True))
    if ops:
        documents = [doc for doc, _ in ops]
        upsert_milvus_documents(documents, [vectors[str(doc.id)] for doc in documents])
    if removed:
        delete_milvus_documents(repo_id=repo_id, document_ids=removed)

    for document, matched, _ in raw:
        if matched:
            db.execute(update(Document).where(Document.id == document.id, Document.repo_id == repo_id).values(meta=document.meta))
        else:
            db.add(document)
    for document_id in removed:
        old_document = db.get(Document, document_id)
        if old_document is not None:
            db.delete(old_document)
    db.flush()
    _set_state(db, repo_id, pending=None)


def run_repository_index_check(db: Session, repo_id: uuid.UUID) -> None:
    with repository_index_lock(db, repo_id):
        state = db.get(RepositoryRagIndex, repo_id, populate_existing=True)
        if state is None or state.completed_generation >= state.requested_generation:
            return
        generation, pending = state.requested_generation, state.pending
        _set_state(db, repo_id, status="running", last_error=None)
        try:
            materials = list(repository_materials(db, repo_id))
            contract = embedding_contract()
            if pending:
                # Resolve interrupted work first, including the case where that business row disappeared.
                source = pending.get("source")
                first = next((item for item in materials if [item.source_type, str(item.source_id)] == source), None)
                if first is None:
                    _retry_contaminated_vectors(db, repo_id, pending)
                    _set_state(db, repo_id, pending=None)
                else:
                    _reconcile_source(db, repo_id, first, contract, pending)
                    materials.remove(first)
            for material in materials:
                _reconcile_source(db, repo_id, material, contract, None)
            db.rollback()
            state = db.get(RepositoryRagIndex, repo_id, with_for_update=True, populate_existing=True)
            if state is not None:
                state.completed_generation = generation
                state.status = "queued" if state.requested_generation > generation else "completed"
                db.commit()
        except Exception as exc:
            db.rollback()
            _set_state(db, repo_id, status="failed", last_error=type(exc).__name__)
            raise


def _drain_once() -> bool:
    with SessionLocal() as db:
        queued = list(db.scalars(select(RepositoryRagIndex.repo_id).where(
            RepositoryRagIndex.requested_generation > RepositoryRagIndex.completed_generation,
        ).limit(50)))
    failed = False
    for repo_id in queued:
        try:
            with SessionLocal() as db:
                run_repository_index_check(db, repo_id)
        except Exception as exc:
            failed = True
            logger.warning("RAG index check failed for %s (%s)", repo_id, type(exc).__name__)
    return failed


async def repository_rag_index_loop() -> None:
    while True:
        try:
            failed = await asyncio.to_thread(_drain_once)
        except Exception as exc:
            logger.warning("RAG index polling failed (%s)", type(exc).__name__)
            failed = True
        await asyncio.sleep(30 if failed else 2)
