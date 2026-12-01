"""Use a repository's current data while keeping evaluation state isolated."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import inspect
from sqlalchemy.orm import Session

from app.db.models import Document, Issue, PRFile, PRReviewComment, PullRequest, Repository, WorkflowRun
from app.evaluation.agent_fixtures import FixtureRuntime, fingerprint
from app.memory.chat_memory import EvidenceStore
from app.memory.memory_policy import current_memory_clause
from app.rag.knowledge_base import retrieve_knowledge
from app.rag.source_policy import RAG_SOURCE_TYPES
from app.rag.vector_store import MilvusUnavailableError
from app.services.code_analysis import _git_text


@dataclass
class RepositoryEvaluation:
    source_db: Session
    repo: Repository
    checkout: Path
    records: list[tuple[type, dict[str, Any]]]
    aliases: dict[str, str]
    target: dict[str, Any]
    materials_sha256: str


def capture_repository(db: Session, repo: Repository) -> RepositoryEvaluation:
    from app.api.routes.chat import _repo_checkout_path

    checkout = _repo_checkout_path(repo)
    commit = _git_text(["rev-parse", "HEAD"], checkout) if checkout.is_dir() else None
    aliases = {"repo": str(repo.id)}
    records: list[tuple[type, dict[str, Any]]] = []
    for model, prefix, number in (
        (Issue, "issue", "number"),
        (PullRequest, "pr", "number"),
        (WorkflowRun, "ci", "github_run_id"),
        (PRFile, None, None),
        (PRReviewComment, None, None),
        (Document, None, None),
    ):
        query = db.query(model)
        if model in (PRFile, PRReviewComment):
            query = query.join(PullRequest, model.pr_id == PullRequest.id).filter(PullRequest.repo_id == repo.id)
        else:
            query = query.filter(model.repo_id == repo.id)
        if model is Document:
            query = query.filter(Document.source_type.in_(RAG_SOURCE_TYPES), current_memory_clause())
        fields = [column.key for column in inspect(model).column_attrs]
        for row in query.order_by(model.id):
            identity = str(row.id)
            aliases[identity] = identity
            if prefix and (value := getattr(row, number)) is not None:
                aliases[f"{prefix}-{value}"] = identity
            records.append((model, {field: getattr(row, field) for field in fields}))

    target = {
        "repo_id": str(repo.id),
        "name": repo.full_name,
        "last_sync_at": repo.last_sync_at.isoformat() if repo.last_sync_at else None,
        "checkout_commit": commit,
        "captured_at": datetime.now(UTC).isoformat(),
    }
    digest = fingerprint({
        "records": [(model.__name__, values) for model, values in records],
        "repo_id": str(repo.id), "branch": repo.default_branch, "description": repo.description, "commit": commit,
    })
    return RepositoryEvaluation(db, repo, checkout, records, aliases, target, digest)


class RepositoryRuntime(FixtureRuntime):
    frozen_tools = ("report_agent.generate_weekly_report",)

    def __init__(self, source: RepositoryEvaluation, expected_refs: set[str]):
        super().__init__({})
        self.source = source
        self.expected_refs = expected_refs
        self.aliases.update(source.aliases)

    def seed(self):
        super().seed()
        real = self.source.repo
        for field in ("owner", "name", "full_name", "description", "default_branch"):
            setattr(self.repo, field, getattr(real, field))
        self.repo.local_path = str(self.source.checkout)
        for model, values in self.source.records:
            row = model(**values)
            self.db.add(row)
            self.rows[str(row.id)] = row
        self.db.commit()
        self.source_versions = {key: self._row_version(row) for key, row in self.rows.items()}

    async def semantic_searcher(self, repo, query, options, db):
        from app.api.routes.chat import _semantic_search
        return await _semantic_search(self.source.repo, query, options, self.source.source_db)

    async def context(self, message):
        self.prefetch_hits = await self._retrieve(message, 8)
        return await super().context(message)

    async def _retrieve(self, query, limit):
        try:
            hits, _, _ = await retrieve_knowledge(
                self.source.source_db, self.source.repo.id, query, top_k=limit,
            )
        except MilvusUnavailableError:
            return []
        return hits

    def search(self, repo_id, conversation_id, query, limit=8):
        hits = EvidenceStore(self.db).search(
            repo_id, conversation_id, query, limit=limit, rag_results=self.prefetch_hits,
        )
        self.acquire(hits)
        return hits

    def configure_tools(self, tools):
        super().configure_tools(tools)
        tools["repopilot_search_evidence"] = self.search_evidence

    async def search_evidence(self, args, context):
        query = str(args.get("query") or "").strip()
        limit = min(max(int(args.get("limit") or 8), 1), 20)
        hits = EvidenceStore(self.db).search(
            self.repo.id, self.conversation.id, query, limit=limit, rag_results=await self._retrieve(query, limit),
        )
        self.acquire(hits)
        return {"route": "search_evidence", "answer": json.dumps(hits, ensure_ascii=False, default=str),
                "citations": [{"type": item["source_type"], "id": item["source_id"], "title": item["title"]} for item in hits]}

    def snapshot(self, result):
        snapshot = super().snapshot(result)
        evidence_ids = {item["id"] for item in self.evidence}
        snapshot["aliases"] = {
            ref: identity for ref, identity in self.aliases.items()
            if ref in self.expected_refs or ref in {"repo", "conversation"}
        }
        snapshot["source_versions"] = {
            identity: self.source_versions[identity] for identity in evidence_ids if identity in self.source_versions
        }
        snapshot["initial_state"] = self.source.target
        return snapshot
