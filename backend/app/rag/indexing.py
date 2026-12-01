from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timezone

from sqlalchemy.orm import Session, selectinload

from app.db.models import Issue, KnowledgeBaseConfig, PullRequest, Repository, WorkflowRun
from app.rag.chunking import chunk_document
from app.rag.embeddings import embed_knowledge_texts, embedding_contract
from app.rag.vector_store import DocumentPayload, replace_documents

SYNCED_REPO_SOURCE_TYPES = ["issue", "pull_request", "workflow_run"]
DOCUMENT_CHUNK_CHARS, DOCUMENT_OVERLAP = 800, 100
PR_CHUNK_CHARS, PR_OVERLAP = 1000, 100
CI_LOG_CHUNK_CHARS, CI_LOG_OVERLAP = 1200, 150
CI_LOG_TOTAL_CHARS = 48_000
# Match the headers produced by the GitHub Actions ZIP reader.
_LOG_FILE_HEADER = re.compile(r"(?m)^### ([^\r\n]+\.(?:txt|log))[ \t]*\r?$", re.I)


def sanitize_ci_log(text: str) -> str:
    sanitized = re.sub(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        "[REDACTED_PRIVATE_KEY]",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    sanitized = re.sub(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b", "[REDACTED_GITHUB_TOKEN]", sanitized)
    sanitized = re.sub(r"\bAKIA[A-Z0-9]{16}\b", "[REDACTED_AWS_ACCESS_KEY]", sanitized)
    sanitized = re.sub(
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
        "[REDACTED_JWT]",
        sanitized,
    )
    sanitized = re.sub(
        r"(?i)\b(authorization\s*:\s*bearer)\s+[^\s,;]+",
        r"\1 [REDACTED]",
        sanitized,
    )
    sanitized = re.sub(r"(?i)(::add-mask::)[^\r\n]+", r"\1[REDACTED]", sanitized)
    return re.sub(
        r"(?i)\b([a-z0-9_]*(?:api[_-]?key|access[_-]?key|access[_-]?token|auth[_-]?token|"
        r"token|secret|password|passwd|private[_-]?key|client[_-]?secret|account[_-]?key)[a-z0-9_]*)"
        r"(\s*[:=]\s*)([^\s,;]+)",
        r"\1\2[REDACTED]",
        sanitized,
    )


def _iso(value) -> str | None:
    if value is None:
        return None
    value = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return value.isoformat()


def stable_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def content_hash(title: str, body: str) -> str:
    return hashlib.sha256(f"{title}\n{body}".encode()).hexdigest()


@dataclass(frozen=True)
class Material:
    source_type: str
    source_id: uuid.UUID
    title: str
    metadata: dict
    parts: list[tuple[str, str, dict]]
    size: int
    overlap: int

    def fingerprint(self, contract: dict) -> str:
        return stable_hash([1, self.title, self.metadata, self.parts, self.size, self.overlap, contract])

    def chunks(self, contract: dict) -> list[DocumentPayload]:
        version = self.fingerprint(contract)
        payloads = []
        for path, text, meta in self.parts:
            for item in chunk_document(text, path, self.size, self.overlap):
                body = item["content"]
                position = {key: value for key, value in item.items() if key != "content"}
                # The group path controls parent identity; expose a real repository path where one exists.
                position.pop("path", None)
                data = {**self.metadata, **position, **meta, "version": version}
                data["chunk_metadata_hash"] = stable_hash(data)
                data["source_index_hash"] = version
                data["chunk_content_hash"] = content_hash(self.title, body)
                payloads.append(DocumentPayload(
                    source_type=self.source_type, source_id=self.source_id, title=self.title, content=body, metadata=data,
                ))
        return payloads


def _ci_parts(text: str) -> tuple[list[tuple[str, str, dict]], bool]:
    sanitized = sanitize_ci_log(text.strip())
    bounded = sanitized[:CI_LOG_TOTAL_CHARS]
    headers = list(_LOG_FILE_HEADER.finditer(bounded))
    parts = []
    if not headers or bounded[:headers[0].start()].strip():
        prefix = bounded[:headers[0].start()] if headers else bounded
        parts.append(("workflow.log", prefix, {}))
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(bounded)
        log_file = header.group(1)
        parts.append((f"logs/{index}.log", bounded[header.end():end], {"log_file": log_file}))
    return parts, len(sanitized) > len(bounded)


def repository_materials(db: Session, repo_id: uuid.UUID) -> Iterator[Material]:
    for issue in db.query(Issue).filter_by(repo_id=repo_id).order_by(Issue.id):
        meta = {
            "number": issue.number, "labels": sorted(issue.labels or []), "state": issue.state,
            "author": issue.author, "assignees": sorted(issue.assignees or []),
            "created_at": _iso(issue.created_at), "updated_at": _iso(issue.updated_at), "closed_at": _iso(issue.closed_at),
        }
        title = issue.title[:500]
        yield Material("issue", issue.id, title, meta, [
            (f"issues/{issue.number}.md", issue.body or title, {}),
        ], DOCUMENT_CHUNK_CHARS, DOCUMENT_OVERLAP)

    prs = db.query(PullRequest).options(selectinload(PullRequest.files), selectinload(PullRequest.review_comments))
    for pr in prs.filter_by(repo_id=repo_id).order_by(PullRequest.id):
        meta = {
            "number": pr.number, "state": pr.state, "author": pr.author,
            "files": sorted(file.filename for file in pr.files),
            "base_branch": pr.base_branch, "head_branch": pr.head_branch, "commit_sha": pr.head_sha,
            "created_at": _iso(pr.created_at), "updated_at": _iso(pr.updated_at), "merged_at": _iso(pr.merged_at),
        }
        title = pr.title[:500]
        parts = [(f"pr/{pr.number}/body.md", pr.body or title, {"part": "body"})]
        comments = sorted(pr.review_comments, key=lambda comment: (
            comment.github_comment_id or 0, comment.path or "", comment.line or 0, comment.body or "",
        ))
        for i, comment in enumerate(comments):
            identifier = comment.github_comment_id or f"local-{i}"
            parts.append((f"pr/{pr.number}/review/{identifier}.md", comment.body or "", {
                "part": "review", "review_id": identifier, "review_author": comment.author,
                "path": comment.path, "review_line": comment.line,
            }))
        yield Material("pull_request", pr.id, title, meta, parts, PR_CHUNK_CHARS, PR_OVERLAP)

    for run in db.query(WorkflowRun).filter_by(repo_id=repo_id).order_by(WorkflowRun.id):
        parts, truncated = _ci_parts(run.logs_text or "") if run.conclusion == "failure" else ([], False)
        meta = {
            "status": run.status, "conclusion": run.conclusion, "html_url": run.html_url,
            "jobs": [job.get("name") for job in (run.jobs or []) if isinstance(job, dict)],
            "created_at": _iso(run.created_at), "updated_at": _iso(run.updated_at),
            "commit_sha": run.head_sha, "run_attempt": run.run_attempt,
            "logs_truncated": truncated, "secrets_redacted": True,
        }
        yield Material("workflow_run", run.id, run.name[:500], meta, parts, CI_LOG_CHUNK_CHARS, CI_LOG_OVERLAP)


def index_repository_documents(
    db: Session,
    repo_id,
    *,
    generate_embeddings: bool = True,
    sync_vector_store: bool = True,
) -> int:
    if db.get(Repository, repo_id) is None:
        return 0
    config = db.query(KnowledgeBaseConfig).filter_by(repo_id=repo_id).one_or_none()
    contract = ({"provider": config.embedding_provider, "model": config.embedding_model,
                 "dimensions": config.embedding_dimensions} if config else embedding_contract())
    payloads = [chunk for material in repository_materials(db, repo_id) for chunk in material.chunks(contract)]
    vectors = None
    info = None
    if generate_embeddings and config is not None and payloads:
        vectors = embed_knowledge_texts([f"{item.title}\n{item.content}" for item in payloads], **contract)
        info = {f"embedding_{key}": value for key, value in contract.items()}
    return len(replace_documents(
        db, repo_id, SYNCED_REPO_SOURCE_TYPES, payloads, commit=False, vectors=vectors,
        embedding_info=info, generate_embeddings=generate_embeddings, sync_vector_store=sync_vector_store,
    ))
