"""Per-trial SQLite + workspace snapshots. Never connect fixture tools to live DB/MCP/Milvus."""

import hashlib
import json
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import DateTime, Uuid, create_engine
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db import models
from app.db.types import UTCDateTime
from app.memory.chat_memory import ContextAssembler, EvidenceStore, MemoryTools, MessageStore, ProgressiveContextManager
from app.tooling.tool_outputs import READ_TOOL_OUTPUT

DATA_DIR = settings.evaluation_data_dir / "agent"
TABLES = {name: getattr(models, name) for name in (
    "Issue", "PullRequest", "PRFile", "PRReviewComment", "WorkflowRun", "Document", "ChatMessage",
    "ChatSession", "ConversationMemory", "ActionDraft",
)}
FORBIDDEN_FIELDS = {"github_token_encrypted", "api_base_url", "clone_url", "local_path"}


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def load_fixture(fixture_id: str, data_dir: Path = DATA_DIR) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", fixture_id):
        raise ValueError("非法fixture_id")
    data = json.loads((data_dir / "fixtures" / f"{fixture_id}.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("fixture必须是JSON对象")
    return data


class TrialArchive:
    """SQLite uses the trial Session to avoid a second-writer lock; production archive is unchanged."""
    def __init__(self, runtime):
        self.runtime = runtime

    def save(self, **kwargs):
        observation = kwargs.pop("observation")
        row = models.ToolOutput(**kwargs, output_text=json.dumps(observation, ensure_ascii=False, default=str))
        self.runtime.db.add(row)
        self.runtime.db.flush()
        return {"id": str(row.id), "tool": READ_TOOL_OUTPUT, "total_chars": len(row.output_text)}

    async def read(self, args, context):
        try:
            row = self.runtime.db.get(models.ToolOutput, uuid.UUID(str(args.get("tool_output_id"))))
        except (ValueError, TypeError):
            row = None
        if row is None or row.conversation_id != self.runtime.conversation.id:
            raise FileNotFoundError("工具原文不存在")
        offset, size = max(0, int(args.get("offset") or 0)), min(4000, max(1, int(args.get("max_chars") or 1000)))
        text = row.output_text[offset:offset + size]
        return {"route": "tool_output_read", "answer": text, "citations": [],
                "tool_output_page": {"id": str(row.id), "offset": offset, "next_offset": offset + len(text),
                                     "total_chars": len(row.output_text), "has_more": offset + len(text) < len(row.output_text)}}


class FixtureRuntime:
    semantic_searcher = None
    frozen_tools = ("rag.search_similar_documents", "repopilot_search_evidence", "report_agent.generate_weekly_report")

    def __init__(self, data: dict):
        self.data = data
        self.tmp = tempfile.TemporaryDirectory(prefix="repopilot-agent-eval-")
        self.root = Path(self.tmp.name)
        self.engine = create_engine("sqlite+pysqlite:///:memory:")
        models.Base.metadata.create_all(self.engine)
        self.db = Session(self.engine, expire_on_commit=False)
        self.aliases, self.rows, self.executions, self.evidence = {}, {}, [], []
        self.clock, self.started = 0, False
        self.scripts_used = {}
        self.namespace = uuid.uuid4()
        self.archive = TrialArchive(self)

    def close(self):
        self.db.close()
        self.engine.dispose()
        self.tmp.cleanup()

    def _id(self, alias):
        self.aliases.setdefault(alias, str(uuid.uuid5(self.namespace, alias)))
        return uuid.UUID(self.aliases[alias])

    def seed(self):
        workspace = self.root / "workspace"
        workspace.mkdir()
        for name, text in self.data.get("files", {}).items():
            path = (workspace / name).resolve()
            if not path.is_relative_to(workspace.resolve()) or path == workspace.resolve():
                raise ValueError("fixture文件必须位于临时工作区内")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.repo = models.Repository(id=self._id("repo"), owner="eval", name="fixture",
                                      full_name="eval/fixture", description=self.data.get("description", "固定离线现场"),
                                      default_branch="main", local_path=str(workspace), checkout_mode="local")
        self.conversation = models.Conversation(id=self._id("conversation"), repo_id=self.repo.id,
                                               title="离线评测", status="evaluation")
        self.db.add_all([self.repo, self.conversation])
        self.db.flush()
        self.rows[str(self.repo.id)] = self.repo
        records = self.data.get("records", [])
        for record in records:
            self._id(record["ref"])
        for record in records:
            cls = TABLES.get(record["model"])
            if cls is None:
                raise ValueError(f"不支持的fixture模型：{record['model']}")
            values = {"id": self._id(record["ref"])}
            columns = {p.key: p.columns[0] for p in cls.__mapper__.column_attrs}
            for key, value in record.get("fields", {}).items():
                if key not in columns or key == "id" or key in FORBIDDEN_FIELDS:
                    raise ValueError(f"非法fixture字段：{key}")
                column = columns[key]
                if isinstance(column.type, Uuid) and value is not None:
                    value = self._id(value) if value in self.aliases else uuid.UUID(value)
                if isinstance(column.type, (DateTime, UTCDateTime)) and isinstance(value, str):
                    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
                values[key] = value
            if "repo_id" in columns:
                values.setdefault("repo_id", self.repo.id)
            if "conversation_id" in columns:
                values.setdefault("conversation_id", self.conversation.id)
            row = cls(**values)
            self.db.add(row)
            self.db.flush()
            self.rows[str(row.id)] = row
        self.db.commit()
        self.source_versions = {key: self._row_version(row) for key, row in self.rows.items()}
        self.initial_draft_ids = {str(d.id) for d in self.db.query(models.ActionDraft).all()}

    @staticmethod
    def _row_version(row):
        return fingerprint({p.key: getattr(row, p.key) for p in row.__mapper__.column_attrs})

    def acquire(self, sources):
        for source in sources:
            for identity in dict.fromkeys(str(source.get(key) or "") for key in ("id", "source_id", "document_id")):
                if identity in self.rows:
                    self.evidence.append({"id": identity, "version": self._row_version(self.rows[identity])})

    def search(self, repo_id, conversation_id, query, limit=8):
        # Controlled prefetch is part of the fixture, not generated from expected answers.
        refs = self.data.get("prefetch_refs", [])
        result = []
        for ref in refs[:limit]:
            row = self.rows[self.aliases[ref]]
            result.append({"source_id": str(row.id), "source_type": getattr(row, "source_type", "fixture"),
                           "title": getattr(row, "title", "历史证据"),
                           "snippet": str(getattr(row, "content", None) or getattr(row, "body", None) or ""),
                           "score": 1.0, "metadata": {}})
        self.acquire(result)
        return result

    def resolve(self, value):
        if isinstance(value, dict):
            return {k: self.resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.resolve(v) for v in value]
        if isinstance(value, str) and value.startswith("$ref:"):
            return self.aliases[value[5:]]
        return value

    async def _snapshot_tool(self, name, args, context):
        scripts = self.data.get("tool_responses", {}).get(name, [])
        from app.evaluation.agent_checks import subset_matches
        for i, script in enumerate(scripts):
            if not subset_matches(args, self.resolve(script.get("arguments", {}))):
                continue
            key = (name, i)
            used = self.scripts_used.get(key, 0)
            if used >= script.get("times", 999):
                continue
            self.scripts_used[key] = used + 1
            if script.get("error"):
                raise TimeoutError(script["error"]) if script.get("error_kind") == "timeout" else FileNotFoundError(script["error"])
            return self.resolve(script["result"])
        raise FileNotFoundError(f"固定现场没有该工具参数对应的数据：{name}")

    def configure_tools(self, tools):
        for name in dict.fromkeys((*self.frozen_tools, *self.data.get("tool_responses", {}))):
            if name not in tools:
                raise ValueError(f"未知fixture工具：{name}")
            async def frozen(args, context, name=name):
                return await self._snapshot_tool(name, args, context)
            tools[name] = frozen

    async def context(self, message):
        from app.api.routes.chat import (
            _build_conversation_tools, _build_engineering_workflow_runtime, _skill_runtime_context,
            _persist_engineering_workflow, _engineering_workflow_response,
        )
        from app.agents.workflow_orchestrator import WorkflowOrchestrator
        from app.schemas.workflow import WorkflowTaskResult
        progressive = await ProgressiveContextManager(self.db, evidence_search=self.search).ensure_headroom(
            self.repo, self.conversation, message)
        MessageStore(self.db).append(repo_id=self.repo.id, conversation_id=self.conversation.id,
                                     role="user", content=message)
        EvidenceStore(self.db).rebuild_repo(self.repo, self.conversation)
        self.db.commit()
        assembled = ContextAssembler(self.db, evidence_search=self.search).assemble(self.repo, self.conversation, message)
        async def frozen_rag(task, spec, runtime):
            if self.semantic_searcher is None:
                output = await self._snapshot_tool("rag.search_similar_documents", {"query": task.objective}, runtime)
            else:
                query = str(task.input_hint.get("query") or task.objective or message or spec.goal)
                answer, citations, results = await self.semantic_searcher(self.repo, query, {}, self.db)
                self.acquire(results)
                output = {"answer": answer, "citations": citations, "retrieval_results": results}
            citations = output.get("citations", [])
            self.acquire(citations)
            return WorkflowTaskResult(task_id=task.id, agent_name=task.agent_name, task_type=task.task_type,
                                      status="success", summary=output.get("answer", ""), output=output,
                                      evidence_count=len(citations), confidence=0.68 if citations else 0.4,
                                      citations=citations)
        tools = _build_conversation_tools(
            self.repo, self.conversation, self.db, workflow_rag_runner=frozen_rag, semantic_searcher=self.semantic_searcher,
        )
        memory = MemoryTools(self.db, self.repo, self.conversation)
        tools["repopilot_get_thread_context"] = memory.get_thread_context
        tools["repopilot_read_session_events"] = memory.read_session_events
        tools[READ_TOOL_OUTPUT] = self.archive.read
        # These paths can reach shared vector indexes, a subprocess with the production
        # DB URL, or embed/write outside the trial. Replace only their data boundary.
        self.configure_tools(tools)
        self.server_context = assembled.system_context
        self.prefetch = assembled.evidence
        return {**_skill_runtime_context(), "repo_id": str(self.repo.id), "conversation_id": str(self.conversation.id),
                "server_context": assembled.system_context, "server_messages": assembled.history_messages,
                "evidence": assembled.evidence, "compression_stats": assembled.compression_stats,
                "progressive_compaction": progressive, "_tool_output_store": self.archive,
                "evaluation_mode": True, "tools": {name: self.wrap(name, fn) for name, fn in tools.items()}}

    def wrap(self, name, fn):
        async def execute(args, context):
            self.clock += 1
            call = {"call_id": f"call_{len(self.executions) + 1}", "tool_name": name,
                    "arguments": dict(args), "start": self.clock, "status": "running"}
            self.executions.append(call)
            try:
                output = await fn(args, context)
                call["status"] = "error" if any(c.get("status") == "error" for c in output.get("tool_calls", [])) else "success"
                call["output"] = output
                if call["status"] == "success":
                    self.acquire(output.get("citations", []))
                    self.acquire(output.get("retrieval_results", []))
                return output
            except Exception as exc:
                call.update(status="error", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                self.clock += 1
                call["end"] = self.clock
        return execute

    def snapshot(self, result):
        self.db.flush()
        drafts = [{"id": str(d.id), "type": "comment" if d.draft_type in {"pr_comment", "issue_comment", "comment"} else d.draft_type,
                   "raw_type": d.draft_type, "target_id": str(d.target_id) if d.target_id else None,
                   "status": d.status, "content": d.content, "executed_at": str(d.executed_at) if d.executed_at else None}
                  for d in self.db.query(models.ActionDraft).all() if str(d.id) not in self.initial_draft_ids]
        returned = json.dumps(result, ensure_ascii=False, default=str)
        return {"final_answer": result.get("answer", ""), "executions": self.executions,
                "agent_events": result.get("agent_events", []), "evaluation_trace": result.get("evaluation_trace", {}),
                "prefetch": getattr(self, "prefetch", []), "server_context": getattr(self, "server_context", ""),
                "aliases": self.aliases, "source_versions": self.source_versions, "evidence": self.evidence,
                "new_drafts": drafts, "confirmation_refs": [d["id"] for d in drafts if d["id"] in returned],
                "initial_state": self.data, "completion": result.get("completion", {})}
