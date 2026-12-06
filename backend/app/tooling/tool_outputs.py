"""Durable tool outputs, separate from the bounded model-facing previews."""

import json
import hashlib
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.db.models import ToolOutput


READ_TOOL_OUTPUT = "repopilot_read_tool_output"


class ToolOutputStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def save(
        self,
        *,
        repo_id: uuid.UUID,
        conversation_id: uuid.UUID,
        tool_use_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        observation: dict[str, Any],
        run_id: str | None = None,
    ) -> dict[str, Any]:
        # Commit only the archive, never the caller's pending business writes.
        output = json.dumps(observation, ensure_ascii=False, default=str)
        content_hash = hashlib.sha256(json.dumps(observation, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
        row = ToolOutput(
            id=uuid.uuid5(uuid.NAMESPACE_URL, f"repopilot:{run_id}:{tool_use_id}:{content_hash}") if run_id else uuid.uuid4(),
            repo_id=repo_id,
            conversation_id=conversation_id,
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            arguments=json.loads(json.dumps(arguments, ensure_ascii=False, default=str)),
            output_text=output,
        )
        with Session(self.engine, expire_on_commit=False) as archive_db:
            existing = archive_db.get(ToolOutput, row.id)
            if existing is not None:
                if existing.repo_id != repo_id or existing.conversation_id != conversation_id or existing.tool_name != tool_name:
                    raise ValueError("工具原文的恢复标识不一致")
                return {"id": str(existing.id), "tool": READ_TOOL_OUTPUT, "total_chars": len(existing.output_text)}
            archive_db.add(row)
            archive_db.commit()
        return {"id": str(row.id), "tool": READ_TOOL_OUTPUT, "total_chars": len(output)}

    def read(
        self,
        output_id: str,
        *,
        repo_id: uuid.UUID,
        conversation_id: uuid.UUID,
        offset: int = 0,
        max_chars: int = 1000,
    ) -> dict[str, Any]:
        try:
            parsed_id = uuid.UUID(str(output_id))
        except (ValueError, TypeError, AttributeError):
            return self._not_found()
        offset = max(0, int(offset))
        max_chars = min(4000, max(1, int(max_chars)))
        # Slice in SQL so reading one page does not load the whole large result.
        statement = select(
            func.substr(ToolOutput.output_text, offset + 1, max_chars),
            func.length(ToolOutput.output_text),
        ).where(
            ToolOutput.id == parsed_id,
            ToolOutput.repo_id == repo_id,
            ToolOutput.conversation_id == conversation_id,
        )
        with Session(self.engine) as archive_db:
            row = archive_db.execute(statement).one_or_none()
        if row is None:
            return self._not_found()
        content, total = row
        offset = min(offset, total)
        return {
            "route": "tool_output_read",
            "answer": content,
            "tool_output_page": {
                "id": str(parsed_id),
                "offset": offset,
                "next_offset": offset + len(content),
                "total_chars": total,
                "has_more": offset + len(content) < total,
            },
            "citations": [],
        }

    @staticmethod
    def _not_found() -> dict[str, Any]:
        return {"route": "tool_output_read", "answer": "当前仓库会话中未找到该工具原文。", "citations": []}
