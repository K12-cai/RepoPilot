import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import bindparam, inspect, select, text

from app.db.models import ChatToolResult


def _json_value(value):
    if isinstance(value, (UUID, datetime, Path)):
        return str(value)
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def snapshot_context(context):
    values = {key: value for key, value in context.items() if not key.startswith("_") and key != "tools"}
    snapshot = context.get("_snapshot_tool_runtime")
    if snapshot:
        values["repository_runtime"] = snapshot()
    return json.loads(json.dumps(values, default=_json_value))


@asynccontextmanager
async def open_checkpointer(engine):
    if engine.dialect.name != "mysql":
        raise RuntimeError("Persistent chat recovery requires MySQL")
    from langgraph.checkpoint.mysql.aio import AIOMySQLSaver

    url = engine.url
    # Use the URL object directly so special characters in credentials stay intact.
    import aiomysql
    async with aiomysql.connect(
        host=url.host, port=url.port or 3306, user=url.username,
        password=engine.url.password, db=url.database, autocommit=True, charset="utf8mb4",
    ) as connection:
        saver = AIOMySQLSaver(connection)
        async with connection.cursor() as cursor:
            await cursor.execute("SELECT GET_LOCK('repopilot-checkpointer-setup', 30)")
            acquired = await cursor.fetchone()
            if acquired[0] != 1:
                raise TimeoutError("检查点数据库初始化正在执行")
            try:
                await saver.setup()
            finally:
                await cursor.execute("SELECT RELEASE_LOCK('repopilot-checkpointer-setup')")
        yield saver


_local_locks = {}


@asynccontextmanager
async def chat_execution_lock(engine, conversation_id):
    if engine.dialect.name != "mysql":
        key = (engine, str(conversation_id))
        lock = _local_locks.setdefault(key, asyncio.Lock())
        if lock.locked():
            raise HTTPException(409, "该会话正在执行，请稍后恢复或发送消息")
        async with lock:
            yield
        return
    resource = f"repopilot-chat-{conversation_id}"
    with engine.connect() as connection:
        if connection.scalar(text("SELECT GET_LOCK(:key, 0)"), {"key": resource}) != 1:
            raise HTTPException(409, "该会话正在执行，请稍后恢复或发送消息")
        try:
            yield
        finally:
            try:
                connection.execute(text("SELECT RELEASE_LOCK(:key)"), {"key": resource})
            except Exception:
                connection.invalidate()


class ChatToolResultStore:
    def __init__(self, db, run_id):
        self.db = db
        self.run_id = run_id

    def load(self, tool_use_id, tool_name, arguments, context):
        row = self.db.get(ChatToolResult, (self.run_id, tool_use_id))
        if row is None:
            return None
        if row.tool_name != tool_name or row.arguments_hash != self._arguments_hash(arguments):
            raise RuntimeError("恢复的工具调用与已保存的幂等记录不一致")
        context.update(row.context_json)
        restore = context.get("_restore_tool_runtime")
        if restore:
            restore(context.get("repository_runtime") or {})
        return row.result_json

    def save(self, tool_use_id, tool_name, arguments, result, context):
        self.db.add(ChatToolResult(
            run_id=self.run_id, tool_use_id=tool_use_id, tool_name=tool_name,
            arguments_hash=self._arguments_hash(arguments), result_json=result,
            context_json=snapshot_context(context),
        ))
        # Drafts and their saved result are committed together.
        self.db.commit()

    @staticmethod
    def _arguments_hash(arguments):
        return hashlib.sha256(json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=_json_value).encode()).hexdigest()


def delete_chat_checkpoints(db, *, repo_id=None, conversation_id=None):
    from app.db.models import ChatExecution

    query = select(ChatExecution.id)
    query = query.where(ChatExecution.conversation_id == conversation_id) if conversation_id else query.where(ChatExecution.repo_id == repo_id)
    run_ids = [str(value) for value in db.scalars(query)]
    if run_ids and db.get_bind().dialect.name == "mysql":
        inspector = inspect(db.get_bind())
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            if inspector.has_table(table):
                statement = text(f"DELETE FROM {table} WHERE thread_id IN :ids").bindparams(bindparam("ids", expanding=True))
                db.execute(statement, {"ids": run_ids})
    db.query(ChatExecution).filter(ChatExecution.id.in_([UUID(value) for value in run_ids])).delete(synchronize_session=False)
