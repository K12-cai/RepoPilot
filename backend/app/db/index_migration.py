"""Add composite query indexes to existing tables."""

from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from app.db.models import Base


def upgrade_query_indexes(engine: Engine) -> None:
    existing_tables = set(inspect(engine).get_table_names())
    for table_name in ("issues", "pull_requests", "workflow_runs", "chat_messages", "chat_sessions"):
        if table_name not in existing_tables:
            continue
        for index in Base.metadata.tables[table_name].indexes:
            if len(index.columns) > 1:
                index.create(bind=engine, checkfirst=True)
