"""Apply memory schema upgrades during startup."""
from sqlalchemy import Uuid, inspect, text
from sqlalchemy.engine import Engine

from app.db.types import UTCDateTime


def upgrade_memory_documents(engine: Engine) -> None:
    inspector = inspect(engine)
    if "documents" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("documents")}
    timestamp_type = UTCDateTime().compile(dialect=engine.dialect)
    uuid_type = Uuid().compile(dialect=engine.dialect)
    superseded_by_type = uuid_type if engine.dialect.name == "mysql" else (
        f"{uuid_type} REFERENCES documents(id) ON DELETE SET NULL"
    )
    additions = {
        "valid_from": timestamp_type,
        "valid_to": timestamp_type,
        "superseded": "BOOLEAN NOT NULL DEFAULT FALSE",
        "superseded_by": superseded_by_type,
    }
    with engine.begin() as connection:
        for name, definition in additions.items():
            if name not in columns:
                connection.execute(text(f"ALTER TABLE documents ADD COLUMN {name} {definition}"))
        if engine.dialect.name == "mysql" and not any(
            key["constrained_columns"] == ["superseded_by"] for key in inspector.get_foreign_keys("documents")
        ):
            connection.execute(text(
                "ALTER TABLE documents ADD CONSTRAINT fk_documents_superseded_by "
                "FOREIGN KEY (superseded_by) REFERENCES documents(id) ON DELETE SET NULL"
            ))
        connection.execute(text(
            "UPDATE documents SET valid_from = created_at "
            "WHERE source_type = 'memory_note' AND valid_from IS NULL"
        ))
