"""Add nullable association facts without inventing links for historical records."""
from sqlalchemy import inspect, text


def upgrade_repository_targets(engine):
    inspector = inspect(engine)
    additions = {
        "pull_requests": {"head_sha": "VARCHAR(120)", "merge_commit_sha": "VARCHAR(120)"},
        "workflow_runs": {"github_workflow_id": "BIGINT", "head_sha": "VARCHAR(120)",
                          "pr_numbers": "JSON", "pr_head_shas": "JSON", "run_attempt": "INTEGER DEFAULT 1"},
    }
    with engine.begin() as connection:
        for table, fields in additions.items():
            if table not in inspector.get_table_names():
                continue
            columns = {c["name"] for c in inspector.get_columns(table)}
            for name, definition in fields.items():
                if name not in columns:
                    connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {definition}"))
