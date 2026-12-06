import asyncio
import re

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import Uuid, inspect, text

from app.api.routes import (
    action_drafts,
    chat,
    ci,
    code_graph,
    conversations,
    evaluations,
    feedback,
    identity,
    issues,
    knowledge,
    project_index,
    pull_requests,
    rag,
    repos,
    reports,
    search,
    skills,
    webhooks,
    workspaces,
)
from app.core.config import settings
from app.services.permissions import require_identity
from app.db.models import Base
from app.db.session import engine
from app.services.scheduler import periodic_repo_sync_loop
from app.rag.vector_store import MilvusUnavailableError


def _cors_origins() -> list[str]:
    return [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]


def _cors_origin_regex() -> str | None:
    if settings.app_env.lower() == "production":
        return None
    return r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, version="0.1.0")

    @app.exception_handler(MilvusUnavailableError)
    async def milvus_unavailable_handler(_request, exc: MilvusUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "service": "milvus", "status": "degraded"},
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_origin_regex=_cors_origin_regex(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def check_browser_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
            same_origin = origin == str(request.base_url).rstrip("/")
            allowed = origin in _cors_origins() or bool(re.fullmatch(_cors_origin_regex() or r"(?!)", origin))
            if not same_origin and not allowed:
                return JSONResponse(status_code=403, content={"detail": "不允许此页面发起请求"})
        return await call_next(request)

    app.include_router(identity.router, prefix="/api", tags=["identity"])
    browser_identity = [Depends(require_identity)]
    app.include_router(repos.router, prefix="/api/repos", tags=["repos"], dependencies=browser_identity)
    app.include_router(conversations.router, prefix="/api/repos", tags=["conversations"], dependencies=browser_identity)
    app.include_router(workspaces.router, prefix="/api/workspaces", tags=["workspaces"], dependencies=browser_identity)
    app.include_router(issues.router, prefix="/api", tags=["issues"], dependencies=browser_identity)
    app.include_router(pull_requests.router, prefix="/api", tags=["pull_requests"], dependencies=browser_identity)
    app.include_router(ci.router, prefix="/api", tags=["ci"], dependencies=browser_identity)
    app.include_router(chat.router, prefix="/api/chat", tags=["chat"], dependencies=browser_identity)
    app.include_router(feedback.router, prefix="/api/chat/feedback", tags=["chat_feedback"], dependencies=browser_identity)
    app.include_router(action_drafts.router, prefix="/api/action-drafts", tags=["action_drafts"], dependencies=browser_identity)
    app.include_router(reports.router, prefix="/api/reports", tags=["reports"], dependencies=browser_identity)
    app.include_router(search.router, prefix="/api/search", tags=["search"], dependencies=browser_identity)
    app.include_router(skills.router, prefix="/api/skills", tags=["skills"], dependencies=browser_identity)
    app.include_router(knowledge.router, prefix="/api/repos", tags=["knowledge"], dependencies=browser_identity)
    app.include_router(project_index.router, prefix="/api/repos", tags=["project_index"], dependencies=browser_identity)
    app.include_router(rag.router, prefix="/api/rag", tags=["rag"], dependencies=browser_identity)
    app.include_router(code_graph.router, prefix="/api", tags=["code_graph"], dependencies=browser_identity)
    app.include_router(evaluations.router, prefix="/api/evals", tags=["evaluations"], dependencies=browser_identity)
    app.include_router(webhooks.router, prefix="/api/webhooks", tags=["webhooks"])
    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "app": settings.app_name}

    @app.on_event("startup")
    async def create_demo_tables() -> None:
        # Initialize the database on the first run.
        Base.metadata.create_all(bind=engine)
        from app.db.memory_migration import upgrade_memory_documents
        upgrade_memory_documents(engine)
        from app.db.repo_target_migration import upgrade_repository_targets
        upgrade_repository_targets(engine)
        from app.db.index_migration import upgrade_query_indexes
        upgrade_query_indexes(engine)
        inspector = inspect(engine)
        if "users" in inspector.get_table_names():
            columns = {column["name"] for column in inspector.get_columns("users")}
            if "role" not in columns:
                with engine.begin() as connection:
                    connection.execute(text("ALTER TABLE users ADD COLUMN role VARCHAR(80) DEFAULT 'owner'"))
        if "repositories" in inspector.get_table_names():
            columns = {column["name"] for column in inspector.get_columns("repositories")}
            with engine.begin() as connection:
                if "provider" not in columns:
                    connection.execute(text("ALTER TABLE repositories ADD COLUMN provider VARCHAR(80) DEFAULT 'github'"))
                if "api_base_url" not in columns:
                    connection.execute(text("ALTER TABLE repositories ADD COLUMN api_base_url TEXT"))
                if "clone_url" not in columns:
                    connection.execute(text("ALTER TABLE repositories ADD COLUMN clone_url TEXT"))
                if "local_path" not in columns:
                    connection.execute(text("ALTER TABLE repositories ADD COLUMN local_path TEXT"))
                if "checkout_mode" not in columns:
                    connection.execute(text("ALTER TABLE repositories ADD COLUMN checkout_mode VARCHAR(80) DEFAULT 'managed'"))
                if "github_token_encrypted" not in columns:
                    connection.execute(text("ALTER TABLE repositories ADD COLUMN github_token_encrypted TEXT"))
        if "workflow_runs" in inspector.get_table_names():
            columns = {column["name"] for column in inspector.get_columns("workflow_runs")}
            if "jobs" not in columns:
                with engine.begin() as connection:
                    connection.execute(text("ALTER TABLE workflow_runs ADD COLUMN jobs JSON"))
        uuid_type = Uuid().compile(dialect=engine.dialect)
        for table_name in ["code_symbols", "code_relations"]:
            if table_name in inspector.get_table_names():
                columns = {column["name"] for column in inspector.get_columns(table_name)}
                with engine.begin() as connection:
                    if "pr_id" not in columns:
                        connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN pr_id {uuid_type}"))
                    if "pr_number" not in columns:
                        connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN pr_number INTEGER"))
        for table_name in ["chat_messages", "chat_sessions", "agent_runs", "evidence_items"]:
            if table_name in inspector.get_table_names():
                columns = {column["name"] for column in inspector.get_columns(table_name)}
                if "conversation_id" not in columns:
                    with engine.begin() as connection:
                        connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN conversation_id {uuid_type}"))
        for table_name in ["thread_memories", "conversation_memories"]:
            if table_name in inspector.get_table_names():
                columns = {column["name"] for column in inspector.get_columns(table_name)}
                for column_name in ["facts", "tasks", "user_preferences", "repo_context", "citations"]:
                    if column_name not in columns:
                        with engine.begin() as connection:
                            connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} JSON"))
        if "documents" in inspector.get_table_names():
            document_columns = {column["name"] for column in inspector.get_columns("documents")}
            if "embedding" in document_columns:
                with engine.begin() as connection:
                    connection.execute(text("ALTER TABLE documents DROP COLUMN embedding"))
        from app.db.session import SessionLocal
        from app.services.code_analysis import purge_legacy_code_documents
        from app.rag.vector_store import delete_milvus_documents, milvus_runtime_status

        db = SessionLocal()
        try:
            if purge_legacy_code_documents(db):
                db.commit()
        finally:
            db.close()
        app.state.rag_vector_status = milvus_runtime_status()
        delete_milvus_documents(source_types=["code_file"], strict=False)
        if settings.auto_sync_enabled:
            app.state.repo_sync_task = asyncio.create_task(periodic_repo_sync_loop())
        if settings.milvus_enabled and settings.rag_incremental_index_enabled:
            from app.rag.incremental import repository_rag_index_loop

            app.state.rag_index_task = asyncio.create_task(repository_rag_index_loop())

    @app.on_event("shutdown")
    async def stop_background_tasks() -> None:
        tasks = [getattr(app.state, name, None) for name in ("repo_sync_task", "rag_index_task")]
        for task in tasks:
            if task:
                task.cancel()
        await asyncio.gather(*(task for task in tasks if task), return_exceptions=True)

    return app


app = create_app()
