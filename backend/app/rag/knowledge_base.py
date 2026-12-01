import asyncio
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import KnowledgeBaseConfig, RetrievalTestRun
from app.rag.embeddings import (
    embed_knowledge_query,
    embedding_api_options,
    embedding_contract,
    validate_embedding_contract,
)
from app.rag.rerank import rerank_documents
from app.rag.retrieval import expand_parent_context, search_similar_documents
from app.rag.source_policy import normalize_source_types, should_vectorize


def as_uuid(value: str | uuid.UUID) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def _default_config(repo_id: uuid.UUID) -> KnowledgeBaseConfig:
    contract = embedding_contract()
    fields = ("retrieval_method", "rerank_enabled", "rerank_provider", "top_k",
              "score_threshold_enabled", "score_threshold", "chunk_size", "chunk_overlap")
    defaults = {name: KnowledgeBaseConfig.__table__.c[name].default.arg for name in fields}
    return KnowledgeBaseConfig(
        repo_id=repo_id, **{f"embedding_{key}": value for key, value in contract.items()},
        rerank_model=settings.qwen_rerank_model, **defaults,
    )


def _validate_config(config: KnowledgeBaseConfig) -> KnowledgeBaseConfig:
    validate_embedding_contract(config.embedding_provider, config.embedding_model, config.embedding_dimensions)
    return config


def get_or_create_config(db: Session, repo_id: str | uuid.UUID, *, commit: bool = True) -> KnowledgeBaseConfig:
    repo_uuid = as_uuid(repo_id)
    config = db.query(KnowledgeBaseConfig).filter(KnowledgeBaseConfig.repo_id == repo_uuid).one_or_none()
    if config is None:
        config = _default_config(repo_uuid)
        db.add(config)
        db.flush()
        if commit:
            db.commit()
            db.refresh(config)
    return _validate_config(config)


def config_dict(config: KnowledgeBaseConfig) -> dict[str, Any]:
    return {
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.embedding_model,
        "embedding_dimensions": config.embedding_dimensions,
        "retrieval_method": config.retrieval_method,
        "rerank_enabled": config.rerank_enabled,
        "rerank_provider": config.rerank_provider,
        "rerank_model": config.rerank_model,
        "top_k": config.top_k,
        "score_threshold_enabled": config.score_threshold_enabled,
        "score_threshold": config.score_threshold,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
    }


def model_catalog() -> dict[str, Any]:
    qwen_api_ready = bool((settings.rerank_api_key or settings.dashscope_api_key) and settings.rerank_base_url)
    contract = embedding_contract()
    provider = contract["provider"]
    _, embedding_key = embedding_api_options(provider)
    return {
        "embedding_models": [
            {
                "provider": provider,
                "model": contract["model"],
                "label": f"{contract['model']}（固定向量空间）",
                "dimensions": contract["dimensions"],
                "available": bool(embedding_key),
                "recommended": True,
                "fallback": None,
            },
        ],
        "rerank_models": [
            {
                "provider": "qwen_api",
                "model": settings.qwen_rerank_model,
                "label": f"{settings.qwen_rerank_model}（千问 API）",
                "available": qwen_api_ready,
                "recommended": True,
                "fallback": "heuristic",
            },
            {
                "provider": "heuristic",
                "model": "heuristic-reranker",
                "label": "本地启发式重排",
                "available": True,
                "recommended": False,
                "fallback": None,
            },
        ],
        "deepseek": {
            "embedding_available": False,
            "rerank_available": False,
            "note": "DeepSeek 官方 API 当前未提供 Embedding 或 Rerank 接口。",
        },
    }


def runtime_status(config: KnowledgeBaseConfig) -> dict[str, Any]:
    catalog = model_catalog()
    embedding = next(
        (
            item
            for item in catalog["embedding_models"]
            if item["provider"] == config.embedding_provider and item["model"] == config.embedding_model
        ),
        None,
    )
    rerank = next(
        (
            item
            for item in catalog["rerank_models"]
            if item["provider"] == config.rerank_provider and item["model"] == config.rerank_model
        ),
        None,
    )
    return {
        "embedding": {
            "provider": config.embedding_provider,
            "model": config.embedding_model,
            "dimensions": config.embedding_dimensions,
            "available": bool(embedding and embedding["available"]),
            "fallback": (embedding or {}).get("fallback"),
        },
        "rerank": {
            "enabled": config.rerank_enabled,
            "provider": config.rerank_provider,
            "model": config.rerank_model,
            "available": bool(rerank and rerank["available"]),
            "fallback": (rerank or {}).get("fallback"),
        },
    }


async def _qwen_rerank(
    query: str,
    items: list[dict[str, Any]],
    config: KnowledgeBaseConfig,
    limit: int,
) -> list[dict[str, Any]]:
    api_key = settings.rerank_api_key or settings.dashscope_api_key
    base_url = (settings.rerank_base_url or "").rstrip("/")
    if not api_key or not base_url:
        raise RuntimeError("Qwen rerank API is not configured")
    documents = [
        "\n".join(
            part
            for part in (
                str(item.get("title") or ""),
                str((item.get("metadata") or {}).get("path") or ""),
                str(item.get("_raw_content") or item.get("snippet") or ""),
            )
            if part
        )[:4000]
        for item in items
    ]
    model_input = {"query": query, "documents": documents}
    parameters = {
        "top_n": min(max(1, limit), len(documents)),
        "instruct": settings.qwen_retrieval_instruction,
    }
    if base_url.endswith("/api/v1/services/rerank/text-rerank/text-rerank"):
        endpoint = base_url
        request_body = {"model": config.rerank_model, "input": model_input, "parameters": parameters}
    else:
        endpoint = base_url if base_url.endswith("/reranks") else f"{base_url}/reranks"
        request_body = {"model": config.rerank_model, **model_input, **parameters}
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            json=request_body,
        )
        response.raise_for_status()
        payload = response.json()
    rows = payload.get("results") or payload.get("output", {}).get("results") or []
    ranked: list[dict[str, Any]] = []
    for row in rows:
        index = int(row.get("index", -1))
        if index < 0 or index >= len(items):
            continue
        score = float(row.get("relevance_score", row.get("score", 0.0)))
        if not math.isfinite(score):
            raise ValueError("Qwen rerank returned a non-finite score")
        item = items[index]
        ranked.append(
            {
                **item,
                "score": score,
                "rerank_score": round(score, 4),
                "rank_reason": config.rerank_model,
                "retrieval": {
                    **(item.get("retrieval") or {}),
                    "rerank_mode": "qwen_api",
                    "rerank_model": config.rerank_model,
                    "rerank_score": round(score, 4),
                },
            }
        )
    if len(ranked) != len(items) or len({row.get("index") for row in rows}) != len(items):
        raise ValueError("Qwen rerank must score every candidate exactly once")
    return sorted(ranked, key=lambda item: item["score"], reverse=True)


async def retrieve_knowledge(
    db: Session,
    repo_id: str | uuid.UUID,
    query: str,
    *,
    top_k: int | None = None,
    retrieval_method: str | None = None,
    rerank_enabled: bool | None = None,
    score_threshold_enabled: bool | None = None,
    score_threshold: float | None = None,
    source_types: list[str] | None = None,
    metadata_filters: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    started = time.perf_counter()
    repo_uuid = as_uuid(repo_id)
    stored_config = db.query(KnowledgeBaseConfig).filter_by(repo_id=repo_uuid).one_or_none()
    config = _validate_config(stored_config or _default_config(repo_uuid))
    resolved_top_k = min(max(top_k or config.top_k, 1), 20)
    method = retrieval_method or config.retrieval_method
    use_rerank = config.rerank_enabled if rerank_enabled is None else rerank_enabled
    threshold_on = config.score_threshold_enabled if score_threshold_enabled is None else score_threshold_enabled
    threshold = config.score_threshold if score_threshold is None else score_threshold

    requested_source_types = normalize_source_types(source_types)
    if source_types and not requested_source_types:
        raise ValueError("Unsupported RAG source type")
    effective_source_types = requested_source_types or None
    has_vector_sources = not effective_source_types or any(
        should_vectorize(source_type) for source_type in effective_source_types
    )
    query_embedding = None
    skip_vector_reason = None
    if method in {"vector", "hybrid"} and has_vector_sources:
        if not settings.milvus_enabled and method == "hybrid":
            skip_vector_reason = "unavailable"
        else:
            try:
                query_embedding = await asyncio.to_thread(
                    embed_knowledge_query,
                    query,
                    provider=config.embedding_provider,
                    model=config.embedding_model,
                    dimensions=config.embedding_dimensions,
                )
            except (httpx.HTTPError, RuntimeError, ValueError):
                if method == "vector":
                    raise
                skip_vector_reason = "embedding_unavailable"
    candidate_limit = min(max(resolved_top_k * (8 if use_rerank else 2), 20), 100)
    pipeline_trace: dict[str, Any] = {}
    items = search_similar_documents(
        db,
        repo_id,
        query,
        limit=candidate_limit,
        query_embedding=query_embedding,
        retrieval_method=method,
        apply_rerank=False,
        apply_compression=False,
        source_types=effective_source_types,
        metadata_filters=metadata_filters,
        pipeline_trace=pipeline_trace,
        verify_vector_rows=True,
        skip_vector_reason=skip_vector_reason,
    )
    rerank_stage: dict[str, Any] = {
        "name": "rerank",
        "input_count": len(items),
        "requested": "qwen_api" if use_rerank and config.rerank_provider == "qwen_api" else "heuristic",
    }
    if use_rerank and items:
        if config.rerank_provider == "qwen_api":
            try:
                items = await _qwen_rerank(query, items, config, len(items))
                if not items:
                    raise RuntimeError("Qwen rerank returned no valid results")
                rerank_stage.update({"mode": "qwen_api", "fallback": False})
            except Exception as exc:
                items = rerank_documents(query, items, len(items))
                rerank_stage.update(
                    {
                        "mode": "heuristic",
                        "fallback": True,
                        "fallback_reason": type(exc).__name__,
                    }
                )
        else:
            items = rerank_documents(query, items, len(items))
            rerank_stage.update({"mode": "heuristic", "fallback": False})
    elif use_rerank:
        rerank_stage.update({"mode": "not_run", "fallback": False, "reason": "no candidates"})
    else:
        rerank_stage.update({"mode": "disabled", "fallback": False})
    pipeline_trace.setdefault("stages", []).append({**rerank_stage, "output_count": len(items)})

    before_threshold = len(items)
    if threshold_on:
        items = [item for item in items if float(item.get("score") or 0.0) >= threshold]
    pipeline_trace["stages"].append(
        {
            "name": "score_threshold",
            "enabled": threshold_on,
            "threshold": threshold if threshold_on else None,
            "input_count": before_threshold,
            "output_count": len(items),
        }
    )

    hits = items[:resolved_top_k]
    pipeline_trace["stages"].append(
        {"name": "top_k", "input_count": len(items), "output_count": len(hits), "top_k": resolved_top_k}
    )
    items, parent_stage = expand_parent_context(
        db, repo_id, hits, neighbor_window=1, metadata_filters=metadata_filters
    )
    pipeline_trace["stages"].append(parent_stage)
    for item in items:
        item["snippet"] = str(item.get("_raw_content") or item.get("snippet") or "")
    duration_ms = round((time.perf_counter() - started) * 1000)
    trace = {
        **config_dict(config),
        "top_k": resolved_top_k,
        "retrieval_method": method,
        "rerank_enabled": use_rerank,
        "score_threshold_enabled": threshold_on,
        "score_threshold": threshold,
        "source_types": requested_source_types,
        "filters": {
            "repo_id": str(repo_id),
            "source_types": requested_source_types,
            "metadata": metadata_filters or {},
        },
        "runtime": runtime_status(config),
        "fusion_method": "weighted" if method == "hybrid" else method,
        "pipeline": pipeline_trace,
    }
    return items, trace, duration_ms


def record_retrieval_test(
    db: Session,
    repo_id: str | uuid.UUID,
    query: str,
    retrieval_config: dict[str, Any],
    results: list[dict[str, Any]],
    duration_ms: int,
) -> RetrievalTestRun:
    from app.services.permissions import actor_id

    run = RetrievalTestRun(
        user_id=actor_id(db),
        repo_id=as_uuid(repo_id),
        query=query,
        retrieval_config=retrieval_config,
        results_json=results,
        duration_ms=duration_ms,
        created_at=datetime.now(timezone.utc),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run
