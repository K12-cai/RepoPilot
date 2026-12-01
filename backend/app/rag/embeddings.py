import os
from typing import Any
from urllib.parse import urlsplit

import httpx

from app.core.config import settings


def _validate_vector_dimensions(vector: list[float], dimensions: int, provider: str) -> list[float]:
    if len(vector) != dimensions:
        raise ValueError(
            f"Embedding provider '{provider}' returned {len(vector)} dimensions; expected {dimensions}. "
            "Refusing to truncate or pad vectors."
        )
    return vector


def normalize_embedding_provider(provider: str) -> str:
    provider = (provider or "").strip().lower().replace("-", "_")
    aliases = {
        "api": "openai_compatible",
        "openai": "openai_compatible",
        "remote": "openai_compatible",
        "openai_compatible": "openai_compatible",
        "dashscope": "dashscope",
    }
    resolved = aliases.get(provider)
    if resolved is None:
        raise ValueError(f"Unsupported embedding provider: {provider or '<empty>'}")
    return resolved


def validate_embedding_contract(provider: str, model: str, dimensions: int) -> None:
    configured = (
        normalize_embedding_provider(settings.embedding_provider),
        settings.embedding_model.strip(),
        settings.embedding_dimensions,
    )
    requested = (normalize_embedding_provider(provider), model.strip(), dimensions)
    if requested != configured:
        raise ValueError(
            "Embedding contract mismatch: "
            f"requested provider={requested[0]}, model={requested[1]}, dimensions={requested[2]}; "
            f"configured provider={configured[0]}, model={configured[1]}, dimensions={configured[2]}. "
            "All repositories sharing the Milvus collection must use one vector space."
        )


def embedding_contract() -> dict[str, Any]:
    return {
        "provider": normalize_embedding_provider(settings.embedding_provider),
        "model": settings.embedding_model,
        "dimensions": settings.embedding_dimensions,
    }


def embedding_provider_name() -> str:
    return normalize_embedding_provider(settings.embedding_provider)


def _embedding_payload(texts: list[str], dimensions: int, model: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "input": texts,
    }
    if dimensions:
        payload["dimensions"] = dimensions
    return payload


def embedding_api_options(provider: str) -> tuple[str, str | None]:
    if normalize_embedding_provider(provider) == "dashscope":
        return settings.dashscope_embedding_base_url.rstrip("/"), settings.dashscope_api_key
    base_url = (settings.embedding_base_url or settings.llm_base_url).rstrip("/")
    key = settings.embedding_api_key
    if not key and urlsplit(base_url).hostname == "api.openai.com":
        key = os.getenv("OPENAI_API_KEY")
    if not key and base_url == settings.llm_base_url.rstrip("/"):
        key = settings.llm_api_key
    return base_url, key


def _embed_openai_compatible(
    texts: list[str],
    dimensions: int,
    *,
    model: str,
    api_key: str | None,
    base_url: str,
) -> list[list[float]]:
    if not api_key:
        raise RuntimeError("embedding API key is not configured")

    with httpx.Client(timeout=60) as client:
        response = client.post(
            f"{base_url}/embeddings",
            headers={"Authorization": f"Bearer {api_key}"},
            json=_embedding_payload(texts, dimensions, model),
        )
        response.raise_for_status()
        rows = sorted(response.json().get("data", []), key=lambda item: int(item.get("index", 0)))
        vectors = [item.get("embedding") for item in rows]
        if len(vectors) != len(texts):
            raise ValueError("embedding response length mismatch")
        return [
            _validate_vector_dimensions([float(value) for value in vector], dimensions, "openai_compatible")
            for vector in vectors
        ]


def embed_texts(texts: list[str], dimensions: int | None = None) -> list[list[float]]:
    dimensions = dimensions or settings.embedding_dimensions
    return embed_knowledge_texts(
        texts,
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        dimensions=dimensions,
    )


def embed_text(text: str, dimensions: int | None = None) -> list[float]:
    return embed_texts([text], dimensions=dimensions)[0]


def embed_knowledge_texts(
    texts: list[str],
    *,
    provider: str,
    model: str,
    dimensions: int,
) -> list[list[float]]:
    clean_texts = [text or "" for text in texts]
    if not clean_texts:
        return []
    validate_embedding_contract(provider, model, dimensions)
    base_url, api_key = embedding_api_options(provider)
    if model != "qwen3.7-text-embedding-flash":
        return _embed_openai_compatible(clean_texts, dimensions, model=model, api_key=api_key, base_url=base_url)
    return [
        vector
        for start in range(0, len(clean_texts), 20)
        for vector in _embed_openai_compatible(
            clean_texts[start:start + 20], dimensions, model=model, api_key=api_key, base_url=base_url,
        )
    ]


def embed_knowledge_query(text: str, *, provider: str, model: str, dimensions: int) -> list[float]:
    return embed_knowledge_texts(
        [text],
        provider=provider,
        model=model,
        dimensions=dimensions,
    )[0]
