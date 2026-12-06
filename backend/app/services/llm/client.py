import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.core.config import settings
from app.memory.context_compression import prompt_cache_model_kwargs
from app.services.llm.usage_capture import start_call


@dataclass
class JSONCallResult:
    output: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    raw_content: str | None = field(default=None, repr=False)


class LLMClient:
    def __init__(self) -> None:
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model

    def _provider_options(self) -> dict[str, Any]:
        options = prompt_cache_model_kwargs()
        extra_body = options.pop("extra_body", {})
        return {**options, **extra_body}

    async def chat_json(self, system_prompt: str, user_payload: dict[str, Any]) -> dict[str, Any]:
        result = await self.chat_json_result(system_prompt, user_payload)
        return result.output or {}

    async def chat_json_result(self, system_prompt: str, user_payload: dict[str, Any]) -> JSONCallResult:
        if not self.api_key:
            return JSONCallResult(error={"kind": "missing_api_key"})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
        }
        payload.update(self._provider_options())
        usage_record = start_call(self.model)
        async with httpx.AsyncClient(timeout=60) as client:
            try:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                response.raise_for_status()
                try:
                    response_data = response.json()
                except ValueError:
                    return self._json_failure(usage_record, "invalid_provider_json")
                if not isinstance(response_data, dict):
                    return self._json_failure(usage_record, "invalid_response_shape")
                if usage_record is not None:
                    raw_usage = response_data.get("usage")
                    usage = raw_usage if isinstance(raw_usage, dict) else {}
                    usage_record.update(status="completed", source="provider" if usage else "unavailable",
                                        input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                                        total_tokens=usage.get("total_tokens"))
                choices = response_data.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    return self._json_failure(usage_record, "missing_choices")
                message = choices[0].get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, str) or not content.strip():
                    return self._json_failure(usage_record, "empty_content")
                try:
                    output = json.loads(content)
                except ValueError:
                    return self._json_failure(usage_record, "invalid_json", raw_content=content,
                                              finish_reason=choices[0].get("finish_reason"))
                if not isinstance(output, dict):
                    return self._json_failure(usage_record, "non_object_json", raw_content=content)
                return JSONCallResult(output=output, raw_content=content)
            except httpx.HTTPStatusError as exc:
                # Never retain provider bodies, URLs or headers: they may echo credentials.
                return self._json_failure(usage_record, "http_error", status_code=exc.response.status_code)
            except httpx.TimeoutException:
                return self._json_failure(usage_record, "request_timeout")
            except httpx.HTTPError as exc:
                return self._json_failure(usage_record, "request_error", exception_type=type(exc).__name__)

    @staticmethod
    def _json_failure(usage_record, kind, *, raw_content=None, **details):
        if usage_record is not None:
            usage_record.update(status="error", error_kind=kind)
        return JSONCallResult(error={"kind": kind, **details}, raw_content=raw_content)

    async def chat_text(self, system_prompt: str, user_message: str) -> str:
        if not self.api_key:
            return ""

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        }
        payload.update(self._provider_options())
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError:
                return ""
            return str(response.json()["choices"][0]["message"].get("content") or "")

    async def chat_text_stream(self, system_prompt: str, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        if not self.api_key:
            return

        payload_messages = [{"role": "system", "content": system_prompt}, *messages]
        payload: dict[str, Any] = {"model": self.model, "messages": payload_messages, "stream": True}
        payload.update(self._provider_options())
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            ) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError:
                    return
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line.removeprefix("data: ").strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") if isinstance(chunk, dict) else None
                    if not choices:
                        # The provider can send a final usage-only event with no choices.
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield str(content)
