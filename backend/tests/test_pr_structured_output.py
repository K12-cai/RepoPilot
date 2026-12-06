import asyncio
import json
from copy import deepcopy

import httpx
import pytest

from app.agents.chat_agent import ChatAgent
from app.agents.pr_review_agent import PRReviewAgent
from app.services.llm.client import JSONCallResult, LLMClient
from app.services.llm.usage_capture import capture_structured_calls


PR = {"number": 16, "title": "Fix upload order", "files": [{
    "filename": "upload.py", "patch": "-return parts\n+return sorted(parts)", "additions": 1, "deletions": 1,
}]}
VALID = {"summary": "Order completed upload parts before assembly", "confidence": 0.8,
         "plan": ["Inspect assembly order"], "key_changes": ["Sort parts by index"]}


class SequenceLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    async def chat_json_result(self, prompt, payload):
        self.calls.append((prompt, deepcopy(payload)))
        assert len(self.calls) <= len(self.responses), "unexpected extra model request"
        return self.responses[len(self.calls) - 1]


def test_first_valid_review_returns_without_repair_and_receives_field_types():
    llm = SequenceLLM(JSONCallResult(output=VALID))
    result = asyncio.run(PRReviewAgent(llm=llm).run(PR, {}))
    assert result["summary"] == VALID["summary"]
    assert result["analysis_source"] == "llm" and not result["degraded"]
    assert len(llm.calls) == 1
    schema = llm.calls[0][1]["output_schema"]
    assert schema["properties"]["plan"]["type"] == "array"
    assert schema["properties"]["plan"]["items"]["type"] == "string"
    assert not result["analysis_diagnostics"]["repair_attempted"]


def test_invalid_types_send_exact_feedback_with_same_evidence_and_repair_once():
    invalid = {**VALID, "plan": {"step1": "Inspect order"}, "key_changes": "Sort parts"}
    llm = SequenceLLM(JSONCallResult(output=invalid), JSONCallResult(output=VALID))
    result = asyncio.run(PRReviewAgent(llm=llm).run(PR, {"conversation_evidence": ["Known upload-order requirement"]}))
    assert result["analysis_source"] == "llm" and not result["degraded"]
    assert result["plan"] == VALID["plan"]
    first, second = (item[1] for item in llm.calls)
    for field in ("pull_request", "diff_chunks", "context", "output_schema"):
        assert first[field] == second[field]
    feedback = second["validation_feedback"]
    assert feedback["previous_output"] == invalid
    assert {tuple(error["field"]) for error in feedback["errors"]["errors"]} == {("plan",), ("key_changes",)}
    assert all(error["type"] == "list_type" for error in feedback["errors"]["errors"])
    diagnostics = result["analysis_diagnostics"]
    assert diagnostics["repair_attempted"] and diagnostics["repaired"]
    assert [attempt["status"] for attempt in diagnostics["attempts"]] == ["failed", "validated"]
    assert "previous_output" not in json.dumps(diagnostics)


def test_second_invalid_review_falls_back_with_both_failure_reasons():
    llm = SequenceLLM(
        JSONCallResult(output={**VALID, "plan": "invalid"}),
        JSONCallResult(output={**VALID, "confidence": 7}),
    )
    result = asyncio.run(PRReviewAgent(llm=llm).run(PR, {}))
    assert result["analysis_source"] == "rule_fallback" and result["degraded"]
    diagnostics = result["analysis_diagnostics"]
    assert len(llm.calls) == 2
    assert diagnostics["repair_attempted"] and not diagnostics["repaired"]
    assert diagnostics["fallback_reason"] == "schema_validation_failed"
    assert diagnostics["attempts"][0]["error"]["errors"][0]["field"] == ["plan"]
    assert diagnostics["attempts"][1]["error"]["errors"][0]["field"] == ["confidence"]
    assert result["confidence"] <= 1


@pytest.mark.parametrize("kind", ["invalid_json", "non_object_json", "empty_content", "empty_output"])
def test_malformed_json_or_empty_output_can_be_repaired(kind):
    failed = JSONCallResult(output={}) if kind == "empty_output" else JSONCallResult(
        error={"kind": kind}, raw_content="```json\n{}\n```",
    )
    llm = SequenceLLM(failed, JSONCallResult(output=VALID))
    result = asyncio.run(PRReviewAgent(llm=llm).run(PR, {}))
    assert result["analysis_source"] == "llm"
    assert len(llm.calls) == 2
    assert llm.calls[1][1]["validation_feedback"]["errors"]["kind"] == kind


@pytest.mark.parametrize("error", [
    {"kind": "http_error", "status_code": 401}, {"kind": "request_timeout"}, {"kind": "missing_api_key"},
])
def test_request_failures_are_recorded_without_format_repair(error):
    llm = SequenceLLM(JSONCallResult(error=error))
    result = asyncio.run(PRReviewAgent(llm=llm).run(PR, {}))
    assert result["analysis_source"] == "rule_fallback"
    diagnostics = result["analysis_diagnostics"]
    assert diagnostics["attempts"][0]["error"] == error
    assert not diagnostics["repair_attempted"] and len(llm.calls) == 1


def test_diagnostics_survive_tool_message_and_runtime_projection():
    llm = SequenceLLM(JSONCallResult(output={**VALID, "plan": "invalid"}), JSONCallResult(output={}))
    analysis = asyncio.run(PRReviewAgent(llm=llm).run(PR, {}))

    class Tool:
        async def ainvoke(self, arguments):
            return {"analysis": analysis, "answer": "Long review " * 2000}

    agent = ChatAgent(model=object())
    state = {"tools": {"review": Tool()}, "context": {}}
    summary, message, event = asyncio.run(agent._complete_tool_call(
        "review", "pr_review_agent.analyze_pr", "review-16", {}, state,
    ))
    assert summary["analysis_diagnostics"] == analysis["analysis_diagnostics"]
    assert json.loads(message.content)["analysis_diagnostics"] == summary["analysis_diagnostics"]
    observations, _, _ = agent._runtime_tool_context(state, budget=1800)
    assert observations[0]["observation"]["analysis_diagnostics"] == summary["analysis_diagnostics"]


def install_transport(monkeypatch, handler):
    original = httpx.AsyncClient
    monkeypatch.setattr("app.services.llm.client.httpx.AsyncClient", lambda **kwargs: original(
        **kwargs, transport=httpx.MockTransport(handler),
    ))
    client = LLMClient()
    client.base_url = "https://example.test/v1"
    client.api_key = "test-secret-must-stay-private"
    return client


def test_http_error_preserves_status_without_provider_body_or_credentials(monkeypatch):
    def respond(request):
        return httpx.Response(401, json={"error": {"message": request.headers["authorization"]}})

    client = install_transport(monkeypatch, respond)
    result = asyncio.run(client.chat_json_result("Return JSON", {}))
    assert result.error == {"kind": "http_error", "status_code": 401}
    assert client.api_key not in repr(result) and result.raw_content is None


@pytest.mark.parametrize("content,kind", [("```json\n{}\n```", "invalid_json"), ("[]", "non_object_json"), ("", "empty_content")])
def test_json_decode_diagnostics_and_legacy_empty_result(monkeypatch, content, kind):
    client = install_transport(monkeypatch, lambda request: httpx.Response(200, json={
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }))
    with capture_structured_calls() as calls:
        result = asyncio.run(client.chat_json_result("Return JSON", {}))
    assert result.error["kind"] == kind
    assert calls[0]["status"] == "error" and calls[0]["error_kind"] == kind
    assert calls[0]["total_tokens"] == 8
    assert asyncio.run(client.chat_json("Return JSON", {})) == {}


def test_client_valid_result_keeps_legacy_api_compatible(monkeypatch):
    client = install_transport(monkeypatch, lambda request: httpx.Response(200, json={
        "choices": [{"message": {"content": json.dumps(VALID)}}],
    }))
    assert asyncio.run(client.chat_json("Return JSON", {})) == VALID
