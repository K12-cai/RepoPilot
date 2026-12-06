import asyncio
import json
from types import SimpleNamespace

import pytest

from app.agents.chat_agent import ChatAgent
from app.agents.ci_debug_agent import CIDebugAgent
from app.agents.issue_agent import IssueAgent
from app.agents.pr_review_agent import PRReviewAgent
from app.services.llm.client import JSONCallResult


class StubLLM:
    def __init__(self, output):
        self.output = output

    async def chat_json(self, prompt, payload):
        return self.output

    async def chat_json_result(self, prompt, payload):
        return JSONCallResult(output=self.output)


AGENT_INPUTS = [
    (IssueAgent, {"number": 25, "title": "Login fails", "body": "Steps to reproduce"}),
    (PRReviewAgent, {"number": 25, "files": [{"filename": "auth.py", "additions": 10}]}),
    (CIDebugAgent, {"name": "Tests", "logs_text": "pytest: test failed"}),
]


@pytest.mark.parametrize("agent_class,inputs", AGENT_INPUTS)
@pytest.mark.parametrize("model_output", [{}, {"confidence": "invalid"}])
def test_rule_fallback_is_marked_for_empty_and_invalid_model_output(agent_class, inputs, model_output):
    agent = agent_class(llm=StubLLM(model_output))
    result = asyncio.run(agent.run(inputs, {}))
    assert result["analysis_source"] == "rule_fallback"
    assert result["degraded"] is True
    assert "规则检查" in result["analysis_notice"]
    assert "深入分析尚未完成" in result["analysis_notice"]
    assert result["_skill_runtime"]["validation"] == "analysis_executed"


@pytest.mark.parametrize("agent_class,inputs", AGENT_INPUTS)
def test_valid_model_output_is_not_marked_as_rule_fallback(agent_class, inputs):
    agent = agent_class(llm=StubLLM({"summary": "Model analysis", "failure_summary": "Model analysis"}))
    result = asyncio.run(agent.run(inputs, {}))
    assert result.get("analysis_source") != "rule_fallback"
    assert not result.get("degraded")


def test_fallback_metadata_survives_tool_result_and_runtime_projection(monkeypatch):
    monkeypatch.setattr("app.agents.chat_agent.default_context_budget", lambda: SimpleNamespace(tool_observation_tokens=900))
    analysis = asyncio.run(PRReviewAgent(llm=StubLLM({})).run(AGENT_INPUTS[1][1], {}))

    class StubTool:
        calls = 0

        async def ainvoke(self, arguments):
            self.calls += 1
            return {"route": "pr_review", "analysis": analysis, "answer": "Long review. " * 1000}

    tool = StubTool()
    agent = ChatAgent()
    state = {"tools": {"review": tool}, "context": {}, "step": 1}
    summary, message, event = asyncio.run(agent._complete_tool_call(
        "review", "pr_review_agent.analyze_pr", "call_1", {"pr_id": "PR1"}, state,
    ))
    assert event["status"] == "success"
    assert tool.calls == 1
    assert len(summary["answer_preview"]) < 10000
    assert json.loads(message.content)["analysis_source"] == "rule_fallback"
    projected, _, _ = agent._runtime_tool_context(state, budget=1800)
    observation = projected[0]["observation"]
    assert observation["analysis_source"] == "rule_fallback"
    assert observation["degraded"] is True
    assert observation["analysis_notice"] == analysis["analysis_notice"]
    assert "深入分析尚未完成" in agent._local_observation_answer(state)
