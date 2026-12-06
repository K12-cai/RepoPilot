import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agents.chat_agent import ChatAgent
from app.api.routes.chat import _attach_chat_tools
from app.db.models import Issue, PRFile, PullRequest, Repository, WorkflowRun
from app.db.session import Base
from app.schemas.repository_tools import TOOL_SCHEMAS
from app.services.chat_checkpoints import snapshot_context
from app.tooling import repository_tools
from app.tooling.repository_tools import RepositoryTools, TargetResolutionError


@pytest.fixture
def repository():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        repo = Repository(owner="owner", name="repo", full_name="owner/repo")
        other = Repository(owner="other", name="repo", full_name="other/repo")
        db.add_all([repo, other])
        db.flush()
        pr = PullRequest(repo_id=repo.id, number=16, title="Fix upload", body="Original details", state="open")
        issue = Issue(repo_id=repo.id, number=2, title="Upload error", state="open")
        run = WorkflowRun(repo_id=repo.id, github_run_id=42, name="tests", status="in_progress")
        foreign = PullRequest(repo_id=other.id, number=16, title="Private PR", state="open")
        db.add_all([pr, issue, run, foreign])
        db.flush()
        db.add(PRFile(pr_id=pr.id, filename="upload.py", status="modified", patch="+ fixed"))
        db.commit()
        yield db, repo, pr, issue, run, foreign
    engine.dispose()


@pytest.mark.parametrize("kind,tool,id_key,number_key,index,number", [
    ("pr", "repo.get_pull_request", "pr_id", "pr_number", 2, 16),
    ("issue", "repo.get_issue", "issue_id", "issue_number", 3, 2),
    ("run", "repo.get_workflow_run", "run_id", "run_number", 4, 42),
])
def test_alias_queries_reuse_only_successful_detail_and_explicit_refresh_reads_current_data(
    repository, monkeypatch, kind, tool, id_key, number_key, index, number,
):
    db, repo, *_ = repository
    row = repository[index]
    payload_name = {"pr": "pr_payload", "issue": "issue_payload", "run": "run_payload"}[kind]
    original = getattr(repository_tools, payload_name)
    calls = []

    def payload(value):
        calls.append(value.id)
        return original(value)

    monkeypatch.setattr(repository_tools, payload_name, payload)
    service = RepositoryTools(db, repo)
    detail = service.tools()[tool]
    first = asyncio.run(detail({number_key: number}, {}))
    second = asyncio.run(detail({id_key: str(row.id), "message": "Different wording"}, {}))
    assert first["data"] == second["data"]
    assert not first["reused"] and second["reused"]
    assert second["tool_calls"][0]["reused"]
    assert len(calls) == 1
    second["data"]["state"] = "must not mutate cached payload"
    if kind == "run":
        row.status = "completed"
    else:
        row.title = "Updated details"
    db.commit()
    assert asyncio.run(detail({number_key: number}, {}))["data"] == first["data"]
    refreshed = asyncio.run(detail({number_key: number, "refresh": True}, {}))
    assert not refreshed["reused"]
    assert refreshed["data"] != first["data"]
    assert len(calls) == 2
    assert TOOL_SCHEMAS[tool].model_validate({number_key: number, "refresh": True}).refresh


def test_cache_does_not_bypass_target_or_repo_validation(repository):
    db, repo, pr, _, _, foreign = repository
    service = RepositoryTools(db, repo)
    detail = service.tools()["repo.get_pull_request"]
    asyncio.run(detail({"pr_number": 16}, {}))
    for args, context in [
        ({"pr_id": str(pr.id), "pr_number": 17}, {}),
        ({"pr_number": 16}, {"_request_message": "Review PR #17"}),
        ({"pr_id": str(foreign.id)}, {}),
        ({"pr_number": 99}, {}),
    ]:
        with pytest.raises(TargetResolutionError):
            asyncio.run(detail(args, context))
    assert len(service.detail_cache) == 1
    fresh = RepositoryTools(db, repo)
    assert not asyncio.run(fresh.tools()["repo.get_pull_request"]({"pr_number": 16}, {}))["reused"]


def test_runtime_snapshot_restores_object_cache(repository):
    db, repo, pr, *_ = repository
    context = {}
    _attach_chat_tools(context, repo, None, db)
    first = asyncio.run(context["tools"]["repo.get_pull_request"]({"pr_number": 16}, context))
    restored = snapshot_context(context)
    _attach_chat_tools(restored, repo, None, db)
    result = asyncio.run(restored["tools"]["repo.get_pull_request"]({"pr_id": str(pr.id)}, restored))
    assert result["data"] == first["data"]
    assert result["reused"]


def native_state():
    messages, observations, events = [], [], []
    for batch in range(3):
        calls = [{"name": "repo__get_issue", "id": f"c{batch}-{i}", "args": {"issue_number": batch * 2 + i + 1}}
                 for i in range(2)]
        messages.append({"role": "assistant", "content": "Querying", "tool_calls": calls})
        for call in calls:
            result = {"answer_preview": f"BODY-{call['id']} " * 200,
                      "full_output": {"id": f"output-{call['id']}"}, "reused": False}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            observations.append({"tool_use_id": call["id"], "tool_name": "repo.get_issue", "observation": result})
            events.append({"type": "tool_result", "tool_use_id": call["id"], "tool_output_id": result["full_output"]["id"]})
    return {"message": "Review issues", "context": {}, "tool_messages": messages,
            "observations": observations, "agent_events": events, "tools": {}}


def assert_pairs(messages):
    pending = set()
    for message in messages:
        if isinstance(message, AIMessage):
            assert not pending
            pending = {call["id"] for call in message.tool_calls}
        else:
            assert isinstance(message, ToolMessage)
            assert message.tool_call_id in pending
            pending.remove(message.tool_call_id)
    assert not pending


def test_native_results_are_not_duplicated_in_human_prompt_and_tokens_are_counted():
    agent, state = ChatAgent(model=object()), native_state()
    prompt = agent._tool_calling_user_prompt(state)
    messages = state["_prompt_tool_messages"]
    assert_pairs(messages)
    assert len(messages) == 9
    assert "BODY-c" not in prompt
    assert "BODY-c" in messages[1].content
    total = agent._record_prompt_diagnostics(state, phase="model_decision", system_prompt="system", user_prompt=prompt)
    diagnostic = state["prompt_diagnostics"][-1]
    assert diagnostic["native_tool_message_tokens"] > 0
    assert total == sum(diagnostic[key] for key in ("system_tokens", "user_context_tokens", "tool_schema_tokens", "native_tool_message_tokens"))


def test_projection_discards_whole_batches_and_preserves_readback_references():
    agent, state = ChatAgent(model=object()), native_state()
    agent._tool_calling_user_prompt(state, tool_budget=500)
    messages = state["_prompt_tool_messages"]
    assert messages
    assert_pairs(messages)
    assert state["_prompt_tool_tokens"] <= 500
    assert state["runtime_context_stats"]["omitted_tool_batches"] > 0
    assert messages[0].tool_calls[0]["id"].startswith("c2-")
    for message in messages:
        if isinstance(message, ToolMessage):
            assert json.loads(message.content)["full_output"]["id"] == f"output-{message.tool_call_id}"


def test_incomplete_native_batch_is_not_sent_to_model():
    state = native_state()
    state["tool_messages"].pop()
    with pytest.raises(ValueError, match="all tool results"):
        ChatAgent(model=object())._tool_calling_user_prompt(state)


def test_graph_keeps_results_after_skill_load_and_journals_native_messages(repository):
    db, repo, pr, *_ = repository
    service = RepositoryTools(db, repo)
    context = {"_request_message": "Review PR #16"}
    calls = []

    async def load_skill(args, runtime):
        runtime["loaded_for_test"] = True
        return {"answer": "Reuse the known PR and proceed with analysis."}

    async def analyze(args, runtime):
        assert runtime["loaded_for_test"]
        assert args["pr_id"] == str(pr.id)
        calls.append("analysis")
        return {"answer": "Review completed"}

    class Model:
        def __init__(self):
            self.inputs = []

        async def ainvoke(self, messages):
            self.inputs.append(messages)
            assert_pairs(messages[2:])
            step = len(self.inputs)
            if step == 1:
                return AIMessage(content="", tool_calls=[{"name": "repo__get_pull_request", "id": "get", "args": {"pr_number": 16}}])
            assert "Original details" in messages[3].content
            if step == 2:
                return AIMessage(content="", tool_calls=[{"name": "skills__load", "id": "skill", "args": {"name": "pr-review"}}])
            if step == 3:
                assert messages[-1].tool_call_id == "skill"
                return AIMessage(content="", tool_calls=[{"name": "pr_review_agent__analyze_pr", "id": "review", "args": {"pr_id": str(pr.id)}}])
            return AIMessage(content="Review completed")

    agent = ChatAgent(model=object())
    raw = {**service.tools(), "skills.load": load_skill, "pr_review_agent.analyze_pr": analyze}
    tools = agent._build_langchain_tools(raw, context)
    names = agent._tool_name_map(raw)
    state = {"message": "Review PR #16", "context": {}, "tool_name_map": names,
             "observations": [], "agent_events": [], "tool_calls": [], "step": 0}
    saver, model = InMemorySaver(), Model()
    graph = agent._build_agent_graph(model, runtime_context=context, tools=tools, checkpointer=saver)
    config = {"configurable": {"thread_id": "handoff-test"}}
    result = asyncio.run(graph.ainvoke(state, config))
    assert result["final_answer"] == "Review completed"
    assert len(model.inputs) == 4 and calls == ["analysis"]
    saved = saver.get_tuple(config).checkpoint["channel_values"]["tool_messages"]
    assert json.loads(json.dumps(saved)) == saved
    assert len(saved) == 6


def test_resume_in_middle_of_tool_batch_keeps_success_and_error_results_paired():
    executed, inputs = [], []

    async def success(args, context):
        executed.append("success")
        return {"answer": "Retrieved evidence"}

    async def failure(args, context):
        executed.append("failure")
        raise ValueError("simulated missing evidence")

    class Model:
        async def ainvoke(self, messages):
            inputs.append(messages)
            if len(inputs) == 1:
                return AIMessage(content="", tool_calls=[
                    {"name": "lookup", "id": "a", "args": {}},
                    {"name": "missing", "id": "b", "args": {}},
                ])
            assert_pairs(messages[2:])
            assert [message.tool_call_id for message in messages[3:]] == ["a", "b"]
            assert json.loads(messages[-1].content)["route"] == "tool_error"
            return AIMessage(content="Only partial evidence is available")

    class Interrupted(ChatAgent):
        async def _graph_tool_action(self, state):
            if executed:
                raise RuntimeError("simulated interruption before the second tool")
            return await super()._graph_tool_action(state)

    async def run():
        model, saver, context = Model(), InMemorySaver(), {}
        agent = Interrupted(model=model)
        raw = {"lookup": success, "missing": failure}
        tools = agent._build_langchain_tools(raw, context)
        config = {"configurable": {"thread_id": "mid-batch"}}
        graph = agent._build_agent_graph(model, tools=tools, checkpointer=saver)
        state = {"message": "Read evidence", "context": {}, "tool_name_map": agent._tool_name_map(raw)}
        with pytest.raises(RuntimeError, match="interruption"):
            await graph.ainvoke(state, config)
        assert executed == ["success"]
        resumed = ChatAgent(model=model)._build_agent_graph(model, tools=tools, checkpointer=saver)
        result = await resumed.ainvoke(None, config)
        assert result["final_answer"] == "Only partial evidence is available"

    asyncio.run(run())
    assert executed == ["success", "failure"]


def test_agent_without_checkpointer_delivers_native_results_in_evaluation_path():
    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            if len(messages) == 2:
                return AIMessage(content="", tool_calls=[{"name": "lookup", "id": "eval-call", "args": {}}])
            assert_pairs(messages[2:])
            assert "known evidence" in messages[-1].content
            return AIMessage(content="Answer from known evidence")

    async def lookup(args, context):
        return {"answer": "known evidence"}

    result = asyncio.run(ChatAgent(model=Model()).run(
        {"message": "Find the evidence"}, {"tools": {"lookup": lookup}, "evaluation_mode": True},
    ))
    assert result["answer"] == "Answer from known evidence"
    assert result["completion"]["steps"] == 2
