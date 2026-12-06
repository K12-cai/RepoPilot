import asyncio
import os
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents.chat_agent import ChatAgent
from app.api.routes import chat
from app.db.models import (
    ActionDraft, AgentRun, ChatExecution, ChatMessage, ChatSession, ChatToolResult,
    Conversation, RepoMember, Repository, ToolOutput, User,
)
from app.db.session import Base, get_db
from app.main import create_app
from app.services.permissions import require_identity
from app.schemas.chat import ChatRequest
from app.services.chat_checkpoints import ChatToolResultStore, chat_execution_lock, snapshot_context
from app.services.chat_checkpoints import open_checkpointer
from app.db.session import create_database_engine
from app.core.config import settings
from app.tooling.tool_outputs import ToolOutputStore


class Model:
    def __init__(self, *, tool=False, fail=False):
        self.tool = tool
        self.fail = fail
        self.calls = 0
        self.inputs = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.inputs.append(messages)
        self.calls += 1
        if self.fail:
            raise RuntimeError("simulated model outage")
        if self.tool and self.calls == 1:
            return AIMessage(content="", tool_calls=[{
                "name": "safety_agent__classify_action_risk", "id": "call-draft",
                "args": {"action": "create_issue", "draft_text": "Investigate the timeout"},
            }])
        return AIMessage(content="草稿已准备，等待确认。")


class CrashAfterTool(ChatAgent):
    async def _graph_tool_action(self, state):
        await super()._graph_tool_action(state)
        raise RuntimeError("crash after committed tool result, before checkpoint")


@pytest.fixture
def runtime(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    db = Session(engine)
    user = User(name="owner")
    db.add(user)
    db.flush()
    repo = Repository(owner="test", name="repo", full_name="test/repo", imported_by_user_id=user.id)
    db.add(repo)
    db.flush()
    db.add(RepoMember(repo_id=repo.id, user_id=user.id, role="owner"))
    conversation = Conversation(repo_id=repo.id, user_id=user.id)
    db.add(conversation)
    db.commit()
    db.info["actor"] = user
    saver = InMemorySaver()

    @asynccontextmanager
    async def checkpointer(_engine):
        yield saver

    async def evidence(*args):
        return lambda *_args, **_kwargs: []

    async def memory(*args, **kwargs):
        return {}

    monkeypatch.setattr(chat, "open_checkpointer", checkpointer)
    monkeypatch.setattr(chat, "_prepare_turn_evidence", evidence)
    monkeypatch.setattr(chat.SessionSealer, "_build_memory_update", memory)
    payload = ChatRequest(repo_id=repo.id, conversation_id=conversation.id, message="请创建一个关于接口超时的 Issue 草稿")
    yield db, payload, saver
    db.close()
    engine.dispose()


async def collect(db, **kwargs):
    return [event async for event in chat._chat_execution_events(db, **kwargs)]


def test_resume_after_tool_commit_reuses_draft_archive_and_original_messages(runtime, monkeypatch):
    db, payload, saver = runtime
    monkeypatch.setattr(chat, "ChatAgent", lambda: CrashAfterTool(model=Model(tool=True)))
    events = asyncio.run(collect(db, payload=payload))
    failed = events[-1]["data"]
    run_id = uuid.UUID(failed["run_id"])
    assert failed["resumable"]
    assert db.query(ActionDraft).count() == 1
    assert db.query(ChatToolResult).count() == 1
    assert db.query(ToolOutput).count() == 1
    snapshot = saver.get_tuple({"configurable": {"thread_id": str(run_id)}})
    assert snapshot.checkpoint["channel_values"]["step"] == 1
    assert "tools" not in snapshot.checkpoint["channel_values"]
    assert all(not key.startswith("_") for key in snapshot.checkpoint["channel_values"]["context"])

    # Rebuild the agent, tools and DB session as a new request would.
    actor = db.info["actor"].id
    engine = db.get_bind()
    db.close()
    with Session(engine) as resumed_db:
        resumed_db.info["actor"] = resumed_db.get(User, actor)
        model = Model()
        monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=model))
        execution = resumed_db.get(ChatExecution, run_id)
        resumed = asyncio.run(collect(resumed_db, execution=execution))[-1]["data"]
        assert resumed["run_id"] == failed["run_id"]
        assert resumed["message_id"] == failed["message_id"]
        assert resumed["completion"]["steps"] == 2
        assert model.calls == 1
        assert [message.type for message in model.inputs[0]] == ["system", "human", "ai", "tool"]
        assert model.inputs[0][-1].tool_call_id == "call-draft"
        assert not resumed["resumable"]
        for table in (ActionDraft, ChatToolResult, ToolOutput, AgentRun, ChatSession):
            assert resumed_db.query(table).count() == 1, table
        assert resumed_db.query(ChatMessage).count() == 2
        assert resumed_db.get(ChatExecution, run_id).status == "completed"
        again = asyncio.run(collect(resumed_db, execution=execution))[-1]["data"]
        assert again == resumed
        assert model.calls == 1


def test_resume_after_model_failure_keeps_previous_tool_result(runtime, monkeypatch):
    db, payload, saver = runtime

    class FailsOnSecondModelCall(Model):
        async def ainvoke(self, messages, **kwargs):
            if self.calls:
                raise RuntimeError("simulated model outage")
            return await super().ainvoke(messages, **kwargs)

    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=FailsOnSecondModelCall(tool=True)))
    failed = asyncio.run(collect(db, payload=payload))[-1]["data"]
    execution = db.get(ChatExecution, uuid.UUID(failed["run_id"]))
    model = Model()
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=model))
    final = asyncio.run(collect(db, execution=execution))[-1]["data"]
    assert final["completion"]["steps"] == 2
    assert model.calls == 1
    assert db.query(ActionDraft).count() == 1


def test_saved_final_answer_survives_failure_during_archival(runtime, monkeypatch):
    db, payload, saver = runtime
    finish = chat._finish_chat_execution

    async def fail(*args):
        raise RuntimeError("simulated archive failure")

    monkeypatch.setattr(chat, "_finish_chat_execution", fail)
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=Model()))
    failed = asyncio.run(collect(db, payload=payload))[-1]["data"]
    monkeypatch.setattr(chat, "_finish_chat_execution", finish)
    model = Model(fail=True)
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=model))
    execution = db.get(ChatExecution, uuid.UUID(failed["run_id"]))
    final = asyncio.run(collect(db, execution=execution))[-1]["data"]
    assert final["answer"] == "草稿已准备，等待确认。"
    assert model.calls == 0
    assert db.query(ChatSession).count() == 1
    assert db.query(ChatMessage).count() == 2


def test_resume_checks_owner_membership_and_conversation(runtime, monkeypatch):
    db, payload, saver = runtime
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=Model(fail=True)))
    failed = asyncio.run(collect(db, payload=payload))[-1]["data"]
    run_id = uuid.UUID(failed["run_id"])
    owner = db.info["actor"]
    other = User(name="other")
    db.add(other)
    db.flush()
    db.add(RepoMember(repo_id=payload.repo_id, user_id=other.id, role="maintainer"))
    db.commit()
    db.info["actor"] = other
    with pytest.raises(HTTPException) as error:
        chat._owned_execution(db, run_id)
    assert error.value.status_code == 404
    db.info["actor"] = owner
    db.get(RepoMember, (payload.repo_id, owner.id)).role = "viewer"
    db.commit()
    with pytest.raises(HTTPException) as error:
        chat._owned_execution(db, run_id)
    assert error.value.status_code == 403


def test_concurrent_execution_is_rejected(runtime):
    db, payload, saver = runtime

    async def run():
        async with chat_execution_lock(db.get_bind(), payload.conversation_id):
            with pytest.raises(HTTPException) as error:
                async with chat_execution_lock(db.get_bind(), payload.conversation_id):
                    pass
            assert error.value.status_code == 409

    asyncio.run(run())


def test_checkpoint_context_excludes_runtime_objects():
    context = {"repo_id": "R1", "active_skills": [], "tools": {"x": lambda: None}, "_db": object()}
    assert snapshot_context(context) == {"repo_id": "R1", "active_skills": []}


def test_resume_preserves_exhausted_step_budget(runtime, monkeypatch):
    db, payload, saver = runtime
    monkeypatch.setattr(ChatAgent, "max_steps", 1)
    monkeypatch.setattr(chat, "ChatAgent", lambda: CrashAfterTool(model=Model(tool=True)))
    failed = asyncio.run(collect(db, payload=payload))[-1]["data"]
    execution = db.get(ChatExecution, uuid.UUID(failed["run_id"]))
    before = saver.get_tuple({"configurable": {"thread_id": failed["run_id"]}})
    model = Model(fail=True)
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=model))
    result = asyncio.run(collect(db, execution=execution))[-1]["data"]
    after = saver.get_tuple({"configurable": {"thread_id": failed["run_id"]}})
    assert result["completion"]["status"] == "budget_exhausted"
    assert result["completion"]["steps"] == 1
    assert model.calls == 0
    assert before.checkpoint["channel_values"]["tool_call_counts"] == after.checkpoint["channel_values"]["tool_call_counts"]


def test_draft_rolls_back_if_tool_result_cannot_commit(runtime, monkeypatch):
    db, payload, saver = runtime

    def fail(*args):
        raise RuntimeError("simulated tool result persistence failure")

    monkeypatch.setattr(ChatToolResultStore, "save", fail)
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=Model(tool=True)))
    result = asyncio.run(collect(db, payload=payload))[-1]["data"]
    assert result["completion"]["tool_error_count"] == 1
    assert db.query(ActionDraft).count() == 0
    assert db.query(ChatToolResult).count() == 0


def test_disconnect_before_first_checkpoint_can_resume_without_duplicate_messages(runtime, monkeypatch):
    db, payload, saver = runtime

    async def disconnect():
        events = chat._chat_execution_events(db, payload=payload)
        started = await anext(events)
        await events.aclose()
        return started["data"]["run_id"]

    run_id = asyncio.run(disconnect())
    execution = db.get(ChatExecution, uuid.UUID(run_id))
    assert execution.status == "interrupted"
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=Model()))
    result = asyncio.run(collect(db, execution=execution))[-1]["data"]
    assert not result["resumable"]
    assert db.query(ChatMessage).count() == 2


def test_stream_history_status_and_resume_http_entrypoints(runtime, monkeypatch):
    db, payload, saver = runtime
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[require_identity] = lambda: db.info["actor"]
    client = TestClient(app)
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=Model(fail=True)))
    response = client.post("/api/chat/stream", json=payload.model_dump(mode="json"))
    assert response.status_code == 200
    assert "run_started" in response.text
    run_id = str(db.query(ChatExecution).one().id)
    assert client.get(f"/api/chat/runs/{run_id}").json()["status"] == "interrupted"
    query = {"repo_id": str(payload.repo_id), "conversation_id": str(payload.conversation_id)}
    history = client.get("/api/chat/history", params=query).json()
    assert history[-1]["resumable"] is True
    assert history[-1]["run_id"] == run_id
    monkeypatch.setattr(chat, "ChatAgent", lambda: ChatAgent(model=Model()))
    result = client.post(f"/api/chat/runs/{run_id}/resume").json()
    assert result["run_id"] == run_id
    assert not result["resumable"]
    again = client.post(f"/api/chat/runs/{run_id}/resume").json()
    assert again == result
    assert client.get(f"/api/chat/runs/{run_id}").json()["status"] == "completed"
    history = client.get("/api/chat/history", params=query).json()
    assert len(history) == 2
    assert history[-1]["resumable"] is False
    client.close()


@pytest.mark.skipif(not os.environ.get("CHECKPOINT_TEST_DATABASE"), reason="requires an isolated MySQL database")
def test_mysql_recovers_after_actual_process_exit():
    run_id = str(uuid.uuid4())
    environment = {**os.environ, "PYTHONPATH": os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", "")}
    first = subprocess.run([sys.executable, __file__, "crash", run_id], capture_output=True, text=True, timeout=90, env=environment)
    assert first.returncode == 73, first.stdout + first.stderr
    second = subprocess.run([sys.executable, __file__, "resume", run_id], capture_output=True, text=True, timeout=90, env=environment)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "MYSQL_RECOVERY_OK" in second.stdout


async def _process_probe(phase, run_id):
    from sqlalchemy.engine import make_url

    database = os.environ["CHECKPOINT_TEST_DATABASE"]
    assert database.startswith("repopilot_checkpoint_test_")
    url = make_url(settings.database_url).set(database=database)
    engine = create_database_engine(url.render_as_string(hide_password=False))
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        if phase == "crash":
            user = User(name="checkpoint-test")
            db.add(user)
            db.flush()
            repo = Repository(owner="fixture", name="checkpoint", full_name="fixture/checkpoint")
            db.add(repo)
            db.flush()
            conversation = Conversation(user_id=user.id, repo_id=repo.id)
            db.add(conversation)
            db.flush()
            message = ChatMessage(repo_id=repo.id, conversation_id=conversation.id, role="user", content="Create an issue draft")
            db.add(message)
            db.flush()
            execution = ChatExecution(
                id=uuid.UUID(run_id), user_id=user.id, repo_id=repo.id,
                conversation_id=conversation.id, user_message_id=message.id,
            )
            db.add(execution)
            db.commit()
        else:
            execution = db.get(ChatExecution, uuid.UUID(run_id))

        async def draft(args, context):
            assert phase == "crash", "committed draft tool must not execute again"
            row = ActionDraft(repo_id=execution.repo_id, draft_type="create_issue", target_type="repository", content="test draft", title=run_id)
            db.add(row)
            db.flush()
            return {"route": "safety_draft", "answer": str(row.id), "citations": []}

        class ExitAfterTool(ChatAgent):
            async def _graph_tool_action(self, state):
                await super()._graph_tool_action(state)
                os._exit(73)

        async with chat_execution_lock(engine, execution.conversation_id):
            async with open_checkpointer(engine) as saver:
                context = {
                    "repo_id": str(execution.repo_id), "conversation_id": str(execution.conversation_id),
                    "tools": {"safety_agent.classify_action_risk": draft}, "_checkpointer": saver,
                    "_run_id": run_id, "_resume": phase == "resume",
                    "_tool_result_store": ChatToolResultStore(db, execution.id),
                    "_tool_output_store": ToolOutputStore(engine),
                }
                agent = ExitAfterTool(model=Model(tool=True)) if phase == "crash" else ChatAgent(model=Model())
                result = await agent.run({"message": "Create an issue draft"}, context)
                assert result["completion"]["steps"] == 2
                assert db.query(ActionDraft).filter(ActionDraft.title == run_id).count() == 1
                assert db.query(ChatToolResult).filter(ChatToolResult.run_id == execution.id).count() == 1
                assert db.query(ToolOutput).filter(ToolOutput.conversation_id == execution.conversation_id).count() == 1
                saved = await saver.aget_tuple({"configurable": {"thread_id": run_id}})
                assert saved.checkpoint["channel_values"]["completion_status"] == "completed"
                print("MYSQL_RECOVERY_OK", flush=True)
    engine.dispose()


if __name__ == "__main__":
    asyncio.run(_process_probe(sys.argv[1], sys.argv[2]))
