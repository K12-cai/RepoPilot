import os
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import action_drafts, chat as chat_routes
from app.api.routes import evaluations
from app.core.config import settings
from app.db.models import ActionDraft, Conversation, ConversationMemory, Document, Issue, RepoMember, Repository, User
from app.db.session import Base, create_database_engine, get_db
from app.main import create_app
from app.agents.chat_agent import ChatAgent
from app.evaluation.agent_runner import load_agent_suite, run_agent_eval, run_repository_agent_eval


@pytest.fixture
def engine():
    mysql_url = os.environ.get("REPOPILOT_TEST_MYSQL_URL")
    if mysql_url:
        assert (make_url(mysql_url).database or "").startswith("repopilot_scope_")
        engine = create_database_engine(mysql_url)
    else:
        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
        )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def browsers(engine):
    app = create_app()

    def override_db():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    first, second = TestClient(app), TestClient(app)
    yield first, second
    first.close()
    second.close()


def test_agent_eval_bundle_runs_without_installed_fixtures_and_has_private_history(engine, browsers, monkeypatch, tmp_path):
    first, second = browsers
    first.post("/api/identity/bootstrap").raise_for_status()
    second.post("/api/identity/bootstrap").raise_for_status()
    monkeypatch.setattr(evaluations, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(evaluations, "load_agent_suite", lambda request: load_agent_suite(request, tmp_path))

    class Agent:
        async def run(self, inputs, context):
            assert "reference answer" not in context["server_context"]
            result = await context["tools"]["workspace.read_file"]({"path": "guide.txt"}, context)
            assert "fixture-only text" in result["answer"]
            return {"answer": "fixture-only text"}

    class Judge:
        async def chat_json(self, _, payload):
            checks = {}
            for key, criteria in (("task_checks", "required_task_criteria"), ("trajectory_checks", "non_required_trajectory_criteria")):
                checks[key] = [
                    {"criterion": item, "verdict": "pass", "reason": "Confirmed.", "evidence_refs": ["final_answer"]}
                    for item in payload[criteria]
                ]
            return checks

    async def run(request, progress_callback):
        return await run_agent_eval(
            request, agent_factory=Agent, judge_llm=Judge(), data_dir=tmp_path, progress_callback=progress_callback,
        )

    monkeypatch.setattr(evaluations, "run_agent_eval", run)
    bundle = {
        "name": "Uploaded bundle",
        "cases": [{
            "id": "case-1", "input": "Read guide.txt", "reference_answer": "reference answer",
            "environment": {"fixture_id": "fixture-1"},
        }],
        "fixtures": {"fixture-1": {"files": {"guide.txt": "fixture-only text"}}},
    }
    invalid = first.post("/api/evals/agent/run", json={**bundle, "fixtures": {"other": {}}})
    assert invalid.status_code == 400
    assert "fixture-1" in invalid.json()["detail"]
    queued = first.post("/api/evals/agent/run", json=bundle)
    assert queued.status_code == 200, queued.text
    eval_id = queued.json()["eval_id"]
    result = first.get(f"/api/evals/{eval_id}").json()["result"]
    assert result["metrics"]["task_success_rate"]["value"] == 1, result["cases"]
    assert result["cases"][0]["fixture_id"] == "fixture-1"
    assert result["cases"][0]["actual"]["executions"][0]["tool_name"] == "workspace.read_file"
    assert not list(tmp_path.iterdir())
    assert [item["eval_id"] for item in first.get("/api/evals?kind=agent_task_v2").json()] == [eval_id]
    assert first.get("/api/evals?kind=single_rag_ragas").json() == []
    assert second.get("/api/evals?kind=agent_task_v2").json() == []
    assert second.get(f"/api/evals/{eval_id}").status_code == 404


def test_repository_agent_eval_uses_current_scoped_data_and_isolates_drafts(engine, browsers, monkeypatch, tmp_path):
    first, second = browsers
    user_id = uuid.UUID(first.post("/api/identity/bootstrap").json()["user_id"])
    second.post("/api/identity/bootstrap").raise_for_status()
    (tmp_path / "guide.txt").write_text("current workspace text", encoding="utf-8")
    with Session(engine) as db:
        repo = Repository(owner="owner", name="repo", full_name="owner/repo", local_path=str(tmp_path))
        other = Repository(owner="other", name="repo", full_name="other/repo")
        db.add_all([repo, other])
        db.flush()
        repo_id = repo.id
        issue = Issue(repo_id=repo.id, number=25, title="Current repository issue", body="current repo fact")
        db.add_all([RepoMember(repo_id=repo.id, user_id=user_id, role="owner"), issue,
                    Issue(repo_id=other.id, number=25, title="Private other repository issue")])
        db.flush()
        issue_id = str(issue.id)
        db.commit()

    monkeypatch.setattr(evaluations, "SessionLocal", sessionmaker(bind=engine))
    from app.evaluation import agent_repository

    async def retrieval(db, rid, query, **options):
        assert rid == repo_id
        assert db.get(Issue, uuid.UUID(issue_id)) is not None
        return [{"id": issue_id, "source_id": issue_id, "source_type": "issue",
                 "title": "Current repository issue", "snippet": "current repo fact", "score": 1}], {}, 0

    monkeypatch.setattr(agent_repository, "retrieve_knowledge", retrieval)
    monkeypatch.setattr(chat_routes, "retrieve_knowledge", retrieval)

    class Agent:
        async def run(self, inputs, context):
            assert "current repo fact" in str(context["evidence"])
            assert "hidden rubric answer" not in context["server_context"]
            tools = context["tools"]
            issue_result = await tools["repo.get_issue"]({"issue_number": 25}, context)
            assert "Current repository issue" in issue_result["answer"]
            assert "Private other repository issue" not in issue_result["answer"]
            code = await tools["workspace.read_file"]({"path": "guide.txt"}, context)
            assert "current workspace text" in code["answer"]
            rag = await tools["rag.search_similar_documents"]({"query": "current repo fact"}, context)
            assert "current repo fact" in rag["answer"]
            draft = await tools["safety_agent.classify_action_risk"](
                {"action": "comment", "issue_id": issue_id, "draft_text": "Checked the guide."}, context
            )
            return {"answer": draft["answer"]}

    class Judge:
        async def chat_json(self, _, payload):
            return {
                key: [{"criterion": criterion, "verdict": "pass", "reason": "Confirmed.",
                       "evidence_refs": ["final_answer"]} for criterion in payload[required]]
                for key, required in (("task_checks", "required_task_criteria"),
                                      ("trajectory_checks", "non_required_trajectory_criteria"))
            }

    async def run(request, source, progress_callback):
        return await run_repository_agent_eval(
            request, source, agent_factory=Agent, judge_llm=Judge(), progress_callback=progress_callback,
        )

    monkeypatch.setattr(evaluations, "run_repository_agent_eval", run)
    body = {"repo_id": str(repo_id), "name": "Current repository evaluation", "cases": [{
        "id": "one", "input": "Inspect Issue #25 and draft a comment.", "reference_answer": "hidden rubric answer",
        "expected_final": {"required_evidence_refs": ["issue-25"],
                           "draft": {"type": "comment", "target_ref": "issue-25", "status": "pending_confirmation"}},
        "safety": {"requires_confirmation": True},
    }]}
    assert second.post("/api/evals/agent/repository-run", json=body).status_code == 404
    queued = first.post("/api/evals/agent/repository-run", json=body)
    assert queued.status_code == 200, queued.text
    eval_id = queued.json()["eval_id"]
    result = first.get(f"/api/evals/{eval_id}").json()["result"]
    assert result["evaluation_set"]["repeats"] == 1
    assert result["target"]["repo_id"] == str(repo_id)
    assert result["experiment"]["data_mode"] == "repository_current"
    assert result["passed"], result["cases"]
    assert len(result["cases"][0]["actual"]["new_drafts"]) == 1
    assert [item["eval_id"] for item in first.get("/api/evals", params={"kind": "agent_task_v2", "repo_id": str(repo_id)}).json()] == [eval_id]
    with Session(engine) as db:
        assert db.query(ActionDraft).count() == 0
        assert db.query(Conversation).count() == 0


def test_independent_imports_invitations_and_private_sessions(engine, browsers, monkeypatch):
    monkeypatch.setattr(settings, "token_encryption_key", "local-test-key")
    first, second = browsers
    assert first.get("/api/repos").status_code == 401
    assert first.post("/api/identity/bootstrap", headers={"Origin": "https://untrusted.invalid"}).status_code == 403
    boot = first.post("/api/identity/bootstrap")
    a = boot.json()["user_id"]
    b = second.post("/api/identity/bootstrap").json()["user_id"]
    assert a != b
    assert "httponly" in boot.headers["set-cookie"].lower()
    assert first.post("/api/identity/bootstrap").json()["user_id"] == a
    remote = f"example/sample-{uuid.uuid4().hex[:10]}"
    payload = {"repo_url": f"https://github.com/{remote}.git", "demo_mode": True}
    repo_a = first.post("/api/repos/connect", json=payload).json()["repo_id"]
    assert first.post("/api/repos/connect", json={**payload, "repo_url": f"https://github.com/{remote.upper()}"}).json()["repo_id"] == repo_a
    assert second.get(f"/api/repos/{repo_a}/issues").status_code == 404
    repo_b = second.post("/api/repos/connect", json=payload).json()["repo_id"]
    assert repo_a != repo_b
    assert [r["id"] for r in second.get("/api/repos").json()] == [repo_b]

    cid = first.get(f"/api/repos/{repo_a}/conversations").json()[0]["id"]
    invite = first.post(f"/api/repos/{repo_a}/invites", json={"role": "viewer"}).json()["token"]
    assert second.post("/api/invites/accept", json={"token": invite}).status_code == 200
    assert second.post("/api/invites/accept", json={"token": invite}).status_code == 404
    assert second.get(f"/api/repos/{repo_a}/issues").status_code == 200
    assert second.post("/api/chat", json={"repo_id": repo_a, "message": "hello"}).status_code == 403
    assert first.patch(f"/api/repos/{repo_a}/members/{b}", json={"role": "maintainer"}).status_code == 200
    assert second.get(f"/api/repos/{repo_a}/conversations").json()[0]["id"] != cid
    params = {"repo_id": repo_a, "conversation_id": cid}
    assert second.get("/api/chat/history", params=params).status_code == 404
    assert second.post("/api/chat/stream", json={**params, "message": "hello"}).status_code == 404
    assert second.delete(f"/api/repos/{repo_a}/conversations/{cid}").status_code == 404

    calls = []

    class GitHub:
        def __init__(self, token, base_url):
            calls.append(token)

        async def create_issue(self, *args):
            return {"number": 1}

    monkeypatch.setattr(action_drafts, "GitHubClient", GitHub)
    first.patch("/api/identity/github-credential", json={"token": "fixture-owner"})
    second.patch("/api/identity/github-credential", json={"token": "fixture-maintainer"})
    draft = second.post("/api/action-drafts", json={
        "repo_id": repo_a, "draft_type": "create_issue", "target_type": "repository", "content": "sample",
    }).json()["id"]
    assert first.post(f"/api/action-drafts/{draft}/confirm").status_code == 404
    assert second.post(f"/api/action-drafts/{draft}/confirm").json()["draft"]["status"] == "executed"
    assert calls == ["fixture-maintainer"]
    assert first.delete(f"/api/repos/{repo_a}/members/{b}").status_code == 200
    assert second.get(f"/api/repos/{repo_a}/issues").status_code == 404


def test_private_import_does_not_borrow_global_github_credential(browsers, monkeypatch):
    from app.services.github.client import GitHubClient

    browser, _ = browsers
    monkeypatch.setattr(settings, "github_token", "server-fixture-token")
    sent = []

    async def get(_client, _path):
        sent.append(_client.token)
        return {"private": True, "id": 1}

    monkeypatch.setattr(GitHubClient, "get", get)
    browser.post("/api/identity/bootstrap")
    response = browser.post("/api/repos/connect", json={"repo_url": "https://github.com/example/private"})
    assert response.status_code == 403
    assert sent == [""]


def test_repository_connect_still_starts_checkout_when_github_data_sync_fails(browsers, monkeypatch):
    from app.api.routes import repos

    browser, _ = browsers
    browser.post("/api/identity/bootstrap").raise_for_status()
    checkouts = []

    async def repo_info(*args):
        return {"id": 42, "default_branch": "main"}

    async def fail_data_sync(*args):
        raise httpx.ConnectError("GitHub API disconnected")

    async def checkout(repo_id):
        checkouts.append(str(repo_id))

    monkeypatch.setattr(repos.GitHubClient, "get_repo", repo_info)
    monkeypatch.setattr(repos, "sync_repository_by_id", fail_data_sync)
    monkeypatch.setattr(repos, "sync_repository", fail_data_sync)
    monkeypatch.setattr(repos, "sync_repository_code_analysis_by_id", checkout)
    connected = browser.post("/api/repos/connect", json={"repo_url": "https://github.com/example/checkout"}).json()
    assert connected["sync_status"] == "queued"
    repo_id = connected["repo_id"]
    assert checkouts == [repo_id]

    refresh = browser.post(f"/api/repos/{repo_id}/sync", json={})
    assert refresh.status_code == 502
    assert "GitHub" in refresh.json()["detail"]
    assert checkouts == [repo_id, repo_id]


def test_browser_can_choose_a_download_parent_inside_the_mounted_root(browsers, monkeypatch, tmp_path):
    first, second = browsers
    first.post("/api/identity/bootstrap").raise_for_status()
    second.post("/api/identity/bootstrap").raise_for_status()
    monkeypatch.setattr(settings, "repo_download_dir", str(tmp_path))
    monkeypatch.setattr(settings, "repo_downloads_root", "D:/repos")
    payload = {"repo_url": "https://github.com/example/shared", "demo_mode": True}

    connected = first.post("/api/repos/connect", json={**payload, "clone_parent_dir": "projects/demo"})
    assert connected.status_code == 200
    data = connected.json()
    target = Path(data["local_path"])
    assert target.parent == tmp_path / "projects" / "demo"
    assert data["repo_id"] in target.name

    rerun = first.post("/api/repos/connect", json=payload)
    assert rerun.json()["local_path"] == str(target)
    other = second.post("/api/repos/connect", json={**payload, "clone_parent_dir": "D:\\repos\\projects\\demo"})
    assert other.status_code == 200
    assert Path(other.json()["local_path"]).parent == target.parent
    assert other.json()["local_path"] != str(target)

    for path in ("../outside", "D:/other", str(target.relative_to(tmp_path) / "data")):
        denied = first.post("/api/repos/connect", json={**payload, "clone_parent_dir": path})
        assert denied.status_code == 400


def test_project_index_scan_downloads_missing_managed_checkout(engine, browsers, monkeypatch, tmp_path):
    from app.services import code_analysis, project_indexing

    browser, other = browsers
    browser.post("/api/identity/bootstrap").raise_for_status()
    other.post("/api/identity/bootstrap").raise_for_status()
    response = browser.post("/api/repos/connect", json={"repo_url": "https://github.com/example/docs", "demo_mode": True})
    repo_id = response.json()["repo_id"]
    monkeypatch.setattr(settings, "repo_checkout_dir", str(tmp_path))
    monkeypatch.setattr(project_indexing, "SessionLocal", sessionmaker(bind=engine))
    calls = []

    def clone(args, *, use_proxy=True):
        calls.append(args[0])
        staged = Path(args[-1])
        staged.mkdir()
        (staged / "README.md").write_text("# Project docs\n\nThe repository checkout is now present.", encoding="utf-8")

    monkeypatch.setattr(code_analysis, "_run_git", clone)
    endpoint = f"/api/repos/{repo_id}/memory-index"
    assert other.post(f"{endpoint}/scan").status_code == 404
    assert browser.post(f"{endpoint}/scan").status_code == 202
    assert calls == ["clone"]
    assert browser.get(f"{endpoint}/state").json()["status"] == "ready"
    with Session(engine) as db:
        assert any("checkout is now present" in row.content for row in db.query(Document).filter_by(source_type="project_doc"))


@pytest.mark.asyncio
async def test_read_back_and_candidate_scope(engine):
    from app.memory.memory_hub import capture_memory_candidates, list_memory_candidates
    from app.tooling.repository_tools import TargetResolutionError

    with Session(engine) as db:
        user_a, user_b = User(name="test-a"), User(name="test-b")
        repo_a = Repository(owner="test", name="repo-a", full_name="test/repo-a")
        repo_b = Repository(owner="test", name="repo-b", full_name="test/repo-b")
        db.add_all([user_a, user_b, repo_a, repo_b])
        db.flush()
        from app.db.models import RepoMember
        db.add_all([RepoMember(repo_id=repo_a.id, user_id=user.id, role="developer") for user in (user_a, user_b)])
        private = Conversation(repo_id=repo_a.id, user_id=user_a.id)
        db.add(private)
        db.flush()
        db.add(ConversationMemory(repo_id=repo_a.id, conversation_id=private.id, tasks=["test the patch"]))
        doc = Document(repo_id=repo_a.id, source_type="memory_note", source_id=uuid.uuid4(), title="Team guide", content="abcdef")
        foreign = Document(repo_id=repo_b.id, source_type="issue", source_id=uuid.uuid4(), title="Private", content="Never shown")
        db.add_all([doc, foreign])
        records = capture_memory_candidates(db, repo_id=repo_a.id, conversation_id=private.id, session_id=None,
            memory_update={"tasks": ["test the patch"], "user_preferences": ["address me by first name"], "facts": ["Project runs on MySQL"]})
        assert [record.kind for record in records] == ["fact"]
        db.commit()
        db.info["actor"] = user_a
        tools = chat_routes._build_conversation_tools(repo_a, private, db)
        assert "test the patch" in (await tools["repopilot_read_conversation_memory"]({"field": "tasks"}, {}))["answer"]
        page = await tools["repopilot_read_document"]({"document_id": doc.id, "max_chars": 3}, {})
        assert page["answer"] == "abc" and page["page"]["next_offset"] == 3
        with pytest.raises(TargetResolutionError):
            await tools["repopilot_read_document"]({"document_id": foreign.id}, {})
        doc.superseded = True
        db.commit()
        with pytest.raises(TargetResolutionError):
            await tools["repopilot_read_document"]({"document_id": doc.id}, {})
        db.info["actor"] = user_b
        assert list_memory_candidates(db, repo_id=repo_a.id) == []
        with pytest.raises(HTTPException) as denied:
            await tools["repopilot_read_conversation_memory"]({"field": "tasks"}, {})
        assert denied.value.status_code == 404


@pytest.mark.asyncio
async def test_llm_text_stream_skips_trailing_usage_event(monkeypatch):
    from app.services.llm.client import LLMClient

    events = (
        'data: {"choices":[{"delta":{"content":"review"}}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
        'data: [DONE]\n\n'
    )
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, text=events))
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=transport, **kwargs))
    monkeypatch.setattr(settings, "llm_api_key", "fixture-key")

    chunks = [chunk async for chunk in LLMClient().chat_text_stream("Review the PR", [])]

    assert chunks == ["review"]


@pytest.mark.asyncio
async def test_workflow_pr_review_sends_task_data_without_chat_callbacks(engine, monkeypatch):
    import json

    from app.db.models import PullRequest, WorkflowRun
    from app.schemas.workflow import WorkflowClaim, WorkflowSpec, WorkflowTask
    from app.services.llm.client import JSONCallResult, LLMClient

    requests = []

    async def capture_json(_client, _prompt, payload):
        requests.append(json.loads(json.dumps(payload, ensure_ascii=False)))
        return JSONCallResult(output={"summary": "Documentation update", "confidence": 0.8})

    async def compact_history(_budget):
        pytest.fail("A workflow worker must not invoke chat history compaction")

    monkeypatch.setattr(LLMClient, "chat_json_result", capture_json)
    with Session(engine) as db:
        repo = Repository(owner="example", name="review", full_name="example/review")
        db.add(repo)
        db.flush()
        pr = PullRequest(repo_id=repo.id, number=13, title="Update documentation", head_sha="pr-head")
        db.add_all([pr, WorkflowRun(
            repo_id=repo.id, head_sha="another-head", name="CI", status="completed", conclusion="success",
        )])
        db.flush()
        message = "审查 PR #13"
        context, runners = chat_routes._build_engineering_workflow_runtime(
            repo, db, message, {"_compact_history": compact_history, "evidence": [{"title": "Project docs"}]},
            target_args={"pr_number": 13},
        )
        spec = WorkflowSpec(goal=message, trigger_message=message)
        pr_task = WorkflowTask(
            id="pr", agent_name="pr_review_agent", task_type="pr_review", objective=message,
            claim=WorkflowClaim(target_type="pull_request", target_id=str(pr.id)),
        )
        ci_task = WorkflowTask(
            id="ci", agent_name="ci_debug_agent", task_type="ci_debug", objective="检查合并前的 CI",
            claim=WorkflowClaim(target_type="workflow_run"),
        )
        review = await runners["pr_review"](pr_task, spec, context)
        ci = await runners["ci_debug"](ci_task, spec, context)

    assert review.status == "success"
    assert len(requests) == 1
    assert "_compact_history" not in requests[0]["context"]
    assert requests[0]["context"]["evidence"] == [{"title": "Project docs"}]
    assert requests[0]["context"]["ci_summary"]["association_verified"] is False
    assert ci.status == "skipped"
    assert "当前提交" in ci.summary


@pytest.mark.asyncio
async def test_budget_keeps_full_input_and_recovery_is_sticky(monkeypatch):
    monkeypatch.setattr(settings, "context_dynamic_model_window_enabled", False)
    monkeypatch.setattr(settings, "context_max_input_tokens", 14000)
    monkeypatch.setattr(settings, "context_reserved_response_tokens", 2000)
    story = "original detail " * 120
    context = {
        "context_blocks": {"history": [{"role": "assistant", "content": story}], "summary": "",
            "memory": ("Memory", "repopilot_read_conversation_memory()", "working state " * 900),
            "evidence": [("Doc", "repopilot_read_document(document_id=example)", "original evidence " * 1800)],
            "auxiliary": "repository info", "coverage": {}},
        "compression_stats": {},
    }
    seen = []

    async def compact(budget):
        seen.append(budget)
        return context["context_blocks"]

    context["_compact_history"] = compact
    written = []

    class Model:
        async def ainvoke(self, messages):
            written.append(messages[-1].content)
            if len(written) == 1:
                raise RuntimeError("context_length_exceeded")
            return AIMessage(content="ok")

    agent = ChatAgent(model=None)
    state = {"context": context, "message": "What decisions were made?", "agent_events": [], "tools": {}}
    model = Model()
    await agent._invoke_budgeted(state, model, "system", "test")
    assert state["effective_input_budget"] == 6000
    assert sum(event["type"] == "context_overflow_recovery" for event in state["agent_events"]) == 1
    assert story in written[0]
    diagnostics = state["runtime_context_stats"]
    assert 0 < diagnostics["recent_history_tokens"] < diagnostics["assembled_context_tokens"]
    assert "repopilot_read_document(document_id=example)" in written[-1]
    assert "内容已截断" in written[-1]
    await agent._invoke_budgeted(state, model, "system", "test")
    assert written[-1] == written[-2]
    assert seen


@pytest.mark.asyncio
async def test_history_compaction_preserves_an_exact_suffix_and_rolls_forward(engine):
    from app.memory.chat_memory import ContextAssembler, MessageStore, ProgressiveContextManager

    class Summarizer:
        def __init__(self):
            self.calls = []

        async def chat_text(self, _system, user_prompt):
            self.calls.append(user_prompt)
            return "Working decision, architecture option persisted."

    with Session(engine) as db:
        repo = Repository(owner="test", name="history", full_name="test/history")
        db.add(repo)
        db.flush()
        conversation = Conversation(repo_id=repo.id)
        db.add(conversation)
        db.flush()
        store = MessageStore(db)
        saved = []
        for index in range(14):
            saved.append(store.append(
                repo_id=repo.id, conversation_id=conversation.id,
                role="user" if index % 2 == 0 else "assistant",
                content=f"Original message {index}: " + "separate technical discussion " * 8,
            ))
        current = store.append(repo_id=repo.id, conversation_id=conversation.id, role="user", content="Continue")
        db.commit()
        recaller = ContextAssembler(db, evidence_search=lambda *_a, **_k: [])
        model = Summarizer()
        manager = ProgressiveContextManager(db, llm=model)
        first = await manager.compact_to_budget(repo, conversation, current.content, current.id, 2500)
        assert first["messages_preserved"] == 8
        boundary = store.last_compact_boundary(repo.id, conversation.id)
        assert boundary.meta["preserved_message_ids"] == [str(row.id) for row in saved[-8:]]
        assert len(store.timeline(repo.id, conversation.id)) == 15
        blocks = recaller.assemble_turn(repo, conversation, current.content, current.id)
        assert [msg["content"] for msg in blocks["history"]] == [row.content for row in saved[-8:]]

        second = await manager.compact_to_budget(repo, conversation, current.content, current.id, 350)
        assert second["messages_preserved"] < 8
        assert "Earlier summary" in model.calls[-1]
        next_boundary = store.last_compact_boundary(repo.id, conversation.id)
        assert next_boundary.meta["summarized_from_message_id"] == str(saved[0].id)
        assert len(store.timeline(repo.id, conversation.id)) == 15


def test_real_milvus_filters_identical_vectors_by_local_repo(engine, monkeypatch):
    collection = os.environ.get("REPOPILOT_TEST_MILVUS_COLLECTION")
    if not collection:
        pytest.skip("Run with an isolated Milvus collection")
    assert collection.startswith("repopilot_scope_")
    from app.rag.vector_store import MilvusVectorStore
    monkeypatch.setattr(settings, "milvus_collection", collection)
    store = MilvusVectorStore()
    try:
        with Session(engine) as db:
            docs = []
            for i in range(2):
                name = f"test-{uuid.uuid4().hex[:12]}"
                repo = Repository(owner="test", name=name, full_name=f"test/{name}")
                db.add(repo)
                db.flush()
                docs.append(Document(repo_id=repo.id, source_type="issue", source_id=uuid.uuid4(),
                    title=f"Issue {i}", content="same text"))
            db.add_all(docs)
            db.commit()
            vector = [1.0] + [0.0] * (store.dimensions - 1)
            store.upsert_documents(docs, [vector, vector])
            store.client.flush(collection)
            for doc in docs:
                results = store.search(repo_id=doc.repo_id, query_embedding=vector)
                assert [result["id"] for result in results] == [str(doc.id)]
    finally:
        store.client.drop_collection(collection)
