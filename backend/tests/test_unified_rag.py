import json
import uuid

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.models import Base, Conversation, Document, Issue, KnowledgeBaseConfig, Repository, RepositoryRagIndex
from app.evaluation import ragas_runner
from app.rag import incremental, knowledge_base
from app.rag.knowledge_base import retrieve_knowledge


@pytest.fixture
def repo_database():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        repo = Repository(owner="test", name="rag", full_name="test/rag")
        db.add(repo)
        db.commit()
        yield db, repo
    engine.dispose()


@pytest.fixture
def vector_backend(monkeypatch):
    vectors, embedding_inputs, deletes = {}, [], []

    def embed(texts, **kwargs):
        embedding_inputs.extend(texts)
        return [[float(len(text))] * kwargs["dimensions"] for text in texts]

    def upsert(docs, values):
        for doc, vector in zip(docs, values, strict=True):
            vectors[str(doc.id)] = (list(vector), dict(doc.meta))

    def delete(*, repo_id, document_ids):
        deletes.extend(document_ids)
        for doc_id in document_ids:
            vectors.pop(str(doc_id), None)

    monkeypatch.setattr(incremental, "embed_knowledge_texts", embed)
    monkeypatch.setattr(incremental, "upsert_milvus_documents", upsert)
    monkeypatch.setattr(incremental, "delete_milvus_documents", delete)
    monkeypatch.setattr(incremental, "read_milvus_embeddings", lambda ids: {
        str(doc_id): vectors[str(doc_id)][0] for doc_id in ids if str(doc_id) in vectors
    })
    return vectors, embedding_inputs, deletes


def _queue(db, repo_id):
    incremental.request_index_check(db, repo_id)
    db.commit()


def _docs(db, repo_id):
    return {doc.content: doc.id for doc in db.query(Document).filter_by(repo_id=repo_id)}


def test_incremental_updates_only_changed_content_and_coalesces_requests(repo_database, vector_backend):
    db, repo = repo_database
    rid = repo.id
    vectors, embedding_inputs, deletes = vector_backend
    issue = Issue(repo_id=rid, number=12, title="Incident", labels=["bug"],
                  body="## A\nAlpha recovery.\n\n## B\nBeta recovery.\n\n## C\nGamma recovery.")
    db.add(issue)
    _queue(db, rid)
    incremental.run_repository_index_check(db, rid)
    before = _docs(db, rid)
    assert len(before) == len(embedding_inputs) == 3
    _queue(db, rid)
    _queue(db, rid)
    incremental.run_repository_index_check(db, rid)
    assert len(embedding_inputs) == 3 and _docs(db, rid) == before
    assert db.get(RepositoryRagIndex, rid).completed_generation == 3
    issue.labels = ["bug", "recovered"]
    _queue(db, rid)
    incremental.run_repository_index_check(db, rid)
    assert _docs(db, rid) == before and len(embedding_inputs) == 3
    assert all(meta["labels"] == ["bug", "recovered"] for _, meta in vectors.values())
    issue.body = issue.body.split("\n\n## C")[0]
    _queue(db, rid)
    incremental.run_repository_index_check(db, rid)
    after = _docs(db, rid)
    assert len(after) == len(vectors) == 2
    assert len(embedding_inputs) == 3
    assert all(before[text] == doc_id for text, doc_id in after.items())
    assert set(deletes) == set(before.values()) - set(after.values())


def test_incremental_retries_partial_milvus_write_with_reserved_ids(repo_database, vector_backend, monkeypatch):
    db, repo = repo_database
    rid = repo.id
    vectors, _, _ = vector_backend
    issue = Issue(repo_id=rid, number=12, title="Incident", body="Old behavior.")
    db.add(issue)
    _queue(db, rid)
    incremental.run_repository_index_check(db, rid)
    previous = _docs(db, rid)
    issue.body = "New behavior."
    _queue(db, rid)
    delete = incremental.delete_milvus_documents

    def unavailable(**kwargs):
        raise RuntimeError("test outage after upsert")

    monkeypatch.setattr(incremental, "delete_milvus_documents", unavailable)
    with pytest.raises(RuntimeError):
        incremental.run_repository_index_check(db, rid)
    assert _docs(db, rid) == previous
    job = db.get(RepositoryRagIndex, rid, populate_existing=True)
    assert job.status == "failed"
    assert job.completed_generation < job.requested_generation
    assert len(job.pending["new_ids"]) == 1
    reserved = job.pending["new_ids"][0]
    assert reserved in vectors
    monkeypatch.setattr(incremental, "delete_milvus_documents", delete)
    incremental.run_repository_index_check(db, rid)
    assert {str(x) for x in _docs(db, rid).values()} == set(vectors) == {reserved}
    assert db.get(RepositoryRagIndex, rid, populate_existing=True).pending is None


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_qwen_rerank_request_formats(monkeypatch, native):
    native_url = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    compatible_base = "https://workspace.example/compatible-api/v1"
    input_fields = {"query": "recovery", "documents": ["First", "Second"]}
    parameters = {"top_n": 2, "instruct": "Rank relevant evidence"}
    model = "qwen3.7-text-rerank"
    rows = [{"index": 0, "relevance_score": 0.4}, {"index": 1, "relevance_score": 0.9}]
    monkeypatch.setattr(knowledge_base.settings, "rerank_base_url", native_url if native else compatible_base)
    monkeypatch.setattr(knowledge_base.settings, "rerank_api_key", "test-key")
    monkeypatch.setattr(knowledge_base.settings, "qwen_retrieval_instruction", parameters["instruct"])

    def respond(request):
        assert request.headers["Authorization"] == "Bearer test-key"
        if native:
            assert str(request.url) == native_url
            assert json.loads(request.content) == {"model": model, "input": input_fields, "parameters": parameters}
            return httpx.Response(200, json={"output": {"results": rows}})
        assert str(request.url) == f"{compatible_base}/reranks"
        assert json.loads(request.content) == {"model": model, **input_fields, **parameters}
        return httpx.Response(200, json={"results": rows})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(knowledge_base.httpx, "AsyncClient", lambda **kwargs: client)
    ranked = await knowledge_base._qwen_rerank(
        "recovery",
        [{"title": "First"}, {"title": "Second"}],
        KnowledgeBaseConfig(rerank_model=model),
        limit=2,
    )
    assert [item["title"] for item in ranked] == ["Second", "First"]
    assert all(item["retrieval"]["rerank_mode"] == "qwen_api" for item in ranked)


@pytest.mark.asyncio
async def test_threshold_before_top_k_and_filtered_neighbors(repo_database, monkeypatch):
    db, repo = repo_database
    source_id = uuid.uuid4()
    hits = [
        Document(repo_id=repo.id, source_id=source_id, source_type="issue", title="Recovery", content=body,
                 meta={"parent_id": "same", "version": version, "child_index": idx, "state": state})
        for idx, version, state, body in [
            (0, "v2", "closed", "Allowed neighbor"),
            (1, "v2", "closed", "Hit"),
            (2, "v2", "open", "Wrong status"),
            (2, "v1", "closed", "Old version"),
        ]
    ]
    db.add_all(hits)
    db.commit()
    def candidates(*args, **kwargs):
        kwargs["pipeline_trace"]["stages"] = []
        return [
            {"id": str(doc.id), "source_type": doc.source_type, "source_id": str(doc.source_id),
             "title": doc.title, "metadata": doc.meta, "_raw_content": doc.content, "score": .9}
            for doc in hits[:2]
        ]

    async def rerank(query, items, config, limit):
        assert limit == len(items) == 2
        return [{**items[1], "score": .95}, {**items[0], "score": .2}]

    monkeypatch.setattr("app.rag.knowledge_base.search_similar_documents", candidates)
    monkeypatch.setattr("app.rag.knowledge_base._qwen_rerank", rerank)
    docs, trace, _ = await retrieve_knowledge(db, repo.id, "recovery", top_k=5, retrieval_method="fulltext",
                                             score_threshold=.8, metadata_filters={"state": "closed"})
    assert len(docs) == 1 and docs[0]["id"] == str(hits[1].id)
    assert docs[0]["snippet"] == "Allowed neighbor\n\nHit"
    assert [x["name"] for x in trace["pipeline"]["stages"]] == ["rerank", "score_threshold", "top_k", "parent_expansion"]


@pytest.mark.asyncio
async def test_single_rag_scores_recall_before_generation_and_sends_identical_contexts(repo_database, monkeypatch):
    db, repo = repo_database
    wanted, missing = uuid.uuid4(), uuid.uuid4()
    first = Document(repo_id=repo.id, source_id=wanted, source_type="issue", title="Recovery", content="Anchor")
    db.add(first)
    db.commit()
    calls = []
    expected = [str(first.id), str(wanted), str(missing)]
    case = ragas_runner.RagEvalCase("How do we recover?", "hidden reference", expected, "issue")

    async def retrieve(db, rid, query, **kw):
        calls.append("retrieve")
        assert query == case.question and kw["source_types"] == ["issue"]
        return [
            {"id": str(first.id), "source_id": str(wanted), "source_type": "issue",
             "title": "Recovery", "snippet": "Anchor and expanded neighbor", "score": .93},
            {"id": str(uuid.uuid4()), "source_id": str(wanted), "source_type": "issue",
             "title": "Recovery", "snippet": "Same source", "score": .91},
        ], {}, 0

    source_recall = ragas_runner._source_recall

    def recall(*args):
        calls.append("recall")
        return source_recall(*args)

    async def answer(question, contexts):
        calls.append("answer")
        assert "expanded neighbor" in contexts[0]
        assert "hidden reference" not in "\n".join(contexts)
        answer.contexts = contexts
        return "Follow recovery steps."

    class Judge:
        version = "test"
        judge_model = "test"
        async def score(self, **inputs):
            calls.append("judge")
            assert inputs["metric_names"] == {"faithfulness"}
            assert inputs["retrieved_contexts"] is answer.contexts
            assert inputs["reference"] == ""
            return {"faithfulness": .75}, {}

    monkeypatch.setattr(ragas_runner, "retrieve_knowledge", retrieve)
    monkeypatch.setattr(ragas_runner, "_source_recall", recall)
    monkeypatch.setattr(ragas_runner, "generate_rag_answer", answer)
    report = await ragas_runner.run_rag_quality_eval(db, str(repo.id), cases=[case], scorer=Judge(), run_judge=True)
    assert calls == ["retrieve", "recall", "answer", "judge"]
    assert report["cases"][0]["recall_at_k"] == .5
    assert report["summary_metrics"] == {"retrieval_recall_at_k": .5, "faithfulness": .75}
    assert report["quality_status"] == "failed"


@pytest.mark.parametrize(
    ("recall_scores", "faithfulness", "quality"),
    [
        ([0.8], 0.8, "passed"),
        ([0.7], 0.8, "failed"),
        ([0.8], 0.7, "failed"),
        ([0.7001], 0.7001, "passed"),
        ([0.0, 1.0, 1.0, 1.0], 0.8, "passed"),
        ([None], 0.8, "incomplete"),
    ],
)
def test_single_rag_quality_requires_both_averages_above_threshold(recall_scores, faithfulness, quality):
    rows = [
        {"recall_at_k": recall, "ragas": {"faithfulness": faithfulness},
         "retrieved_contexts": ["Evidence"], "response": "Answer"}
        for recall in recall_scores
    ]
    report = ragas_runner._single_rag_report(
        rows, repo_id=uuid.uuid4(), limit=5, evaluation_set=None, judge_requested=True, scorer=object()
    )
    assert report["evaluation_complete"] is True
    assert report["quality_status"] == quality
    assert report["passed"] == (quality == "passed")


@pytest.mark.asyncio
async def test_empty_positive_case_scores_zero_recall_but_no_faithfulness(repo_database, monkeypatch):
    db, repo = repo_database
    async def empty(*args, **kwargs):
        return [], {}, 0
    monkeypatch.setattr(ragas_runner, "retrieve_knowledge", empty)
    case = ragas_runner.RagEvalCase("Where is recovery documented?", "", [str(uuid.uuid4())])
    report = await ragas_runner.run_rag_quality_eval(db, str(repo.id), cases=[case], run_judge=True, scorer=object())
    row = report["cases"][0]
    assert row["recall_at_k"] == 0
    assert row["ragas"] == {}
    assert row["ragas_skipped_reason"] == "no_retrieved_contexts"


@pytest.mark.asyncio
async def test_prefetch_reuses_original_query_between_context_budget_and_final_assembly(repo_database, monkeypatch):
    from app.api.routes.chat import _prepare_turn_evidence
    from app.memory.chat_memory import ContextAssembler, ProgressiveContextManager

    db, repo = repo_database
    conversation = Conversation(repo_id=repo.id, title="test")
    db.add(conversation)
    db.commit()
    query = "How should I retry?"
    calls = []

    async def retrieve(_db, repo_id, original, *, top_k):
        calls.append((repo_id, original, top_k))
        return [{"source_type": "issue", "source_id": str(uuid.uuid4()),
                 "title": "Retry instructions", "snippet": "Use an idempotency key."}], {}, 0

    monkeypatch.setattr("app.memory.chat_memory.retrieve_knowledge", retrieve)
    prepared = await _prepare_turn_evidence(db, repo, conversation, query)
    await ProgressiveContextManager(db, evidence_search=prepared).ensure_headroom(repo, conversation, query)
    assembled = ContextAssembler(db, evidence_search=prepared).assemble(repo, conversation, query)
    assert calls == [(repo.id, query, 8)]
    assert assembled.evidence[0]["snippet"] == "Use an idempotency key."
