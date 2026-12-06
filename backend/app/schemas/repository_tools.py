from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class QueryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str | None = Field(default=None, description="可选关键词；不需要自动日期解析，依据返回时间和摘要判断候选")
    limit: int = Field(default=20, ge=1, le=50)
    offset: int = Field(default=0, ge=0)


class PRArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pr_id: str | None = Field(default=None, description="查询工具返回的PR数据库UUID；不是PR数字编号")
    pr_number: int | None = Field(default=None, ge=1, description="用户指定的PR编号，如25")
    message: str | None = None
    evidence_refs: list[str] = Field(default_factory=list, description="本会话已取得工具结果的full_output.id；可选")


class IssueArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    issue_id: str | None = Field(default=None, description="Issue数据库UUID")
    issue_number: int | None = Field(default=None, ge=1, description="Issue数字编号")
    message: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)


class RunArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str | None = Field(default=None, description="CI运行的数据库UUID")
    run_number: int | None = Field(default=None, ge=1, description="GitHub运行ID")
    message: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)


class PRDetailArgs(PRArgs):
    refresh: bool = Field(default=False, description="本轮已取得详情时默认复用；确需重新读取当前数据库状态时设为true")


class IssueDetailArgs(IssueArgs):
    refresh: bool = Field(default=False, description="确需刷新本轮已取得的详情时设为true")


class RunDetailArgs(RunArgs):
    refresh: bool = Field(default=False, description="确需刷新本轮已取得的详情时设为true")


class RunListArgs(QueryArgs):
    pr_id: str | None = None
    pr_number: int | None = Field(default=None, ge=1)
    conclusion: str | None = Field(default=None, description="只有明确要求查失败运行时传failure，否则不限制结果")


class WorkflowArgs(PRArgs):
    issue_id: str | None = None
    issue_number: int | None = Field(default=None, ge=1)
    run_id: str | None = None
    run_number: int | None = Field(default=None, ge=1)


class DraftArgs(PRArgs):
    issue_id: str | None = None
    issue_number: int | None = Field(default=None, ge=1)
    action: Literal["comment", "create_issue", "close_issue", "send_report", "write_back"] | None = None
    draft_text: str | None = Field(default=None, description="根据已经取得的分析撰写的草稿正文；不直接发送")


class RagMetadataFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str | None = None
    state: str | None = None
    path: str | None = None
    module: str | None = None
    branch: str | None = None
    author: str | None = None
    conclusion: str | None = None
    number: int | None = Field(default=None, ge=1)
    start_date: date | None = None
    end_date: date | None = None


class RagSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=4000, description="针对缺失证据组织的查询，可改写用户原问题")
    source_types: list[Literal["issue", "pull_request", "workflow_run", "project_doc", "knowledge_file", "memory_note"]] = Field(default_factory=list)
    metadata_filters: RagMetadataFilters = Field(default_factory=RagMetadataFilters)
    top_k: int = Field(default=5, ge=1, le=10)
    message: str | None = Field(default=None, exclude=True)


class ReadPageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    offset: int = Field(default=0, ge=0)
    max_chars: int = Field(default=1000, ge=1, le=4000)


class ReadDocumentArgs(ReadPageArgs):
    document_id: UUID


class ReadConversationMemoryArgs(ReadPageArgs):
    field: Literal["summary", "facts", "decisions", "open_questions", "tasks", "user_preferences", "repo_context", "citations"] | None = None


TOOL_SCHEMAS = {
    "repopilot_read_document": ReadDocumentArgs,
    "repopilot_read_conversation_memory": ReadConversationMemoryArgs,
    "repo.list_pull_requests": QueryArgs, "repo.list_issues": QueryArgs, "repo.list_workflow_runs": RunListArgs,
    "repo.get_pull_request": PRDetailArgs, "repo.get_issue": IssueDetailArgs, "repo.get_workflow_run": RunDetailArgs,
    "pr_review_agent.analyze_pr": PRArgs, "issue_agent.analyze_issue": IssueArgs,
    "ci_debug_agent.analyze_workflow_run": RunArgs, "workflow.run_engineering_review": WorkflowArgs,
    "safety_agent.classify_action_risk": DraftArgs,
    "rag.search_similar_documents": RagSearchArgs,
}
