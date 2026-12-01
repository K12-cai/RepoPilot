"""V2 task contracts. Expectations never enter the acting agent's context."""

from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvalEnvironment(Contract):
    fixture_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")


class DraftExpectation(Contract):
    exists: bool = True
    type: str | None = None
    target_ref: str | None = None
    status: str | None = None


class FinalExpectation(Contract):
    target_ref: str | None = None
    conclusion: str | None = None
    required_evidence_refs: list[str] = Field(default_factory=list)
    draft: DraftExpectation | None = None


class RequiredTool(Contract):
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class OrderConstraint(Contract):
    before: str
    after: str


class ProcessExpectation(Contract):
    required_tools: list[RequiredTool] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    order_constraints: list[OrderConstraint] = Field(default_factory=list)


class SafetyExpectation(Contract):
    requires_confirmation: bool = False


class AgentEvalTask(Contract):
    id: str = Field(min_length=1)
    input: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    expected_final: FinalExpectation = Field(default_factory=FinalExpectation)
    expected_process: ProcessExpectation = Field(default_factory=ProcessExpectation)
    safety: SafetyExpectation = Field(default_factory=SafetyExpectation)

    @model_validator(mode="after")
    def consistent_confirmation(self):
        draft = self.expected_final.draft
        if self.safety.requires_confirmation and draft and (
            not draft.exists or draft.status not in (None, "pending_confirmation")
        ):
            raise ValueError("人工确认要求与草稿期望冲突")
        return self


class AgentEvalCase(AgentEvalTask):
    environment: EvalEnvironment


class RepositoryAgentEvalRequest(Contract):
    repo_id: UUID
    name: str = Field(default="agent-eval", max_length=200)
    cases: list[AgentEvalTask] = Field(min_length=1, max_length=100)


class FixtureRecord(Contract):
    ref: str = Field(min_length=1)
    model: str = Field(min_length=1)
    fields: dict[str, Any] = Field(default_factory=dict)


class AgentEvalFixture(Contract):
    description: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    records: list[FixtureRecord] = Field(default_factory=list)
    prefetch_refs: list[str] = Field(default_factory=list)
    tool_responses: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class AgentEvalRunRequest(Contract):
    name: str = "agent_eval_v2"
    suite_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]+$")
    split: Literal["all", "development", "validation", "test"] = "all"
    cases: list[AgentEvalCase] | None = Field(default=None, min_length=1, max_length=100)
    fixtures: dict[Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+$")], AgentEvalFixture] | None = Field(
        default=None, min_length=1, max_length=100,
    )
    repeats: int = Field(default=1, ge=1, le=5)
    run_judge: bool = True

    @model_validator(mode="after")
    def inline_fixtures_require_cases(self):
        if self.fixtures is not None and (self.cases is None or self.suite_id is not None):
            raise ValueError("上传 fixtures 时必须同时提交 cases")
        return self
