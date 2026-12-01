"""Bounded candidate text edits, never executable code or arbitrary file writes."""
from typing import Literal

from pydantic import Field, model_validator

from app.schemas.agent_evals import Contract


class SkillEdit(Contract):
    path: str = Field(min_length=1)
    before: str = Field(min_length=1, max_length=24000)
    after: str = Field(max_length=24000)


class SkillEvidence(Contract):
    case_id: str
    evidence_ref: str


class SkillProposal(Contract):
    decision: Literal["candidate", "no_change"]
    skill_name: str | None = None
    diagnosis: str = Field(min_length=1, max_length=5000)
    expected_effect: str = Field(default="", max_length=3000)
    evidence: list[SkillEvidence] = Field(default_factory=list, max_length=12)
    edits: list[SkillEdit] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def candidate_needs_patch(self):
        if self.decision == "candidate" and (not self.skill_name or not self.edits or not self.evidence):
            raise ValueError("候选必须指定一份Skill、具体修改与失败轨迹依据")
        if self.decision == "no_change" and self.edits:
            raise ValueError("no_change不能包含修改")
        return self
