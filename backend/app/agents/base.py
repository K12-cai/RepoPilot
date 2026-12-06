from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    name: str
    description: str
    available_tools: list[str]
    skill_entrypoint: str | None = None

    def prepare_context(self, context: dict[str, Any]) -> dict[str, Any]:
        from app.skills.runtime import professional_context, task_context
        return professional_context(self.skill_entrypoint, context) if self.skill_entrypoint else task_context(context)

    def with_skill_runtime(self, output: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        runtime = context.get("skill_runtime")
        return {**output, "_skill_runtime": {**runtime, "validation": "analysis_executed"}} if runtime else output

    def with_rule_fallback(self, output: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        return self.with_skill_runtime({
            **output,
            "analysis_source": "rule_fallback",
            "degraded": True,
            "analysis_notice": "本次仅完成规则检查，以下结果为规则提示，深入分析尚未完成。",
        }, context)

    @abstractmethod
    async def run(self, input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def validate_output(self, output: dict[str, Any]) -> dict[str, Any]:
        return output

    def handle_error(self, error: Exception, context: dict[str, Any]) -> dict[str, Any]:
        return {
            "error": str(error),
            "agent": self.name,
            "context": {"repo_id": str(context.get("repo_id")) if context.get("repo_id") else None},
        }
