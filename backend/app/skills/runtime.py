"""Task material handoff and audience-specific Skill loading."""
from typing import Any

from app.skills.registry import SkillActivation, SkillRegistry, get_skill_registry


SKILL_CONTEXT_FIELDS = {
    "active_skills", "registered_skills", "skill_instructions", "skill_runtime",
    "skill_trace_by_tool", "skill_description_by_tool", "requested_skill", "skill_name",
    "skill_entrypoint",
    "tools",
}


def task_context(context: dict[str, Any]) -> dict[str, Any]:
    # Private runtime entries include callbacks and stores. Workers receive only task data.
    return {key: value for key, value in context.items() if not key.startswith("_") and key not in SKILL_CONTEXT_FIELDS}


def professional_context(entrypoint: str, context: dict[str, Any]) -> dict[str, Any]:
    activation = get_skill_registry().load_for_entrypoint(entrypoint)
    return {
        **task_context(context),
        "skill_instructions": activation.prompt_block(),
        "skill_runtime": {**activation.trace_metadata(), "instructions_loaded": True},
    }


async def load_skill_tool(args: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    registry = context.get("_skill_registry")
    registry = registry if isinstance(registry, SkillRegistry) else get_skill_registry()
    activation = registry.load(str(args.get("name") or ""))
    active = context.setdefault("active_skills", [])
    previous = next((item for item in active if item.get("skill_name") == activation.skill_name), None)
    if previous is None:
        active.append(activation.model_dump(mode="json"))
    # A request reuses its first loaded version, including an explicit activation.
    payload = previous or activation.model_dump(mode="json")
    loaded = SkillActivation.model_validate(payload)
    return {
        "route": "skill_loaded", "answer": loaded.prompt_block(),
        "tool_calls": [{"tool_name": "skills.load", "arguments": args, "status": "success"}],
        "citations": [],
        "agent_events": [{"type": "skill_loaded", **loaded.trace_metadata(),
                          "instructions_loaded": True,
                          "resources": [{k: v for k, v in r.items() if k != "content"} for r in loaded.resources]}],
    }
