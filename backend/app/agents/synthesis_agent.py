from __future__ import annotations

import re
from typing import Any

from app.schemas.workflow import WorkflowObservation, WorkflowSpec, WorkflowTaskResult, WorkflowSynthesisOutput
from app.agents.base import BaseAgent
from app.services.llm.client import LLMClient
from app.services.llm.prompts import WORKFLOW_SYNTHESIS_PROMPT


class SynthesisAgent(BaseAgent):
    name = "synthesis_agent"
    description = "将多 Agent 工作流综合成一份工程决策备忘录。"
    available_tools = ["synthesize_workflow_report"]

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    async def run(self, input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        spec = WorkflowSpec.model_validate(input_data["spec"])
        results = [WorkflowTaskResult.model_validate(item) for item in input_data.get("task_results") or []]
        observation = WorkflowObservation.model_validate(input_data["observation"])
        constraints = self._decision_constraints(spec, results, observation)
        evidence: dict[str, Any] = {}
        for result in results:
            evidence[f"task:{result.task_id}"] = {
                "kind": "analysis_result", "summary": result.summary, "status": result.status,
                "output": result.output, "confidence": result.confidence,
            }
            for index, citation in enumerate(result.citations):
                evidence[f"citation:{result.task_id}:{index}"] = citation
        schema = WorkflowSynthesisOutput.model_json_schema()
        schema["$defs"]["WorkflowSynthesisPoint"]["properties"]["evidence_ids"]["items"]["enum"] = list(evidence)
        payload = {
            "goal": spec.goal, "spec": spec.model_dump(mode="json"),
            "decision_constraints": constraints,
            "task_results": [result.model_dump(mode="json") for result in results],
            "observation": observation.model_dump(mode="json"), "evidence": evidence,
            "output_schema": schema,
        }
        try:
            output = await self.llm.chat_json(WORKFLOW_SYNTHESIS_PROMPT, payload)
            content = WorkflowSynthesisOutput.model_validate(output)
            if content.decision_code != constraints["code"]:
                raise ValueError("model changed the fixed decision")
            for point in [*content.explanation, *content.next_steps]:
                if not point.evidence_ids or any(key not in evidence for key in point.evidence_ids):
                    raise ValueError("unknown or missing evidence reference")
            if constraints["code"] != "proceed":
                text = " ".join([*(point.text for point in content.explanation),
                                  *(point.text for point in content.next_steps), *content.uncertainties])
                if re.search(r"(?<!不)建议(?:直接)?(?:合并|合入)|可以(?:直接)?(?:合并|合入)|允许(?:合并|合入)", text):
                    raise ValueError("model text conflicts with the decision boundary")
            answer = self._render_model(spec, results, observation, content, constraints)
            return {"answer": answer, "synthesis_source": "model", "synthesis_diagnostics": []}
        except Exception as exc:
            return {
                "answer": self._build_answer(spec, results, observation),
                "synthesis_source": "rule_fallback",
                "synthesis_diagnostics": [f"model synthesis unavailable or invalid: {type(exc).__name__}"],
            }

    def _decision_constraints(self, spec: WorkflowSpec, results: list[WorkflowTaskResult],
                              observation: WorkflowObservation) -> dict[str, Any]:
        blockers = [item for item in observation.findings if item.severity == "blocker"]
        warnings = [item for item in observation.findings if item.severity == "warning"]
        if any(item.finding_type != "human_confirmation_required" for item in blockers):
            code = "blocked"
            text = self._decision(blockers, warnings, results)
        elif any(item.finding_type == "human_confirmation_required" for item in blockers) or spec.requires_human_confirmation:
            code, text = "needs_confirmation", "只生成草稿，等待人工确认后再执行外部写操作。"
        elif any(result.status != "success" for result in results if next(
            (task.critical for task in spec.tasks if task.id == result.task_id), False
        )):
            code, text = "needs_information", "关键检查未完成，证据补齐前不能给出放行结论。"
        elif spec.intent == "merge_readiness" and any(
            self._by_type(results, kind) is None for kind in ("pr_review", "ci_debug")
        ):
            code, text = "needs_information", "PR或当前CI检查缺失，需要补充材料后再判断合并就绪度。"
        elif any(item.finding_type in {"evidence_gap", "task_skipped", "low_confidence"} for item in warnings):
            code, text = "needs_information", "当前检查存在证据或覆盖缺口，请先补充信息再决定是否推进。"
        elif (pr_result := self._by_type(results, "pr_review")) and str(
            pr_result.output.get("merge_recommendation") or ""
        ) in {"暂缓", "拒绝", "修改后合入", "修复后合入"}:
            code, text = "blocked", f"按 PR Agent 建议处理：{pr_result.output['merge_recommendation']}。"
        else:
            code, text = "proceed", self._decision(blockers, warnings, results)
        return {"code": code, "text": text,
                "blockers": [item.model_dump(mode="json") for item in blockers],
                "warnings": [item.model_dump(mode="json") for item in warnings]}

    def _render_model(self, spec: WorkflowSpec, results: list[WorkflowTaskResult], observation: WorkflowObservation,
                      content: WorkflowSynthesisOutput, constraints: dict[str, Any]) -> str:
        lines = ["## 多 Agent 协作结论", "", f"目标：{spec.goal}", f"总体判断：{constraints['text']}",
                 "", "## 证据分析"]
        for point in content.explanation:
            lines.append(f"- {point.text} [来源：{', '.join(point.evidence_ids)}]")
        lines.extend(["", "## 阻塞与检查缺口"])
        lines.extend(f"- {finding.severity}: {finding.message} {finding.recommendation}" for finding in observation.findings)
        if not observation.findings:
            lines.append("- 规则检查未发现明确跨任务阻塞；这不等于已证明所有工程事实。")
        if content.uncertainties:
            lines.extend(["", "## 待确认"])
            lines.extend(f"- {item}" for item in content.uncertainties)
        lines.extend(["", "## 下一步"])
        lines.extend(f"- {point.text} [来源：{', '.join(point.evidence_ids)}]" for point in content.next_steps)
        lines.extend(["", "## 来源索引"])
        for result in results:
            lines.append(f"- task:{result.task_id}: {result.agent_name} [{result.status}] {result.summary}")
            for index, citation in enumerate(result.citations):
                lines.append(f"- citation:{result.task_id}:{index}: {citation.get('title') or citation.get('id') or citation}")
        return "\n".join(lines)

    def _build_answer(self, spec: WorkflowSpec, results: list[WorkflowTaskResult], observation: WorkflowObservation) -> str:
        blockers = [item for item in observation.findings if item.severity == "blocker"]
        warnings = [item for item in observation.findings if item.severity == "warning"]
        decision = self._decision_constraints(spec, results, observation)["text"]

        lines = [
            "## 多 Agent 协作结论",
            "",
            f"目标：{spec.goal}",
            f"总体判断：{decision}",
            f"Observer 置信度：{observation.overall_confidence:.2f}",
            "",
            "## 协作任务图",
        ]
        for task in spec.tasks:
            deps = f"，依赖：{', '.join(task.dependencies)}" if task.dependencies else ""
            lines.append(f"- {task.id}: {task.agent_name} 负责 {task.objective}{deps}")

        lines.extend(["", "## Agent 输出摘要"])
        for result in results:
            lines.append(f"- {result.agent_name} [{result.status}]: {result.summary or '无摘要。'}")

        lines.extend(["", "## Observer 检查"])
        if observation.findings:
            for finding in observation.findings:
                lines.append(f"- {finding.severity.upper()}: {finding.message} 建议：{finding.recommendation}")
        else:
            lines.append("- 未发现跨 Agent 结论冲突。")

        lines.extend(["", "## 决策依据与待确认项"])
        lines.extend(f"- {item}" for item in self._decision_basis(results, observation))

        next_steps = self._next_steps(blockers, warnings, results)
        lines.extend(["", "## 下一步"])
        lines.extend(f"- {item}" for item in next_steps)
        return "\n".join(lines).strip()

    def _decision(
        self,
        blockers: list[Any],
        warnings: list[Any],
        results: list[WorkflowTaskResult],
    ) -> str:
        if blockers:
            if any(item.finding_type in {"ci_merge_gate", "cross_agent_conflict"} for item in blockers):
                return "暂缓合并或发布，先处理 CI/跨 Agent 冲突。"
            if any(item.finding_type == "human_confirmation_required" for item in blockers):
                return "只生成草稿，等待人工确认后再执行外部写操作。"
            return "存在阻塞项，当前不建议直接推进。"
        pr_result = self._by_type(results, "pr_review")
        if pr_result and pr_result.output.get("merge_recommendation"):
            return f"按 PR Agent 建议推进：{pr_result.output.get('merge_recommendation')}。"
        if warnings:
            return "可以继续推进，但需要补齐 Observer 标出的证据或团队信息。"
        return "可以继续推进，未发现明显跨域阻塞。"

    def _next_steps(
        self,
        blockers: list[Any],
        warnings: list[Any],
        results: list[WorkflowTaskResult],
    ) -> list[str]:
        steps: list[str] = []
        ci_result = self._by_type(results, "ci_debug")
        pr_result = self._by_type(results, "pr_review")
        issue_result = self._by_type(results, "issue_analysis")

        if ci_result and ci_result.output.get("is_merge_blocking"):
            debug_steps = [str(item) for item in ci_result.output.get("debug_steps") or [] if str(item).strip()]
            steps.extend(debug_steps[:3] or ["先定位并修复最新失败 CI。"])
        if pr_result:
            blocking = [str(item) for item in pr_result.output.get("blocking_issues") or [] if str(item).strip()]
            tests = [str(item) for item in pr_result.output.get("test_suggestions") or [] if str(item).strip()]
            steps.extend(blocking[:2])
            steps.extend(tests[:2])
        if issue_result:
            actions = [str(item) for item in issue_result.output.get("checklist") or issue_result.output.get("action_items") or [] if str(item).strip()]
            steps.extend(actions[:2])
        for finding in [*blockers, *warnings]:
            if finding.recommendation:
                steps.append(str(finding.recommendation))
        if not steps:
            steps.append("把本次 workflow 结论回填到 PR/Issue 描述或团队同步中。")
        return list(dict.fromkeys(steps))[:6]

    def _decision_basis(self, results: list[WorkflowTaskResult], observation: WorkflowObservation) -> list[str]:
        basis: list[str] = []
        for result in results:
            confidence = f"，置信度 {result.confidence:.2f}" if result.confidence is not None else ""
            evidence = f"，证据 {result.evidence_count} 条" if result.evidence_count else ""
            basis.append(f"{result.agent_name}：{result.summary or '无摘要'}{evidence}{confidence}。")
        if observation.findings:
            for finding in observation.findings:
                basis.append(f"待确认：{finding.message} 处理建议：{finding.recommendation}")
        else:
            basis.append("待确认：最终合入、评论或外部发送仍需要人工按团队流程确认。")
        return basis[:8]

    def _by_type(self, results: list[WorkflowTaskResult], task_type: str) -> WorkflowTaskResult | None:
        return next((item for item in results if item.task_type == task_type and item.status == "success"), None)
