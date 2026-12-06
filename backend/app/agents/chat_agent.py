import json
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings
from app.agents.base import BaseAgent
from app.memory.context_compression import (
    ContextBudgetError,
    calculate_context_pressure,
    clip_to_token_budget,
    default_context_budget,
    estimate_tokens,
    is_context_overflow_error,
    prompt_cache_model_kwargs,
)
from app.skills import SkillRegistry, SkillRegistryError
from app.tooling.tool_outputs import READ_TOOL_OUTPUT
from app.schemas.repository_tools import TOOL_SCHEMAS
from app.schemas.skills import SkillLoadArgs
from app.skills.runtime import load_skill_tool
from app.tooling.repository_tools import merge_request
from app.services.chat_checkpoints import snapshot_context


ConversationTool = Callable[[dict[str, Any], dict[str, Any]], Awaitable[dict[str, Any]]]
RULE_FALLBACK_GUIDANCE = (
    "当工具结果的analysis_source为rule_fallback或degraded为true时，回答必须明确本次仅完成规则检查，"
    "把具体发现表述为规则提示，并说明用户所需的深入分析尚未完成。"
    "例如：规则检查提示鉴权改动缺少测试覆盖依据，具体逻辑风险仍需进一步审查。"
    "规则给出的根因、风险和建议均按初步线索处理；仅发生规则兜底时应据此说明局限并收尾。"
)
ToolErrorKind = Literal[
    "unknown_tool",
    "timeout",
    "rate_limited",
    "transient_network",
    "permission_denied",
    "data_not_found",
    "model_output_invalid",
    "tool_runtime_error",
]


class GenericToolArgs(BaseModel):
    model_config = ConfigDict(extra="allow")

    message: str | None = Field(default=None, description="原始用户消息")
    query: str | None = Field(default=None, description="搜索查询")
    keyword: str | None = Field(default=None, description="关键词过滤")
    limit: int | None = Field(default=None, description="结果数量上限")
    repo_id: str | None = Field(default=None, description="仓库 UUID")
    repo_full_name: str | None = Field(default=None, description="仓库完整名称")
    conversation_id: str | None = Field(default=None, description="会话 UUID")
    session_id: str | None = Field(default=None, description="会话片段 UUID")
    tool_output_id: str | None = Field(default=None, description="工具原文记录 UUID，来自 full_output.id")
    message_id: str | None = Field(default=None, description="需要精确读取的消息 UUID")
    before_message_id: str | None = Field(default=None, description="只读取该消息之前的记录")
    after_message_id: str | None = Field(default=None, description="只读取该消息之后的记录")
    offset: int | None = Field(default=None, description="从消息正文的字符偏移量开始读取")
    max_chars: int | None = Field(default=None, description="本次最多返回的正文字符数")
    include_transcript: bool | None = Field(default=None, description="读取封存会话时是否包含原始 transcript")
    route: str | None = Field(default=None, description="仓库路由或意图")
    path: str | None = Field(default=None, description="相对工作区的文件或目录路径")
    pattern: str | None = Field(default=None, description="文本或 glob 模式")
    start_line: int | None = Field(default=None, description="读取文件时从第几行开始，行号从 1 开始")
    line_count: int | None = Field(default=None, description="最多读取多少行")


class ConversationState(TypedDict, total=False):
    message: str
    context: dict[str, Any]
    tool_name_map: dict[str, str]
    observations: list[dict[str, Any]]
    tool_messages: list[dict[str, Any]]
    agent_events: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    stream_events: list[dict[str, Any]]
    route: str
    step: int
    final_answer: str
    stop_reason: str
    completion_status: str
    tool_call_counts: dict[str, int]
    evaluation_trace: dict[str, Any]
    model_usage: list[dict[str, Any]]
    prompt_diagnostics: list[dict[str, Any]]
    runtime_context_stats: dict[str, Any]
    context_overflow_recovery_attempted: bool
    effective_input_budget: int


class ChatAgent(BaseAgent):
    name = "chat_agent"
    description = "使用原生工具调用的对话 Agent。LLM 选择 LangChain 工具，记忆工具通过 MCP 执行。"
    available_tools = [
        "skills.load",
        "repo.list_pull_requests", "repo.get_pull_request", "repo.list_issues", "repo.get_issue",
        "repo.list_workflow_runs", "repo.get_workflow_run",
        "repopilot_search_evidence",
        "repopilot_get_thread_context",
        "repopilot_read_session_events",
        READ_TOOL_OUTPUT,
        "repopilot_read_conversation_memory",
        "repopilot_read_document",
        "workspace.list_files",
        "workspace.read_file",
        "workspace.search_code",
        "repo_health.generate_summary",
        "rag.search_similar_documents",
        "issue_agent.analyze_issue",
        "pr_review_agent.analyze_pr",
        "ci_debug_agent.analyze_workflow_run",
        "report_agent.generate_weekly_report",
        "safety_agent.classify_action_risk",
        "workflow.run_engineering_review",
    ]

    max_steps = 12
    max_repeated_tool_calls = 2
    tool_retry_attempts = 1

    def __init__(self, model: ChatOpenAI | None = None) -> None:
        self.model = model
        if self.model is None and settings.llm_api_key:
            model_kwargs = prompt_cache_model_kwargs()
            self.model = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                temperature=0,
                timeout=60,
                extra_body=model_kwargs.pop("extra_body", None),
                model_kwargs=model_kwargs,
            )

    async def run(self, input_data: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        final: dict[str, Any] | None = None
        async for event in self.run_stream(input_data, context):
            if event["event"] == "final":
                final = event["data"]
        return final or {
            "run_id": "",
            "route": "unknown",
            "tool_calls": [],
            "answer": "没有生成最终回答。",
            "citations": [],
        }

    async def run_stream(self, input_data: dict[str, Any], context: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        message = str(input_data.get("message") or "")
        runtime_context = dict(context)
        runtime_context["_request_message"] = message
        if context.get("_resume"):
            saved = await context["_checkpointer"].aget_tuple(self._checkpoint_config(context))
            if saved is not None:
                state = dict(saved.checkpoint["channel_values"])
                runtime_context.update(state.get("context") or {})
                raw_tools = dict(runtime_context["tools"])
                if isinstance(runtime_context.get("_skill_registry"), SkillRegistry):
                    raw_tools.setdefault("skills.load", load_skill_tool)
                runtime_context["tools"] = raw_tools
                tools = self._build_langchain_tools(raw_tools, runtime_context)
                async for event in self._run_graph_response(state, runtime_context, tools, resume=True):
                    yield event
                return
        try:
            active_skills = self._activate_skills(message, runtime_context)
        except SkillRegistryError as exc:
            answer = f"Skill 激活失败：{exc}"
            async for chunk in self._stream_answer(answer):
                yield chunk
            yield self._event(
                "final",
                {
                    "run_id": "",
                    "route": "skill_error",
                    "tool_calls": [],
                    "agent_events": [{"type": "skill_activation_error", "error": str(exc)}],
                    "answer": answer,
                    "citations": [],
                    "completion": {"status": "blocked", "reason": "skill_activation_error", "steps": 0, "tool_call_count": 0, "tool_error_count": 0},
                },
            )
            return
        runtime_context["active_skills"] = active_skills
        raw_tools: dict[str, ConversationTool] = dict(runtime_context["tools"])
        if isinstance(runtime_context.get("_skill_registry"), SkillRegistry):
            raw_tools.setdefault("skills.load", load_skill_tool)
        runtime_context["tools"] = raw_tools
        tools = self._build_langchain_tools(raw_tools, runtime_context)
        state: ConversationState = {
            "message": message,
            "context": runtime_context,
            "tools": tools,
            "tool_name_map": self._tool_name_map(raw_tools),
            "observations": [],
            "agent_events": [],
            "tool_calls": [],
            "citations": [],
            "pending_tool_calls": [],
            "stream_events": [],
            "route": "direct_answer",
            "step": 0,
            "final_answer": "",
            "stop_reason": "",
            "completion_status": "running",
            "tool_call_counts": {},
            "model_usage": [],
            "prompt_diagnostics": [],
            "runtime_context_stats": {},
            "context_overflow_recovery_attempted": False,
        }
        if context.get("evaluation_mode"):
            state["evaluation_trace"] = self._initial_evaluation_trace(message, context)
        self._append_agent_event(
            state,
            "agent_loop_start",
            {
                "mode": "langgraph_tool_calling_loop",
                "max_steps": self.max_steps,
                "available_tools": list(self._tool_name_map(raw_tools).values()),
            },
        )
        for skill in active_skills:
            activation_event = {
                key: value
                for key, value in skill.items()
                if key
                in {
                    "skill_name",
                    "skill_title",
                    "skill_version",
                    "entrypoint",
                    "tools",
                    "workflow_steps",
                    "output_contract",
                    "safety_level",
                    "activation_mode",
                    "activation_reason",
                    "instruction_digest",
                    "audience",
                }
            }
            activation_event["resources"] = [
                {key: value for key, value in resource.items() if key != "content"}
                for resource in skill.get("resources") or []
                if isinstance(resource, dict)
            ]
            self._append_agent_event(
                state,
                "skill_activated",
                activation_event,
            )
        prefetched_evidence = context.get("evidence") if isinstance(context.get("evidence"), list) else []
        pre_retrieval_enabled = "evidence" in context
        reasoning_retrieval_enabled = "rag.search_similar_documents" in raw_tools
        pre_retrieval_sources = [
            {
                "source_id": str(item.get("source_id") or item.get("id") or ""),
                "source_type": str(item.get("source_type") or "evidence"),
                "title": str(item.get("title") or "未命名证据"),
                "score": item.get("score") if isinstance(item.get("score"), (int, float)) else None,
            }
            for item in prefetched_evidence[:8]
            if isinstance(item, dict)
        ]
        self._append_agent_event(
            state,
            "rag_strategy",
            {
                "mode": "hybrid_rag" if pre_retrieval_enabled and reasoning_retrieval_enabled else "tool_calling",
                "pre_retrieval": {
                    "enabled": pre_retrieval_enabled,
                    "evidence_count": len(prefetched_evidence),
                    "query": message,
                    "sources": pre_retrieval_sources,
                },
                "reasoning_retrieval": {
                    "enabled": reasoning_retrieval_enabled,
                    "supports_query_rewrite": reasoning_retrieval_enabled,
                    "supports_multiple_searches": reasoning_retrieval_enabled,
                },
            },
        )

        memory_policy = self._memory_context_policy(message, context)
        if memory_policy:
            self._append_agent_event(state, "context_policy", memory_policy)
        if memory_policy and memory_policy.get("mode") == "direct_recent_history":
            state["final_answer"] = await self._direct_answer_from_recent_history(state)
            answer = str(state.get("final_answer") or "").strip()
            if not answer:
                answer = self._local_recent_history_answer(state)
            self._stop_loop(state, "recent_history_available", "completed")
            self._record_skill_usage(state)
            async for chunk in self._stream_answer(answer):
                yield chunk
            yield self._event(
                "final",
                {
                    "run_id": "",
                    "route": "direct_answer",
                    "tool_calls": [],
                    "agent_events": state.get("agent_events") or [],
                    "answer": answer,
                    "citations": [],
                    "completion": self._completion_summary(state),
                    **self._runtime_metadata(state),
                    **self._evaluation_result(state),
                },
            )
            return

        required_memory_tool = str((memory_policy or {}).get("tool") or "") or None
        if required_memory_tool and required_memory_tool in raw_tools:
            async for event in self._prefetch_memory_context(state, required_memory_tool):
                yield event
            state["final_answer"] = await self._final_from_observations(state)
            answer = str(state.get("final_answer") or "").strip()
            if not answer:
                answer = await self._fallback_answer(state)
            self._stop_loop(state, "required_memory_context_loaded", self._tool_completion_status(state))
            self._record_skill_usage(state)
            async for chunk in self._stream_answer(answer):
                yield chunk
            yield self._event(
                "final",
                {
                    "run_id": "",
                    "route": state.get("route") or required_memory_tool,
                    "tool_calls": state.get("tool_calls") or [],
                    "agent_events": state.get("agent_events") or [],
                    "answer": answer,
                    "citations": state.get("citations") or [],
                    "completion": self._completion_summary(state),
                    **self._runtime_metadata(state),
                    **self._evaluation_result(state),
                },
            )
            return

        if self._asks_project_overview(message):
            async for event in self._prefetch_project_context(state):
                yield event
            state["final_answer"] = await self._final_from_observations(state)
            answer = str(state.get("final_answer") or "").strip()
            if not answer:
                answer = await self._fallback_answer(state)
            self._stop_loop(state, "project_context_loaded", self._tool_completion_status(state))
            self._record_skill_usage(state)
            async for chunk in self._stream_answer(answer):
                yield chunk
            yield self._event(
                "final",
                {
                    "run_id": "",
                    "route": state.get("route") or "workspace_read_file",
                    "tool_calls": state.get("tool_calls") or [],
                    "agent_events": state.get("agent_events") or [],
                    "answer": answer,
                    "citations": state.get("citations") or [],
                    "completion": self._completion_summary(state),
                    **self._runtime_metadata(state),
                    **self._evaluation_result(state),
                },
            )
            return

        if self.model is None:
            answer = self._local_prefetched_evidence_answer(state) or (
                "当前没有取得足够证据。请先确认仓库已连接并完成同步；开放式对话还需要配置 LLM。"
            )
            evidence = (state.get("context") or {}).get("evidence")
            has_evidence = isinstance(evidence, list) and any(isinstance(item, dict) for item in evidence)
            self._stop_loop(
                state,
                "prefetched_evidence_available" if has_evidence else "llm_not_configured",
                "completed" if has_evidence else "blocked",
            )
            self._record_skill_usage(state)
            async for chunk in self._stream_answer(answer):
                yield chunk
            yield self._event(
                "final",
                {
                    "run_id": "",
                    "route": "prefetched_evidence" if has_evidence else "direct_answer",
                    "tool_calls": [],
                    "agent_events": state.get("agent_events") or [],
                    "answer": answer,
                    "citations": self._prefetched_evidence_citations(state),
                    "completion": self._completion_summary(state),
                    **self._runtime_metadata(state),
                    **self._evaluation_result(state),
                },
            )
            return

        async for event in self._run_graph_response(state, runtime_context, tools):
            yield event

    async def _run_graph_response(self, state, runtime_context, tools, *, resume=False):
        if not (resume and state.get("final_answer") and state.get("completion_status") != "running"):
            graph = self._build_agent_graph(
                self._tool_model(tools), runtime_context=runtime_context, tools=tools,
                checkpointer=runtime_context.get("_checkpointer"),
            )
            config = self._checkpoint_config(runtime_context)
            async for event in self._stream_agent_graph(graph, state, config=config, resume=resume):
                yield event
        state["context"] = runtime_context

        answer = str(state.get("final_answer") or "").strip()
        if not answer:
            answer = await self._fallback_answer(state)
        if state.get("completion_status") == "running":
            self._stop_loop(state, "fallback_answer_ready", self._tool_completion_status(state))
        self._record_skill_usage(state)
        async for chunk in self._stream_answer(answer):
            yield chunk
        yield self._event(
            "final",
            {
                "run_id": "",
                "route": state.get("route") or "direct_answer",
                "tool_calls": state.get("tool_calls") or [],
                "agent_events": state.get("agent_events") or [],
                "answer": answer,
                "citations": state.get("citations") or [],
                "completion": self._completion_summary(state),
                **self._runtime_metadata(state),
                **self._evaluation_result(state),
            },
        )

    def _checkpoint_config(self, context):
        config = {"recursion_limit": self.max_steps * 8 + 20}
        if context.get("_run_id"):
            config["configurable"] = {"thread_id": str(context["_run_id"])}
        return config

    def _build_agent_graph(self, tool_model: Any, *, runtime_context=None, tools=None, checkpointer=None):
        async def run_node(state, node):
            context = runtime_context if runtime_context is not None else {}
            context.update(state.get("context") or {})
            restore = context.get("_restore_tool_runtime")
            if restore:
                restore(context.get("repository_runtime") or {})
            result = await node({**state, "context": context, "tools": tools or {}})
            result["context"] = snapshot_context(result.get("context") or context)
            return result

        async def model_decision_node(state: ConversationState) -> dict[str, Any]:
            async def decide(current):
                return await self._graph_model_decision(current, tool_model)
            return await run_node(state, decide)

        async def tool_action_node(state):
            return await run_node(state, self._graph_tool_action)

        async def max_steps_node(state):
            return await run_node(state, self._graph_max_steps_stop)

        graph = StateGraph(ConversationState)
        graph.add_node("model_decision", model_decision_node)
        graph.add_node("tool_action", tool_action_node)
        graph.add_node("max_steps_stop", max_steps_node)
        graph.add_edge(START, "model_decision")
        graph.add_conditional_edges(
            "model_decision",
            self._route_after_model_decision,
            {"tools": "tool_action", "end": END},
        )
        graph.add_conditional_edges(
            "tool_action",
            self._route_after_tool_action,
            {"tools": "tool_action", "model": "model_decision", "limit": "max_steps_stop"},
        )
        graph.add_edge("max_steps_stop", END)
        return graph.compile(name="chat_agent_tool_calling_graph", checkpointer=checkpointer)

    async def _stream_agent_graph(self, graph: Any, state: ConversationState, *, config=None, resume=False) -> AsyncIterator[dict[str, Any]]:
        current_state = {key: value for key, value in state.items() if key != "tools"}
        current_state["context"] = snapshot_context(state.get("context") or {})
        config = config or {"recursion_limit": self.max_steps * 8 + 20}
        durability = {"durability": "sync"} if graph.checkpointer else {}
        async for graph_event in graph.astream(None if resume else current_state, config=config, stream_mode="debug", **durability):
            if not isinstance(graph_event, dict):
                continue
            payload = graph_event.get("payload") if isinstance(graph_event.get("payload"), dict) else {}
            node_name = str(payload.get("name") or "")
            if graph_event.get("type") == "task" and node_name == "tool_action":
                preview = self._preview_tool_use_event(payload.get("input"))
                if preview:
                    yield self._event("tool_use", preview)
                continue
            if graph_event.get("type") != "task_result":
                continue
            result = payload.get("result")
            if not isinstance(result, dict):
                continue
            for key, value in result.items():
                if key != "stream_events":
                    current_state[key] = value
                    state[key] = value
            for event in result.get("stream_events") or []:
                if isinstance(event, dict):
                    yield event

    async def _graph_model_decision(self, state: ConversationState, tool_model: Any) -> dict[str, Any]:
        next_state: ConversationState = dict(state)
        step = int(next_state.get("step") or 0) + 1
        next_state["step"] = step
        self._append_agent_event(next_state, "agent_step", {"step": step, "phase": "model_decision"})
        system_prompt = self._tool_calling_system_prompt()
        response, estimated_prompt_tokens = await self._invoke_budgeted(
            next_state, tool_model, system_prompt, "model_decision",
        )
        self._record_model_usage(
            next_state,
            response,
            phase="model_decision",
            estimated_prompt_tokens=estimated_prompt_tokens,
        )
        response_text = self._message_content(response).strip()
        raw_tool_calls = getattr(response, "tool_calls", None) or []
        tool_calls = [{**call, "id": call.get("id") or f"call_{uuid.uuid4().hex}"}
                      for call in raw_tool_calls if isinstance(call, dict)]
        stream_events: list[dict[str, Any]] = []
        if response_text and tool_calls:
            self._append_agent_event(next_state, "thought", {"content": response_text})
            stream_events.append(self._event("thought", {"content": response_text}))
        if not tool_calls:
            workflow = "workflow.run_engineering_review"
            needs_review = merge_request(next_state.get("message", "")) and not any(
                c.get("tool_name") == workflow and c.get("status") == "success" for c in next_state.get("tool_calls", []))
            safe = next((s for s, public in next_state.get("tool_name_map", {}).items() if public == workflow), None)
            if needs_review and safe:
                self._append_agent_event(next_state, "context_policy", {"mode": "required_tool", "tool": workflow,
                                        "reason": "merge_readiness_requires_engineering_review"})
                next_state["pending_tool_calls"] = [{"name": safe, "args": {"message": next_state["message"]},
                                                     "id": f"required_review_{step}"}]
            else:
                next_state["final_answer"] = ("尚未执行工程审查，不能给出合并判断。" if needs_review else response_text)
                next_state["pending_tool_calls"] = []
                self._stop_loop(next_state, "workflow_missing" if needs_review else "model_final_answer", "blocked" if needs_review else "completed")
        else:
            repeated = self._repeated_tool_call(tool_calls, next_state)
            if repeated:
                next_state["pending_tool_calls"] = []
                next_state["route"] = "tool_loop_guard"
                next_state["final_answer"] = (
                    "我停止了这轮 Agent Loop，因为模型连续请求相同工具和参数，"
                    "继续执行只会重复消耗预算。请根据已有工具结果调整问题，或让我换一种检索/分析路径。"
                )
                next_state["observations"] = [
                    *(next_state.get("observations") or []),
                    {
                        "tool_name": repeated["tool_name"],
                        "arguments": repeated["arguments"],
                        "observation": {
                            "route": "tool_loop_guard",
                            "answer_preview": "Detected repeated identical tool call and stopped the loop.",
                            "repeat_count": repeated["repeat_count"],
                            "fingerprint": repeated["fingerprint"],
                        },
                    },
                ]
                self._stop_loop(
                    next_state,
                    "repeated_tool_call",
                    "blocked",
                    {
                        "tool_name": repeated["tool_name"],
                        "arguments": repeated["arguments"],
                        "repeat_count": repeated["repeat_count"],
                    },
                )
                return self._graph_state_update(next_state, stream_events)
            next_state["pending_tool_calls"] = tool_calls
        if next_state.get("pending_tool_calls"):
            next_state["tool_messages"] = [*(next_state.get("tool_messages") or []), {
                "role": "assistant", "content": response_text,
                "tool_calls": next_state["pending_tool_calls"],
            }]
        return self._graph_state_update(next_state, stream_events)

    async def _graph_tool_action(self, state: ConversationState) -> dict[str, Any]:
        next_state: ConversationState = dict(state)
        pending = list(next_state.get("pending_tool_calls") or [])
        if not pending:
            return self._graph_state_update(next_state, [])
        # Older checkpoints have no native history. Pair their remaining calls;
        # previous observations remain available in the text context.
        if not next_state.get("tool_messages"):
            next_state["tool_messages"] = [{"role": "assistant", "content": "", "tool_calls": pending}]
        tool_call = pending[0]
        next_state["pending_tool_calls"] = pending[1:]
        public_action, action_input, observation, _tool_message, _tool_use_event, tool_result_event = await self._execute_tool_call(tool_call, next_state)
        next_state["tool_messages"] = [*next_state["tool_messages"], {
            "role": "tool", "tool_call_id": _tool_message.tool_call_id, "content": observation,
        }]
        stream_events = [
            self._event("tool_result", tool_result_event),
            self._event("action", {"tool_name": public_action, "arguments": action_input}),
            self._event("observation", {"tool_name": public_action, "content": observation}),
        ]
        return self._graph_state_update(next_state, stream_events)

    async def _graph_max_steps_stop(self, state: ConversationState) -> dict[str, Any]:
        next_state: ConversationState = dict(state)
        next_state["route"] = "tool_loop_budget_exhausted"
        next_state["final_answer"] = (
            "这轮 Agent Loop 已达到步骤预算上限。下面的结论只能基于已经完成的工具调用和观察结果，"
            "如果还需要继续，我会从当前证据继续缩小范围。"
        )
        self._stop_loop(next_state, "max_steps_exhausted", "budget_exhausted", {"max_steps": self.max_steps})
        return self._graph_state_update(next_state, [])

    def _route_after_model_decision(self, state: ConversationState) -> str:
        return "tools" if state.get("pending_tool_calls") else "end"

    def _route_after_tool_action(self, state: ConversationState) -> str:
        if state.get("pending_tool_calls"):
            return "tools"
        if int(state.get("step") or 0) >= self.max_steps and not str(state.get("final_answer") or "").strip():
            return "limit"
        return "model"

    def _graph_state_update(self, state: ConversationState, stream_events: list[dict[str, Any]]) -> dict[str, Any]:
        keys = [
            "observations",
            "tool_messages",
            "agent_events",
            "tool_calls",
            "citations",
            "pending_tool_calls",
            "route",
            "step",
            "final_answer",
            "stop_reason",
            "completion_status",
            "tool_call_counts",
            "evaluation_trace",
            "model_usage",
            "prompt_diagnostics",
            "runtime_context_stats",
            "context_overflow_recovery_attempted",
            "effective_input_budget",
            "context",
        ]
        update = {key: state[key] for key in keys if key in state}
        update["stream_events"] = stream_events
        return update

    def _stop_loop(
        self,
        state: ConversationState,
        reason: str,
        completion_status: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state["stop_reason"] = reason
        state["completion_status"] = completion_status
        return self._append_agent_event(
            state,
            "agent_loop_stop",
            {"reason": reason, "completion_status": completion_status, **(extra or {})},
        )

    def _repeated_tool_call(self, tool_calls: list[dict[str, Any]], state: ConversationState) -> dict[str, Any] | None:
        counts = dict(state.get("tool_call_counts") or {})
        for tool_call in tool_calls:
            safe_action, public_action, _tool_use_id, action_input = self._tool_call_parts(tool_call, state)
            fingerprint = self._tool_call_fingerprint(safe_action, action_input)
            repeat_count = counts.get(fingerprint, 0) + 1
            counts[fingerprint] = repeat_count
            if repeat_count > self.max_repeated_tool_calls:
                state["tool_call_counts"] = counts
                return {
                    "tool_name": public_action,
                    "arguments": action_input,
                    "fingerprint": fingerprint,
                    "repeat_count": repeat_count,
                }
        state["tool_call_counts"] = counts
        return None

    def _tool_call_fingerprint(self, safe_action: str, action_input: dict[str, Any]) -> str:
        return f"{safe_action}:{json.dumps(action_input, ensure_ascii=False, sort_keys=True, default=str)}"

    def _completion_summary(self, state: ConversationState) -> dict[str, Any]:
        tool_calls = [call for call in state.get("tool_calls") or [] if isinstance(call, dict)]
        error_calls = [call for call in tool_calls if call.get("status") == "error"]
        status = state.get("completion_status") or "completed"
        if status == "completed" and error_calls:
            status = "completed_with_tool_errors"
        return {
            "status": status,
            "reason": state.get("stop_reason") or "model_final_answer",
            "steps": int(state.get("step") or 0),
            "tool_call_count": len(tool_calls),
            "tool_error_count": len(error_calls),
        }

    def _tool_completion_status(self, state: ConversationState) -> str:
        calls = [call for call in state.get("tool_calls") or [] if isinstance(call, dict)]
        if calls and not any(call.get("status") == "success" for call in calls):
            return "blocked"
        return "completed"

    def _preview_tool_use_event(self, raw_state: Any) -> dict[str, Any] | None:
        if not isinstance(raw_state, dict):
            return None
        pending = raw_state.get("pending_tool_calls")
        if not isinstance(pending, list) or not pending or not isinstance(pending[0], dict):
            return None
        safe_action, public_action, tool_use_id, action_input = self._tool_call_parts(pending[0], raw_state)
        return {
            "type": "tool_use",
            "step": raw_state.get("step", 0),
            "id": tool_use_id,
            "tool_name": public_action,
            "arguments": action_input,
            **self._skill_event_metadata(public_action, raw_state),
        }

    async def _execute_tool_call_events(
        self,
        tool_call: dict[str, Any],
        state: ConversationState,
    ) -> AsyncIterator[dict[str, Any]]:
        safe_action, public_action, tool_use_id, action_input, tool_use_event = self._prepare_tool_call(tool_call, state)
        yield self._event("tool_use", tool_use_event)
        observation, _tool_message, tool_result_event = await self._complete_tool_call(
            safe_action,
            public_action,
            tool_use_id,
            action_input,
            state,
        )
        yield self._event("tool_result", tool_result_event)
        yield self._event("action", {"tool_name": public_action, "arguments": action_input})
        yield self._event("observation", {"tool_name": public_action, "content": observation})

    async def _execute_tool_call(
        self,
        tool_call: dict[str, Any],
        state: ConversationState,
    ) -> tuple[str, dict[str, Any], dict[str, Any], ToolMessage, dict[str, Any], dict[str, Any]]:
        safe_action, public_action, tool_use_id, action_input, tool_use_event = self._prepare_tool_call(tool_call, state)
        observation, tool_message, tool_result_event = await self._complete_tool_call(
            safe_action,
            public_action,
            tool_use_id,
            action_input,
            state,
        )
        return public_action, action_input, observation, tool_message, tool_use_event, tool_result_event

    def _prepare_tool_call(
        self,
        tool_call: dict[str, Any],
        state: ConversationState,
    ) -> tuple[str, str, str, dict[str, Any], dict[str, Any]]:
        safe_action, public_action, tool_use_id, action_input = self._tool_call_parts(tool_call, state)
        tool_use_event = self._append_agent_event(
            state,
            "tool_use",
            {"id": tool_use_id, "tool_name": public_action, "arguments": action_input, **self._skill_event_metadata(public_action, state)},
        )
        return safe_action, public_action, tool_use_id, action_input, tool_use_event

    def _tool_call_parts(
        self,
        tool_call: dict[str, Any],
        state: ConversationState | dict[str, Any],
    ) -> tuple[str, str, str, dict[str, Any]]:
        safe_action = str(tool_call.get("name") or "").strip()
        public_action = self._public_tool_name(safe_action, state)  # type: ignore[arg-type]
        tool_use_id = str(tool_call.get("id") or f"tool_use_{len(state.get('agent_events') or []) + 1}")
        raw_args = tool_call.get("args") if isinstance(tool_call, dict) else {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError:
                raw_args = {}
        action_input = self._normalize_action_input(public_action, raw_args if isinstance(raw_args, dict) else {}, state)  # type: ignore[arg-type]
        return safe_action, public_action, tool_use_id, action_input

    async def _complete_tool_call(
        self,
        safe_action: str,
        public_action: str,
        tool_use_id: str,
        action_input: dict[str, Any],
        state: ConversationState,
    ) -> tuple[dict[str, Any], ToolMessage, dict[str, Any]]:
        tools = state.get("tools") or {}
        if safe_action not in tools:
            error = f"未知工具：{public_action}。可用工具：{', '.join(state.get('tool_name_map', {}).values())}"
            error_kind: ToolErrorKind = "unknown_tool"
            observation = {
                "route": "tool_error",
                "answer": error,
                "citations": [],
                "tool_calls": [
                    {
                        "tool_name": public_action,
                        "arguments": action_input,
                        "status": "error",
                        "error": error,
                        "error_kind": error_kind,
                        "retryable": False,
                        "attempts": 1,
                        "tool_use_id": tool_use_id,
                    }
                ],
                "error_kind": error_kind,
                "retryable": False,
            }
        else:
            observation = await self._invoke_tool_with_recovery(
                tools[safe_action],
                public_action,
                tool_use_id,
                action_input,
                state,
            )

        if not observation.get("tool_calls"):
            observation["tool_calls"] = [
                {
                    "tool_name": public_action,
                    "arguments": action_input,
                    "status": "success",
                    "tool_use_id": tool_use_id,
                    **self._skill_event_metadata(public_action, state),
                }
            ]
        for call in observation.get("tool_calls", []):
            if isinstance(call, dict):
                call.setdefault("tool_use_id", tool_use_id)
                if observation.get("attempts") is not None:
                    call.setdefault("attempts", observation.get("attempts"))
                if observation.get("error_kind") is not None:
                    call.setdefault("error_kind", observation.get("error_kind"))
                if observation.get("retryable") is not None:
                    call.setdefault("retryable", observation.get("retryable"))
                call.update(self._skill_event_metadata(str(call.get("tool_name") or public_action), state))
        analysis = observation.get("analysis")
        runtime = analysis.get("_skill_runtime") if isinstance(analysis, dict) else None
        if isinstance(runtime, dict):
            for call in observation.get("tool_calls", []):
                if isinstance(call, dict):
                    call.update(runtime)
            self._append_agent_event(state, "agent_skill_executed", dict(runtime))
        self._capture_evaluation_observation(
            state,
            tool_name=public_action,
            arguments=action_input,
            observation=observation,
        )
        # Archive before either preview truncation or prompt-only projection.
        # A separate transaction keeps results recoverable if the model later fails.
        output_ref = None
        context = state.get("context") or {}
        output_store = context.get("_tool_output_store")
        if output_store is not None and public_action != READ_TOOL_OUTPUT:
            output_ref = output_store.save(
                repo_id=uuid.UUID(str(context["repo_id"])),
                conversation_id=uuid.UUID(str(context["conversation_id"])),
                tool_use_id=tool_use_id,
                tool_name=public_action,
                arguments=action_input,
                observation=observation,
                run_id=context.get("_run_id"),
            )
        summary = self._summarize_observation(observation)
        if output_ref is not None:
            summary["full_output"] = output_ref
        status = "error" if any(call.get("status") == "error" for call in observation.get("tool_calls", []) if isinstance(call, dict)) else "success"
        tool_result_event = self._append_agent_event(
            state,
            "tool_result",
            {
                "tool_use_id": tool_use_id,
                "tool_name": public_action,
                "status": status,
                "route": observation.get("route"),
                "error_kind": observation.get("error_kind"),
                "retryable": observation.get("retryable"),
                "content": summary,
                "tool_output_id": output_ref["id"] if output_ref else None,
                **(runtime if isinstance(runtime, dict) else self._skill_event_metadata(public_action, state)),
            },
        )
        state["observations"] = [
            *(state.get("observations") or []),
            {"tool_name": public_action, "tool_use_id": tool_use_id, "arguments": action_input, "observation": summary},
        ]
        state["tool_calls"] = [*(state.get("tool_calls") or []), *observation.get("tool_calls", [])]
        state["citations"] = [*(state.get("citations") or []), *observation.get("citations", [])]
        extra_events = observation.get("agent_events")
        if isinstance(extra_events, list):
            state["agent_events"] = [*(state.get("agent_events") or []), *[event for event in extra_events if isinstance(event, dict)]]
        observation_route = str(observation.get("route") or "")
        has_successful_tool = any(call.get("status") == "success" for call in state.get("tool_calls") or [])
        if observation_route and (observation_route != "tool_error" or not has_successful_tool):
            state["route"] = observation_route

        tool_message = ToolMessage(
            content=json.dumps(summary, ensure_ascii=False),
            tool_call_id=tool_use_id,
        )
        return summary, tool_message, tool_result_event

    async def _invoke_tool_with_recovery(
        self,
        tool: StructuredTool,
        public_action: str,
        tool_use_id: str,
        action_input: dict[str, Any],
        state: ConversationState,
    ) -> dict[str, Any]:
        max_attempts = 1 + self.tool_retry_attempts
        last_error: Exception | None = None
        last_error_kind: ToolErrorKind = "tool_runtime_error"
        retryable = False
        for attempt in range(1, max_attempts + 1):
            try:
                context = state.get("context") or {}
                context["_tool_use_id"] = tool_use_id
                store = context.get("_tool_result_store")
                cached = store.load(tool_use_id, public_action, action_input, context) if store else None
                if cached is not None:
                    return cached
                observation = await tool.ainvoke(action_input)
                if isinstance(observation, dict):
                    observation.setdefault("attempts", attempt)
                if store:
                    store.save(tool_use_id, public_action, action_input, observation, context)
                if isinstance(observation, dict):
                    observation.setdefault("attempts", attempt)
                    return observation
                return {
                    "route": public_action,
                    "answer": str(observation),
                    "citations": [],
                    "tool_calls": [],
                    "attempts": attempt,
                }
            except Exception as exc:
                if store:
                    store.db.rollback()
                last_error = exc
                last_error_kind = self._classify_tool_error(exc)
                retryable = self._is_retriable_tool_error(last_error_kind, public_action)
                if not retryable or attempt >= max_attempts:
                    break
                self._append_agent_event(
                    state,
                    "tool_retry",
                    {
                        "tool_use_id": tool_use_id,
                        "tool_name": public_action,
                        "attempt": attempt,
                        "next_attempt": attempt + 1,
                        "error_kind": last_error_kind,
                        "error": str(exc),
                    },
                )
        error_text = str(last_error or "unknown tool failure")
        return {
            "route": "tool_error",
            "answer": f"工具 {public_action} 执行失败：{error_text}",
            "citations": [],
            "tool_calls": [
                {
                    "tool_name": public_action,
                    "arguments": action_input,
                    "status": "error",
                    "error": error_text,
                    "error_kind": last_error_kind,
                    "retryable": retryable,
                    "attempts": max_attempts if retryable else 1,
                    "tool_use_id": tool_use_id,
                }
            ],
            "error_kind": last_error_kind,
            "retryable": retryable,
            "attempts": max_attempts if retryable else 1,
        }

    def _classify_tool_error(self, exc: Exception) -> ToolErrorKind:
        if isinstance(exc, TimeoutError):
            return "timeout"
        text = str(exc).lower()
        if any(token in text for token in ["timeout", "timed out", "deadline"]):
            return "timeout"
        if any(token in text for token in ["rate limit", "429", "too many requests"]):
            return "rate_limited"
        if any(token in text for token in ["connection", "temporarily", "unavailable", "reset by peer", "503", "502", "504"]):
            return "transient_network"
        if any(token in text for token in ["permission", "forbidden", "unauthorized", "401", "403"]):
            return "permission_denied"
        if any(token in text for token in ["not found", "missing", "404"]):
            return "data_not_found"
        if any(token in text for token in ["validation", "schema", "json"]):
            return "model_output_invalid"
        return "tool_runtime_error"

    def _is_retriable_tool_error(self, error_kind: ToolErrorKind, public_action: str) -> bool:
        if error_kind not in {"timeout", "rate_limited", "transient_network"}:
            return False
        if public_action in {"safety_agent.classify_action_risk", "report_agent.generate_weekly_report", "workflow.run_engineering_review"}:
            return False
        return True

    def _tool_model(self, tools: dict[str, StructuredTool]):
        if self.model is None:
            raise RuntimeError("ChatAgent requires an LLM for open-ended tool selection")
        return self.model.bind_tools(list(tools.values()))

    def _tool_calling_system_prompt(self) -> str:
        return (
            "你是 RepoPilot 的对话控制器。这个稳定前缀会被缓存。"
            "请像长任务软件 Agent 一样工作：先规划，调用工具，读取 tool_result 观察结果，修正计划，"
            "持续推进直到用户请求真正完成，或步骤预算耗尽。"
            "当需要仓库、记忆、工作区代码或写操作安全上下文时，使用原生工具调用。"
            "先用repo.list_*找候选，用repo.get_*取得确定对象的真实ID和详情；用户已给编号可直接get。"
            "简单状态、负责人、文件列表查询可直接依据查询结果回答，不必调用专用分析模型。"
            "分析工具、工作流和草稿必须使用同一真实目标ID；不能把PR数字编号当UUID。"
            "根据材料缺口按需读代码或查历史，不要求每题都查所有工具。"
            "简单状态、负责人和文件列表查询，可以直接使用查询工具回答，无需加载Skill。"
            "涉及专业分析、工程审查或多个步骤的组合任务时，先根据Skill目录调用skills.load加载相关协调说明，"
            "再安排分析和后续操作。查询工具可以用于定位候选和补充材料；"
            "在调用专用分析Agent或工程工作流之前，必须加载对应协调说明。已经加载过的Skill不重复加载。"
            "skills.load只给协调说明，专用Agent执行时自动加载自己的专业规范。"
            "Skill建议工具不是权限名单，加载不能替代明确目标或人工确认。"
            "绝不要编造工具结果。"
            + RULE_FALLBACK_GUIDANCE +
            "工程结论必须说明 WHY，并区分证据、推断和不确定项；证据不足时直接说缺什么，不要硬猜。"
            "当输出审查结论时，不要用 looks good、没什么问题这类空话代替检查；必须给出风险、级别和下一步。"
            "当回答交接、总结或工作流结论时，尽量保留 What、Why、Tradeoff、Open Questions、Next Action。"
            "当用户询问负责人、已分配人员、责任人或任务分配时，只能从明确的 RepoPilot team_members "
            "或工具返回的现有 GitHub assignees 中推荐人员。仓库文档、Issue 文本、代码、示例、模型名、"
            "角色设定、团队比喻和记忆片段都不能当成人，除非它们同时出现在 RepoPilot team_members 中。"
            "如果没有配置团队成员，请说明这一点，并要求用户先添加开发者后再分配任务。"
            "当用户请求 GitHub 写入、关闭、打标签、评论、发布、回复或发送时，必须先调用安全工具；"
            "除非存在单独的已确认写入工具，否则只返回草稿。"
            "对于合并就绪度、当前阻塞、优先级规划，或需要 Issue + PR + CI + RAG 综合判断的跨领域工程决策，"
            "优先使用 workflow.run_engineering_review 工具。"
        )

    @staticmethod
    def _readable_block(block: tuple[str, str, str], budget: int | None = None) -> str:
        title, reference, body = block
        header = f"{title}（回读 {reference}）\n"
        if budget is None:
            return header + body
        remaining = budget - estimate_tokens(header)
        marker = "〔内容已截断〕"
        if remaining < estimate_tokens(marker):
            return ""
        preview = clip_to_token_budget(body, remaining, suffix=marker)
        return header + (preview or marker if body else "")

    def _project_blocks(self, blocks: dict[str, Any], quotas: list[int] | None = None) -> str:
        memory_budget, evidence_budget, _, auxiliary_budget = quotas or [None] * 4
        memory = self._readable_block(blocks["memory"], memory_budget) if blocks.get("memory") else ""
        evidence = []
        remaining = evidence_budget
        for item in blocks.get("evidence", []):
            rendered = self._readable_block(item, remaining)
            if rendered:
                evidence.append(rendered)
                if remaining is not None:
                    remaining = max(0, remaining - estimate_tokens(rendered) - 2)
        related = "[Related Evidence]\n" + "\n\n".join(evidence) + "\n[/Related Evidence]" if evidence else ""
        auxiliary = str(blocks.get("auxiliary") or "")
        if auxiliary_budget is not None:
            auxiliary = clip_to_token_budget(auxiliary, auxiliary_budget, suffix="〔内容已截断〕") if auxiliary_budget else ""
        return "\n\n".join(part for part in (blocks.get("summary"), auxiliary, memory, related) if part)

    async def _invoke_budgeted(
        self, state: ConversationState, model: Any, system_prompt: str, phase: str,
    ) -> tuple[Any, int]:
        original = default_context_budget().available_prompt_tokens
        for _ in range(2):
            limit = state.get("effective_input_budget", original)
            user_prompt = await self._budgeted_user_prompt(state, system_prompt, limit)
            estimated = self._record_prompt_diagnostics(state, phase=phase, system_prompt=system_prompt, user_prompt=user_prompt)
            try:
                response = await model.ainvoke([
                    SystemMessage(content=system_prompt), HumanMessage(content=user_prompt),
                    *(state.get("_prompt_tool_messages") or []),
                ])
                return response, estimated
            except Exception as exc:
                if not is_context_overflow_error(exc):
                    raise
                if state.get("context_overflow_recovery_attempted"):
                    raise ContextBudgetError("缩减上下文后模型仍报告输入过长，请缩短问题。") from exc
                state["context_overflow_recovery_attempted"] = True
                state["effective_input_budget"] = original // 2
                self._append_agent_event(state, "context_overflow_recovery", {
                    "phase": phase, "strategy": "halve_input_budget", "input_budget": original // 2,
                })
        raise RuntimeError("模型上下文恢复失败")

    async def _budgeted_user_prompt(self, state: ConversationState, system_prompt: str, limit: int) -> str:
        context = state.get("context") or {}
        blocks = context.get("context_blocks")
        history = list(blocks["history"]) if blocks is not None else self._history_messages(context)
        base = estimate_tokens(system_prompt) + self._tool_schema_estimated_tokens(state) + 16
        full_context = self._project_blocks(blocks) if blocks is not None else self._server_context(context)
        prompt = self._tool_calling_user_prompt(state, server_context=full_context, history=history, tool_budget=None)
        if base + estimate_tokens(prompt) + state.get("_prompt_tool_tokens", 0) <= limit:
            return prompt

        essential = self._tool_calling_user_prompt(state, server_context="", history=[], tool_budget=0)
        remaining = limit - base - estimate_tokens(essential)
        if remaining <= 0:
            raise ContextBudgetError("当前问题和必要提示词已超过模型输入预算，请缩短问题。")
        compact = context.get("_compact_history")
        if callable(compact) and history:
            blocks = await compact(remaining)
            context["context_blocks"] = blocks
            history = list(blocks["history"])
            context["server_messages"] = history
            context["compression_stats"]["history_coverage"] = blocks["coverage"]

        summary = str(blocks.get("summary") or "") if blocks is not None else ""
        available = remaining - estimate_tokens(json.dumps(history, ensure_ascii=False)) - estimate_tokens(summary)
        if available < 0 and blocks is None:
            history = self._compress_history_for_retry(history, max(1, remaining // 3))
            available = remaining - estimate_tokens(json.dumps(history, ensure_ascii=False))
        if available < 0:
            raise ContextBudgetError("会话摘要和必要输入仍超过模型输入预算，请缩短问题。")
        weights = (settings.context_memory_ratio, settings.context_evidence_ratio,
                   settings.context_tool_ratio, settings.context_system_ratio)
        # Leave framing space for headings, JSON separators and truncation notices.
        for pool in (max(0, available - 32), max(0, (available - 32) // 2), 0):
            quotas = [int(pool * weight / (sum(weights) or 1)) for weight in weights]
            projected = self._project_blocks(blocks, quotas) if blocks is not None else (
                clip_to_token_budget(full_context, quotas[0] + quotas[1] + quotas[3]) if pool else ""
            )
            prompt = self._tool_calling_user_prompt(state, server_context=projected, history=history, tool_budget=quotas[2])
            if base + estimate_tokens(prompt) + state.get("_prompt_tool_tokens", 0) <= limit:
                state["runtime_context_stats"]["effective_input_budget"] = limit
                state["runtime_context_stats"]["section_budget_tokens"] = quotas
                return prompt
        raise ContextBudgetError("整理后的上下文仍超过模型输入预算，请缩短问题。")

    def _tool_calling_user_prompt(
        self, state: ConversationState, *, server_context: str | None = None,
        history: list[dict[str, str]] | None = None, tool_budget: int | None = None,
    ) -> str:
        prompt_observations, prompt_events, runtime_stats = self._model_tool_context(state, budget=tool_budget)
        context = state.get("context") or {}
        if server_context is None:
            server_context = self._server_context(context)
        if history is None:
            history = self._history_messages(context)
        history_json = json.dumps(history, ensure_ascii=False)
        history_tokens = estimate_tokens(history_json) if history else 0
        message = state.get("message") or ""
        state["runtime_context_stats"] = {
            **(state.get("runtime_context_stats") or {}),
            **runtime_stats,
            "recent_history_tokens": history_tokens,
            "assembled_context_tokens": estimate_tokens(server_context) + history_tokens + estimate_tokens(message),
        }
        reuse_guidance = (
            "同一轮已取得目标详情时，沿用真实ID和已有结果继续分析。加载Skill只补充处理规范，不会使已有材料失效，"
            "不要因此重新查询。repo.get_*返回reused=true时表示本轮结果复用；仅确实需要刷新当前数据时传refresh=true。\n\n"
        )
        return reuse_guidance + (
            "上下文使用规则：如果服务端提供的最近消息已经包含回答所需的完整原文，直接基于这些消息回答，"
            "不要为了展示工具调用而重复读取记忆。只有目标消息不在最近窗口、内容被截断或压缩、用户明确要求"
            "核实原话，或者问题跨越会话时，才调用一个最匹配的 MCP 记忆工具。当前会话原始消息使用 "
            "repopilot_get_thread_context；封存会话和跨会话摘要使用 repopilot_read_session_events；项目长期记忆、"
            "历史决策和仓库证据使用 repopilot_search_evidence。询问当前会话原话时，不要额外调用 "
            "repopilot_search_evidence。\n\n"
            "硬性规则：如果用户询问这个项目/仓库做什么、技术栈、架构、启动方式、依赖或源码行为，"
            "回答前必须检查工作区文件。优先读取 README、package 或 manifest 文件；如果工作区文件不可用，要明确说明。\n\n"
            "涉及源码的问题，优先使用 workspace.search_code、workspace.read_file 或 workspace.list_files。"
            "涉及已索引的仓库历史和上传知识，使用 rag.search_similar_documents 或 repopilot_search_evidence。\n\n"
            "混合 RAG 约定：服务端上下文中的 [Related Evidence] 是根据原始问题完成的调用前检索。"
            "如果这些证据不足、互相冲突，或问题包含多个子问题，请改写为更具体的 query 调用 "
            "rag.search_similar_documents；可以用不同 query 连续补查，并在最终回答前比较多次 tool_result。\n\n"
            "工作流硬性规则：如果用户请求多 Agent 审查、合并就绪度、当前阻塞、工程状态、跨 Agent 综合，"
            "或依赖 Issue、PR、CI 与仓库证据共同判断的决策，必须先调用 workflow.run_engineering_review，"
            "再给出最终建议。\n\n"
            "分配硬性规则：如果用户询问谁应该负责、处理、接手或被分配某个 Issue/PR/任务，"
            "可选人员只能来自下方列出的 RepoPilot team_members，以及工具明确返回的现有 GitHub assignees。"
            "不要把仓库内容、项目角色设定、模型名、示例、作者或虚构标签当成团队成员。"
            "如果 team_members 为空且没有现有 assignee，请回答当前还没有添加项目成员，"
            "并要求用户在团队面板中添加开发者。可以说明可能需要的能力方向，但不要点名具体人员。\n\n"
            "工具原文恢复：观察结果中的 full_output.id 和事件索引中的 tool_output_id 是 SQL 存档引用。"
            "预览不足时调用 repopilot_read_tool_output，传 tool_output_id、offset、max_chars；"
            "按 tool_output_page.next_offset 继续读取，不要通过重复执行原工具还原历史结果。\n\n"
            "循环约定：每次工具调用都会先记录为 tool_use，再记录为 tool_result。决定下一步前必须阅读之前的 tool_result 内容。"
            "如果目录列表里出现值得继续查看的 README、manifest、代码文件、Issue、PR 或 CI 记录，不要停在目录列表。"
            "除非新证据使重复调用有必要，不要用相同参数重复调用同一个工具。\n\n"
            f"当前 Agent 配置的运行模型：{settings.llm_model}\n\n"
            f"可用原生工具：\n{self._tool_help(state)}\n\n"
            f"已注册的 RepoPilot 技能：\n{self._registered_skills_context(state.get('context') or {})}\n\n"
            f"本轮已加载的 Skill 协调说明：\n{self._active_skill_prompt(state.get('context') or {})}\n\n"
            f"RepoPilot 团队上下文：\n{self._team_assignment_context(state.get('context') or {})}\n\n"
            f"服务端上下文：\n{server_context}\n\n"
            f"上下文覆盖度：\n{json.dumps(self._history_coverage(context), ensure_ascii=False)}\n\n"
            f"最近消息：\n{history_json}\n\n"
            f"已有观察结果（已按总预算投影；提供 full_output 时可分页读取 SQL 原文）：\n{json.dumps(prompt_observations, ensure_ascii=False, default=str)}\n\n"
            f"工具调用/结果索引：\n{json.dumps(prompt_events, ensure_ascii=False, default=str)}\n\n"
            f"用户消息：{message}"
        )

    def _normalize_action_input(self, action: str, action_input: dict[str, Any], state: ConversationState) -> dict[str, Any]:
        normalized = dict(action_input)
        message = str(state.get("message") or "")
        context = state.get("context") or {}

        if action in {
            "repo_health.generate_summary",
            "rag.search_similar_documents",
            "issue_agent.analyze_issue",
            "pr_review_agent.analyze_pr",
            "ci_debug_agent.analyze_workflow_run",
            "report_agent.generate_weekly_report",
            "safety_agent.classify_action_risk",
            "workflow.run_engineering_review",
            "workspace.search_code",
        }:
            normalized["message"] = message
        if action == "workspace.search_code":
            normalized.setdefault("query", message)
        if action == "rag.search_similar_documents":
            normalized.setdefault("query", str(normalized.get("message") or message))
        if action == "workspace.read_file" and not normalized.get("path") and self._asks_project_overview(message):
            normalized["path"] = "README.md"
        if action == "repopilot_search_evidence":
            normalized.setdefault("query", message)
        if action == "repopilot_get_thread_context":
            normalized.setdefault("limit", 20)
        if action == "repopilot_read_session_events":
            normalized.setdefault("limit", 5)
        if action.startswith("repopilot_") and context.get("repo_id"):
            normalized["repo_id"] = context["repo_id"]
            normalized.pop("repo_full_name", None)
        if action.startswith("repopilot_") and context.get("conversation_id"):
            normalized["conversation_id"] = context["conversation_id"]
        return normalized

    def _asks_project_overview(self, message: str) -> bool:
        lowered = message.lower()
        if any(token in lowered for token in ["issue", "pull request", "pr #", "ci", "未关闭", "待处理"]):
            return False
        return any(
            token in lowered
            for token in [
                "what is this project",
                "what does this project",
                "project about",
                "repository about",
                "tech stack",
                "architecture",
                "setup",
                "项目介绍",
                "项目概览",
                "这个项目",
                "该项目",
                "这个仓库",
                "该仓库",
                "\u505a\u4ec0\u4e48",
                "\u67b6\u6784",
                "\u6280\u672f\u6808",
            ]
        )

    def _required_memory_tool(self, message: str, context: dict[str, Any] | None = None) -> str | None:
        policy = self._memory_context_policy(message, context or {})
        return str((policy or {}).get("tool") or "") or None

    def _memory_context_policy(self, message: str, context: dict[str, Any]) -> dict[str, Any] | None:
        lowered = message.lower()
        for tool_name in [
            "repopilot_search_evidence",
            "repopilot_get_thread_context",
            "repopilot_read_session_events",
        ]:
            if tool_name in lowered:
                return {"mode": "required_tool", "tool": tool_name, "reason": "explicit_tool_request"}
        if any(token in lowered for token in ["历史证据", "历史决策", "项目记忆", "historical evidence", "past decision"]):
            return {"mode": "required_tool", "tool": "repopilot_search_evidence", "reason": "project_history_request"}
        if any(
            token in lowered
            for token in [
                "封存会话",
                "会话摘要",
                "上次会话",
                "上个会话",
                "跨会话",
                "session digest",
                "session events",
                "previous session",
                "previous conversation",
            ]
        ):
            return {"mode": "required_tool", "tool": "repopilot_read_session_events", "reason": "cross_session_request"}

        immediate_recall = any(
            token in lowered
            for token in [
                "刚刚说",
                "刚才说",
                "上一条消息",
                "上一句话",
                "上一句",
                "what did i just say",
                "my last message",
            ]
        )
        broad_recall = immediate_recall or any(
            token in lowered
            for token in [
                "之前说过",
                "上次讨论",
                "聊天历史",
                "会话历史",
                "你记得",
                "前面说过",
                "what did we say",
                "earlier in this chat",
            ]
        )
        if not broad_recall:
            return None

        requires_exact_verification = any(
            token in lowered
            for token in ["原话", "逐字", "准确核实", "精确核实", "审计", "verbatim", "exact quote", "verify the record"]
        )
        if requires_exact_verification:
            return {"mode": "required_tool", "tool": "repopilot_get_thread_context", "reason": "exact_verification_requested"}

        if self._recent_history_can_answer(message, context, immediate=immediate_recall):
            return {
                "mode": "direct_recent_history",
                "tool": None,
                "reason": "exact_recent_messages_available",
            }
        return {"mode": "required_tool", "tool": "repopilot_get_thread_context", "reason": "recent_history_incomplete"}

    def _recent_history_can_answer(self, message: str, context: dict[str, Any], *, immediate: bool) -> bool:
        history = self._history_messages(context)
        prior_user_index = self._last_prior_user_index(history, message)
        if prior_user_index is None:
            return False
        coverage = self._history_coverage(context)
        if not coverage:
            return True
        if immediate:
            exact_suffix = int(coverage.get("exact_suffix_messages") or 0)
            distance_from_end = len(history) - prior_user_index
            return exact_suffix >= distance_from_end
        return bool(coverage.get("complete_and_exact"))

    def _last_prior_user_index(self, history: list[dict[str, str]], message: str) -> int | None:
        normalized_current = self._normalize_history_text(message)
        indexes = [index for index, item in enumerate(history) if item.get("role") == "user"]
        if indexes and self._normalize_history_text(history[indexes[-1]].get("content") or "") == normalized_current:
            indexes.pop()
        return indexes[-1] if indexes else None

    def _normalize_history_text(self, value: str) -> str:
        return re.sub(r"\s+", " ", str(value or "").strip().lower())

    async def _direct_answer_from_recent_history(self, state: ConversationState) -> str:
        if self.model is None:
            return self._local_recent_history_answer(state)
        history = self._history_messages(state.get("context") or {})
        try:
            system_prompt = (
                "请直接根据提供的近期原始消息回答，不要声称调用了任何工具。"
                "最后一条与当前问题相同的 user 消息是本轮问题，不要把它当成用户要回忆的上一条内容。"
                "只回答上下文能证明的内容；如果用户问上一条消息，优先简洁复述上一条 user 消息。"
            )
            user_prompt = (
                f"近期原始消息：{json.dumps(history, ensure_ascii=False)}\n"
                f"当前用户问题：{state.get('message') or ''}"
            )
            if estimate_tokens(system_prompt) + estimate_tokens(user_prompt) + 16 > state.get(
                "effective_input_budget", default_context_budget().available_prompt_tokens,
            ):
                return self._local_recent_history_answer(state)
            estimated = self._record_prompt_diagnostics(
                state,
                phase="direct_recent_history",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            response = await self.model.ainvoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
            self._record_model_usage(
                state,
                response,
                phase="direct_recent_history",
                estimated_prompt_tokens=estimated,
            )
            return self._message_content(response).strip() or self._local_recent_history_answer(state)
        except Exception:
            return self._local_recent_history_answer(state)

    def _local_recent_history_answer(self, state: ConversationState) -> str:
        history = self._history_messages(state.get("context") or {})
        prior_user_index = self._last_prior_user_index(history, str(state.get("message") or ""))
        if prior_user_index is None:
            return "当前上下文里没有可确认的上一条用户消息。"
        content = history[prior_user_index].get("content") or ""
        return f"你刚刚说的是：{content}"

    def _history_coverage(self, context: dict[str, Any]) -> dict[str, Any]:
        compression_stats = context.get("compression_stats") or {}
        if not isinstance(compression_stats, dict):
            return {}
        coverage = compression_stats.get("history_coverage") or {}
        return coverage if isinstance(coverage, dict) else {}

    async def _prefetch_memory_context(self, state: ConversationState, public_name: str) -> AsyncIterator[dict[str, Any]]:
        tools = state.get("tools") or {}
        tool_names = state.get("tool_name_map") or {}
        safe_name = next((safe for safe, public in tool_names.items() if public == public_name), None)
        if not safe_name or safe_name not in tools:
            return
        message = str(state.get("message") or "")
        args: dict[str, Any]
        if public_name == "repopilot_search_evidence":
            args = {"query": message, "limit": 5}
        elif public_name == "repopilot_get_thread_context":
            args = {"keyword": "", "limit": 20}
        else:
            args = {"limit": 5}
        async for event in self._execute_tool_call_events(
            {"name": safe_name, "args": args, "id": f"required_{public_name}_{len(state.get('agent_events') or [])}"},
            state,
        ):
            yield event

    async def _prefetch_project_context(self, state: ConversationState) -> AsyncIterator[dict[str, Any]]:
        tools = state.get("tools") or {}
        tool_names = state.get("tool_name_map") or {}
        safe_by_public = {public: safe for safe, public in tool_names.items()}

        async def call(public_name: str, args: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
            safe_name = safe_by_public.get(public_name)
            if not safe_name or safe_name not in tools:
                return
            async for event in self._execute_tool_call_events(
                {"name": safe_name, "args": args, "id": f"prefetch_{public_name}_{len(state.get('agent_events') or [])}"},
                state,
            ):
                yield event

        async for event in call("workspace.list_files", {"path": ".", "limit": 120}):
            yield event
        observed_paths: set[str] = set()
        for item in state.get("observations") or []:
            if not isinstance(item, dict) or not isinstance(item.get("observation"), dict):
                continue
            preview = str(item["observation"].get("answer_preview") or "")
            observed_paths.update(token.strip("'\"`[](),").lower() for token in preview.split())
        for path in ["README.md", "README.zh-CN.md", "package.json", "SETUP.md"]:
            if path.lower() in observed_paths:
                async for event in call("workspace.read_file", {"path": path, "line_count": 220}):
                    yield event

    def _build_langchain_tools(self, raw_tools: dict[str, ConversationTool], context: dict[str, Any]) -> dict[str, StructuredTool]:
        wrapped: dict[str, StructuredTool] = {}
        for name, func in raw_tools.items():
            async def call_tool(_func: ConversationTool = func, **kwargs: Any) -> dict[str, Any]:
                input_data = {key: value for key, value in kwargs.items() if value is not None}
                return await _func(input_data, context)

            safe_name = self._safe_tool_name(name)
            call_tool.__name__ = safe_name
            wrapped[safe_name] = StructuredTool.from_function(
                coroutine=call_tool,
                name=safe_name,
                description=self._tool_description(name, context),
                args_schema=SkillLoadArgs if name == "skills.load" else TOOL_SCHEMAS.get(name, GenericToolArgs),
                infer_schema=False,
            )
        return wrapped

    def _tool_name_map(self, raw_tools: dict[str, ConversationTool]) -> dict[str, str]:
        return {self._safe_tool_name(name): name for name in raw_tools}

    def _safe_tool_name(self, name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]", "__", name)

    def _public_tool_name(self, safe_name: str, state: ConversationState) -> str:
        return (state.get("tool_name_map") or {}).get(safe_name, safe_name)

    def _tool_description(self, name: str, context: dict[str, Any] | None = None) -> str:
        descriptions = {
            "skills.load": "根据目录选择并加载本轮协调说明；专业分析、工程审查或多步骤组合任务应先加载，再安排后续操作。调用专用分析Agent或工程工作流前须加载对应协调说明，已加载的不重复加载。普通字段查询无需加载；专业Agent自己加载专业规范。加载不会执行分析或授予权限。",
            "repopilot_search_evidence": "MCP 记忆工具。搜索持久记忆、会话摘要、仓库证据、Issue、PR、CI 和 Agent 运行记录。",
            "repopilot_get_thread_context": "MCP 记忆工具。跨压缩边界读取当前仓库会话的完整原始聊天转录，支持消息 UUID 和字符偏移分页。",
            "repopilot_read_session_events": "MCP 记忆工具。读取已封存的会话摘要、原始消息和工具事件。",
            "repopilot_read_conversation_memory": "按字段或字符分页回读当前会话记忆。使用 page.next_offset 继续读取。",
            "repopilot_read_document": "按 document_id 分页回读当前仓库的知识片段。使用 page.next_offset 继续读取。",
            READ_TOOL_OUTPUT: "读取当前仓库会话的 SQL 工具原文，使用 full_output.id 作为 tool_output_id，并按 offset/max_chars 分页；继续读取使用 tool_output_page.next_offset。",
            "workspace.list_files": "列出所选仓库本地 checkout 下的文件。只读，用于探索源码树。",
            "workspace.read_file": "从所选仓库 checkout 中读取文本文件，可指定 start_line 和 line_count。只读。",
            "workspace.search_code": "在所选仓库 checkout 中搜索代码或文档文本。只读。",
            "repo_health.generate_summary": "总结当前仓库健康状态。",
            "rag.search_similar_documents": "搜索项目历史与非结构化知识，包括 Issue 描述、PR 说明与 Review 讨论、失败 CI 日志、项目文档、上传知识和已批准的长期记忆。可传入改写后的 query，并用不同 query 连续调用以补查和交叉验证。源码优先使用 workspace 工具，团队成员和实时状态使用对应结构化工具。",
            "repo.list_pull_requests": "查询当前仓库的PR候选摘要，含真实ID、编号、标题、状态、时间；可选query和分页。由你根据候选定位，不做自动日期解析。",
            "repo.get_pull_request": "按pr_number或pr_id读取指定PR、当前提交、文件diff和评论；获取真实ID后可用于分析、工程工作流和草稿。",
            "repo.list_issues": "查询当前仓库的Issue候选摘要，可选关键词和分页。",
            "repo.get_issue": "按issue_number或issue_id取得Issue详情、负责人、标签、状态；简单问题可直接回答。",
            "repo.list_workflow_runs": "查询CI状态；指定pr_id或pr_number时只返回当前提交的已关联运行。默认包含成功、失败、运行中，只明确查失败时设置conclusion=failure。",
            "repo.get_workflow_run": "按run_id或run_number读取特定CI运行、jobs和可用日志。",
            "issue_agent.analyze_issue": "对明确issue_id的Issue做分类、优先级等专业分析；不自动选择最新对象。",
            "pr_review_agent.analyze_pr": "审查明确pr_id的代码变更，后端补充关联Issue和当前提交CI摘要；合并判断必须用工程工作流。",
            "ci_debug_agent.analyze_workflow_run": "诊断明确run_id的失败CI；查询成功或运行中状态通常使用repo查询工具即可。",
            "report_agent.generate_weekly_report": "生成仓库报告。",
            "safety_agent.classify_action_risk": "根据已取得分析和用户要求准备待确认草稿；传入同一pr_id或issue_id及draft_text。不能发送，仅咨询时不要调用。",
            "workflow.run_engineering_review": "对明确pr_id运行Planner、专用分析、Observer和汇总，回答能否合并等综合问题；后端按ID准备关联材料。获得结果后不要重复查无关资料，应回答或准备用户要求的草稿。",
        }
        suffixes = {}
        if context:
            raw_suffixes = context.get("skill_description_by_tool") or {}
            if isinstance(raw_suffixes, dict):
                suffixes = raw_suffixes
        return f"公开工具：{name}。{descriptions.get(name, 'RepoPilot 工具。')}{suffixes.get(name, '')}"

    def _tool_help(self, state: ConversationState) -> str:
        tools = state.get("tools") or {}
        return "\n".join(f"- {name}: {tool.description}" for name, tool in tools.items())

    async def _final_from_observations(self, state: ConversationState) -> str:
        if self.model is None:
            return self._local_observation_answer(state)
        try:
            system_prompt = (
                "请使用用户的语言回答，并且只能基于观察结果、tool_result 记录和上下文。"
                "关键判断要说明 WHY；把证据、推断、不确定项和下一步区分开。"
                "如果是审查或合并建议，不能用 looks good、没什么问题一笔带过，必须保留风险和阻塞项。"
                + RULE_FALLBACK_GUIDANCE +
                "对于负责人、已分配人员、责任人或任务分配问题，只能从明确的 RepoPilot team_members "
                "或工具返回的现有 GitHub assignees 中推荐人员。仓库文档、Issue 文本、代码、示例、"
                "角色设定、模型名和团队比喻都不能当成人。如果没有配置团队成员，也没有观察到现有 assignee，"
                "请说明当前还没有添加项目成员，并要求用户在团队面板中添加开发者。"
            )
            response, estimated = await self._invoke_budgeted(state, self.model, system_prompt, "final_from_observations")
            self._record_model_usage(
                state,
                response,
                phase="final_from_observations",
                estimated_prompt_tokens=estimated,
            )
            return self._message_content(response)
        except ContextBudgetError:
            raise
        except Exception:
            return self._local_observation_answer(state)

    def _local_observation_answer(self, state: ConversationState) -> str:
        observations = state.get("observations") or []
        excerpts: list[str] = []
        for item in observations:
            if not isinstance(item, dict):
                continue
            value = item.get("answer") or item.get("content") or item.get("result") or item.get("message")
            if not value and isinstance(item.get("observation"), dict):
                nested = item["observation"]
                if nested.get("route") == "tool_error":
                    continue
                value = nested.get("answer_preview") or nested.get("answer") or nested.get("content")
                if nested.get("degraded"):
                    value = f"{nested.get('analysis_notice') or '本次仅完成规则检查，深入分析尚未完成。'}\n{value or ''}"
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            text = " ".join(str(value or "").split())
            if text:
                excerpts.append(text[:600])
        if not excerpts:
            evidence_answer = self._local_prefetched_evidence_answer(state)
            if evidence_answer:
                return evidence_answer
            context_text = " ".join(self._server_context(state.get("context") or {}).split())
            if context_text:
                return "已读取当前仓库上下文。\n\n" + context_text[:1200]
            return "当前没有取得足够证据。请先确认仓库已连接并完成同步；开放式对话还需要配置 LLM。"
        return "已读取当前仓库证据。\n\n" + "\n\n".join(
            f"{index + 1}. {excerpt}" for index, excerpt in enumerate(excerpts[:4])
        )

    def _local_prefetched_evidence_answer(self, state: ConversationState) -> str:
        context = state.get("context") or {}
        raw_evidence = context.get("evidence")
        if not isinstance(raw_evidence, list):
            return ""
        evidence = [item for item in raw_evidence if isinstance(item, dict)]
        if not evidence:
            return ""

        message = str(state.get("message") or "").lower()
        asks_open_issues = "issue" in message and any(
            token in message for token in ["未关闭", "待处理", "open", "开放"]
        )
        if asks_open_issues:
            open_issues = [
                item
                for item in evidence
                if str(item.get("source_type") or "") == "issue"
                and str((item.get("metadata") or {}).get("state") or "").lower() == "open"
            ]
            if open_issues:
                lines = ["根据本轮预检索证据，当前仓库有这些未关闭的 Issue："]
                for item in open_issues[:8]:
                    title = str(item.get("title") or "未命名 Issue").strip()
                    snippet = " ".join(str(item.get("snippet") or "").split())
                    lines.append(f"- {title}" + (f"：{snippet[:240]}" if snippet else ""))
                lines.append("\n数据来自当前仓库已同步的 Issue 证据；本轮没有调用工作区源码工具。")
                return "\n".join(lines)

        rendered = [self._render_evaluation_context(item) for item in evidence[:8]]
        rendered = [item for item in rendered if item]
        if not rendered:
            return ""
        return "根据当前仓库已同步的证据：\n\n" + "\n\n".join(
            f"{index + 1}. {item}" for index, item in enumerate(rendered)
        )

    def _prefetched_evidence_citations(self, state: ConversationState) -> list[dict[str, str]]:
        context = state.get("context") or {}
        evidence = context.get("evidence")
        if not isinstance(evidence, list):
            return []
        return [
            {
                "type": str(item.get("source_type") or "evidence"),
                "id": str(item.get("source_id") or item.get("id") or ""),
                "title": str(item.get("title") or "未命名证据"),
            }
            for item in evidence[:8]
            if isinstance(item, dict)
        ]

    def _append_agent_event(self, state: ConversationState, event_type: str, data: dict[str, Any]) -> dict[str, Any]:
        event = {
            "type": event_type,
            "step": state.get("step", 0),
            **data,
        }
        state["agent_events"] = [*(state.get("agent_events") or []), event]
        return event

    def _tool_event_transcript(self, state: ConversationState) -> list[dict[str, Any]]:
        return [
            event
            for event in state.get("agent_events") or []
            if event.get("type") in {"tool_use", "tool_result", "tool_retry", "agent_step", "agent_loop_stop"}
        ]

    @staticmethod
    def _native_message_tokens(messages: list[BaseMessage]) -> int:
        return sum(8 + estimate_tokens(json.dumps({
            "role": message.type, "content": message.content,
            "tool_calls": getattr(message, "tool_calls", None),
            "tool_call_id": getattr(message, "tool_call_id", None),
        }, ensure_ascii=False, default=str)) for message in messages)

    def _native_tool_groups(self, state: ConversationState) -> list[list[BaseMessage]]:
        groups: list[list[BaseMessage]] = []
        pending: set[str] = set()
        for entry in state.get("tool_messages") or []:
            if entry["role"] == "assistant":
                if pending:
                    raise ValueError("Missing tool results before the next assistant message")
                calls = entry["tool_calls"]
                pending = {call["id"] for call in calls}
                if len(pending) != len(calls):
                    raise ValueError("Duplicate tool call IDs in one batch")
                groups.append([AIMessage(content=entry["content"], tool_calls=calls)])
            else:
                call_id = entry["tool_call_id"]
                if call_id not in pending:
                    raise ValueError("Tool result has no matching pending call")
                pending.remove(call_id)
                groups[-1].append(ToolMessage(
                    content=json.dumps(entry["content"], ensure_ascii=False), tool_call_id=call_id,
                ))
        if pending:
            raise ValueError("Cannot invoke the model before all tool results are available")
        return groups

    def _model_tool_context(
        self, state: ConversationState, *, budget: int | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        groups = self._native_tool_groups(state)
        covered = {message.tool_call_id for group in groups for message in group[1:]}
        # Legacy and shortcut observations have no native counterpart. Keep them
        # in text; never repeat the native result body in the HumanMessage.
        legacy = {**state, "observations": [item for item in state.get("observations") or []
                                           if item.get("tool_use_id") not in covered]}
        legacy_budget = budget
        if groups and budget is not None:
            legacy_budget = min(250, budget // 8)
            if legacy["observations"]:
                legacy_budget = budget // 4
        observations, events, stats = self._runtime_tool_context(
            legacy, budget=legacy_budget, full=budget is None,
        )
        selected = groups
        if groups and budget is not None:
            remaining = max(0, budget - estimate_tokens(json.dumps([observations, events], ensure_ascii=False, default=str)))
            selected = []
            for group in reversed(groups):
                assistant = AIMessage(content=clip_to_token_budget(str(group[0].content), 128),
                                      tool_calls=group[0].tool_calls)
                bodies = [json.loads(message.content) for message in group[1:]]
                # Retain references, error/degradation/cache metadata and page
                # offsets before allocating the remaining room to body previews.
                minimal = [self._bounded_observation(body, 0) for body in bodies]
                def messages_for(contents):
                    return [assistant, *(ToolMessage(content=json.dumps(body, ensure_ascii=False),
                                                     tool_call_id=message.tool_call_id)
                                         for body, message in zip(contents, group[1:]))]
                overhead = self._native_message_tokens(messages_for(minimal))
                if overhead > remaining:
                    continue
                preview_budget = max(0, (remaining - overhead) // (len(bodies) + 1))
                candidate = messages_for([self._bounded_observation(body, preview_budget) for body in bodies])
                if self._native_message_tokens(candidate) > remaining:
                    candidate = messages_for(minimal)
                selected.append(candidate)
                remaining -= self._native_message_tokens(candidate)
            selected.reverse()
        messages = [message for group in selected for message in group]
        state["_prompt_tool_messages"] = messages
        state["_prompt_tool_tokens"] = self._native_message_tokens(messages)
        shown = sum(len(group) - 1 for group in selected)
        stats.update(
            source_observations=len(state.get("observations") or []),
            prompt_observations=len(observations) + shown,
            omitted_observations=max(0, len(state.get("observations") or []) - len(observations) - shown),
            native_tool_message_tokens=state["_prompt_tool_tokens"],
            omitted_tool_batches=len(groups) - len(selected),
        )
        if len(selected) < len(groups):
            observations = [{"omitted_tool_batches": len(groups) - len(selected),
                             "recovery": "repopilot_read_tool_output"}, *observations]
        return observations, events, stats

    def _runtime_tool_context(
        self, state: ConversationState, *, budget: int | None = None, full: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        raw = [item for item in state.get("observations") or [] if isinstance(item, dict)]
        events = []
        for event in self._tool_event_transcript(state):
            events.append({key: event[key] for key in (
                "type", "step", "id", "tool_use_id", "tool_output_id", "tool_name", "status", "error_kind",
            ) if key in event})
        if full:
            return raw, events, {"source_observations": len(raw), "omitted_observations": 0}
        if budget is None:
            budget = default_context_budget().tool_observation_tokens
        if budget <= 0:
            return [], [], {"source_observations": len(raw), "omitted_observations": len(raw)}
        event_budget = min(budget // 3, 650) if events else 0
        previews_budget = budget - event_budget
        recent = []
        for position, item in enumerate(reversed(raw)):
            observation = item.get("observation") or {}
            if not isinstance(observation, dict):
                observation = {"answer_preview": str(observation)}
            compact = {"tool_name": item.get("tool_name") or "tool", "observation": {}}
            for key in ("full_output", "page", "tool_output_page", "status", "analysis_source", "degraded", "analysis_notice", "analysis_diagnostics", "reused", "canonical_target"):
                if key in observation:
                    compact["observation"][key] = observation[key]
            remaining = previews_budget - estimate_tokens(json.dumps(recent + [compact], ensure_ascii=False, default=str)) - 24
            if remaining <= 0:
                break
            preview = str(observation.get("answer_preview") or observation.get("answer") or observation.get("content") or "")
            target = min(remaining, max(32, previews_budget // (2 + position))) if len(raw) > 1 else remaining
            compact["observation"] = self._bounded_observation(
                {**compact["observation"], "answer_preview": preview}, target,
            )
            if estimate_tokens(json.dumps(recent + [compact], ensure_ascii=False, default=str)) > previews_budget:
                break
            recent.append(compact)
        # Leave the original outputs accessible even when their previews are not shown.
        kept_events = []
        for event in sorted(events, key=lambda item: bool(item.get("tool_output_id")), reverse=True):
            if estimate_tokens(json.dumps([recent, kept_events + [event]], ensure_ascii=False, default=str)) <= budget:
                kept_events.append(event)
        kept_events = [event for event in events if event in kept_events]
        original_tokens = estimate_tokens(json.dumps(raw, ensure_ascii=False, default=str))
        projected_tokens = estimate_tokens(json.dumps(recent, ensure_ascii=False, default=str))
        projected = list(reversed(recent))
        if len(recent) < len(raw):
            marker = {"omitted_old_observations": len(raw) - len(recent), "recovery": "repopilot_read_tool_output"}
            if estimate_tokens(json.dumps([[marker, *projected], kept_events], ensure_ascii=False, default=str)) <= budget:
                projected.insert(0, marker)
        return projected, kept_events, {
            "mode": "runtime_tool_projection", "observation_budget_tokens": budget,
            "estimated_tokens_saved": max(0, original_tokens - projected_tokens), "prompt_observation_tokens": projected_tokens,
            "source_observations": len(raw), "prompt_observations": len(recent),
            "omitted_observations": len(raw) - len(recent), "tool_event_index_entries": len(kept_events),
        }

    def _compress_history_for_retry(
        self,
        history: list[dict[str, str]],
        max_tokens: int,
    ) -> list[dict[str, str]]:
        kept: list[dict[str, str]] = []
        used = 0
        for item in reversed(history):
            content = clip_to_token_budget(item.get("content") or "", max(120, min(700, max_tokens // 3)))
            cost = estimate_tokens(item.get("role")) + estimate_tokens(content)
            if kept and used + cost > max_tokens:
                break
            kept.append({"role": item.get("role") or "user", "content": content})
            used += cost
        return list(reversed(kept))

    def _record_prompt_diagnostics(
        self,
        state: ConversationState,
        *,
        phase: str,
        system_prompt: str,
        user_prompt: str,
    ) -> int:
        system_tokens = estimate_tokens(system_prompt)
        user_tokens = estimate_tokens(user_prompt)
        tool_schema_tokens = self._tool_schema_estimated_tokens(state)
        native_tokens = state.get("_prompt_tool_tokens", 0)
        total = system_tokens + user_tokens + tool_schema_tokens + native_tokens
        pressure = calculate_context_pressure(total)
        diagnostic = {
            "phase": phase,
            "input_budget": state.get("effective_input_budget", default_context_budget().available_prompt_tokens),
            "estimated_prompt_tokens": total,
            "system_tokens": system_tokens,
            "user_context_tokens": user_tokens,
            "tool_schema_tokens": tool_schema_tokens,
            "native_tool_message_tokens": native_tokens,
            "pressure": pressure.as_dict(),
        }
        state["prompt_diagnostics"] = [*(state.get("prompt_diagnostics") or []), diagnostic]
        return total

    def _tool_schema_estimated_tokens(self, state: ConversationState) -> int:
        total = 0
        for tool in (state.get("tools") or {}).values():
            total += estimate_tokens(str(getattr(tool, "name", "")))
            total += estimate_tokens(str(getattr(tool, "description", "")))
            args_schema = getattr(tool, "args_schema", None)
            try:
                schema = args_schema.model_json_schema() if args_schema else {}
            except (AttributeError, TypeError, ValueError):
                schema = {}
            total += estimate_tokens(json.dumps(schema, ensure_ascii=False, default=str))
        return total

    def _record_model_usage(
        self,
        state: ConversationState,
        response: Any,
        *,
        phase: str,
        estimated_prompt_tokens: int,
    ) -> None:
        usage = self._normalize_model_usage(response)
        usage.update(
            {
                "phase": phase,
                "estimated_prompt_tokens": estimated_prompt_tokens,
                "source": "provider" if usage.get("input_tokens") is not None else "estimate",
            }
        )
        if usage.get("input_tokens") is None:
            usage["input_tokens"] = estimated_prompt_tokens
        if usage.get("total_tokens") is None:
            usage["total_tokens"] = int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)
        state["model_usage"] = [*(state.get("model_usage") or []), usage]

    def _normalize_model_usage(self, response: Any) -> dict[str, Any]:
        raw = getattr(response, "usage_metadata", None)
        if raw is not None and not isinstance(raw, dict) and hasattr(raw, "model_dump"):
            raw = raw.model_dump()
        raw = raw if isinstance(raw, dict) else {}
        response_metadata = getattr(response, "response_metadata", None)
        response_metadata = response_metadata if isinstance(response_metadata, dict) else {}
        token_usage = response_metadata.get("token_usage") or response_metadata.get("usage") or {}
        token_usage = token_usage if isinstance(token_usage, dict) else {}
        input_details = raw.get("input_token_details") or {}
        input_details = input_details if isinstance(input_details, dict) else {}
        return {
            "input_tokens": raw.get("input_tokens", token_usage.get("prompt_tokens")),
            "output_tokens": raw.get("output_tokens", token_usage.get("completion_tokens")),
            "total_tokens": raw.get("total_tokens", token_usage.get("total_tokens")),
            "cache_read_input_tokens": input_details.get("cache_read", token_usage.get("cache_read_input_tokens", 0)),
            "cache_creation_input_tokens": input_details.get("cache_creation", token_usage.get("cache_creation_input_tokens", 0)),
            "model": response_metadata.get("model_name") or settings.llm_model,
        }

    def _runtime_metadata(self, state: ConversationState) -> dict[str, Any]:
        return {
            "model_usage": state.get("model_usage") or [],
            "context_diagnostics": {
                "prompt_calls": state.get("prompt_diagnostics") or [],
                "runtime_tool_context": state.get("runtime_context_stats") or {},
                "reactive_overflow_retry": bool(state.get("context_overflow_recovery_attempted")),
            },
        }

    async def _fallback_answer(self, state: ConversationState) -> str:
        return await self._final_from_observations(state)

    def _history_messages(self, context: dict[str, Any]) -> list[dict[str, str]]:
        raw_messages = context.get("server_messages") or context.get("messages") or []
        if not isinstance(raw_messages, list):
            return []
        messages: list[dict[str, str]] = []
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        return messages

    def _server_context(self, context: dict[str, Any]) -> str:
        value = context.get("server_context")
        return str(value) if value else ""

    def _registered_skills_context(self, context: dict[str, Any]) -> str:
        value = context.get("registered_skills")
        return str(value) if value else "当前没有注册 RepoPilot 技能。"

    def _activate_skills(self, message: str, context: dict[str, Any]) -> list[dict[str, Any]]:
        registry = context.get("_skill_registry")
        if not isinstance(registry, SkillRegistry):
            return []
        requested_name = context.get("requested_skill") or context.get("skill_name")
        activations = registry.activate(
            message,
            requested_name=str(requested_name).strip() if requested_name else None,
        )
        return [activation.model_dump(mode="json") for activation in activations]

    def _active_skills(self, context: dict[str, Any]) -> list[dict[str, Any]]:
        skills = context.get("active_skills") or []
        return [item for item in skills if isinstance(item, dict)] if isinstance(skills, list) else []

    def _active_skill_prompt(self, context: dict[str, Any]) -> str:
        skills = self._active_skills(context)
        if not skills:
            return "本轮尚未加载Skill协调说明；仅保留目录，必要时调用skills.load。"
        blocks = []
        for skill in skills:
            resources = skill.get("resources") if isinstance(skill.get("resources"), list) else []
            resource_sections = []
            for resource in resources:
                if not isinstance(resource, dict) or not str(resource.get("content") or "").strip():
                    continue
                resource_sections.append(f"### 资源：{resource.get('path')}\n{resource.get('content')}")
            resource_text = "\n\n随正文加载的引用资源：\n" + "\n\n".join(resource_sections) if resource_sections else ""
            blocks.append(
                f"## {skill.get('skill_title')} ({skill.get('skill_name')} v{skill.get('skill_version')})\n"
                f"激活方式：{skill.get('activation_mode')}；原因：{skill.get('activation_reason')}\n"
                f"建议工具（不授予权限）：{', '.join(str(item) for item in skill.get('tools') or []) or '无'}\n"
                f"领域输出参考：{skill.get('output_contract')}；安全级别：{skill.get('safety_level')}\n\n"
                f"{str(skill.get('instructions') or '').strip()}"
                f"{resource_text}"
            )
        return clip_to_token_budget("\n\n".join(blocks), 6000, suffix="\n[Skill 协调说明因上下文预算被截断]")

    def _record_skill_usage(self, state: ConversationState) -> None:
        for skill in self._active_skills(state.get("context") or {}):
            related = [event for event in state.get("agent_events") or []
                       if event.get("type") in {"tool_use", "tool_result"}
                       and event.get("tool_name") in (skill.get("tools") or [])]
            self._append_agent_event(state, "skill_usage", {
                "skill_name": skill.get("skill_name"), "skill_version": skill.get("skill_version"),
                "skill_instruction_digest": skill.get("instruction_digest"),
                "skill_audience": "coordinator", "activation_mode": skill.get("activation_mode"),
                "instructions_loaded": True,
                "observed_tools": list(dict.fromkeys(e["tool_name"] for e in related)),
                "task_validation": "not_evaluated_here",
            })

    def _skill_event_metadata(self, tool_name: str, state: ConversationState) -> dict[str, Any]:
        context = state.get("context") or {}
        active = self._active_skills(context)
        selected = next((skill for skill in active if skill.get("entrypoint") == tool_name), None)
        if selected is None:
            selected = next((skill for skill in active if tool_name in (skill.get("tools") or [])), None)
        if selected is not None:
            return {
                "skill_name": selected.get("skill_name"),
                "skill_title": selected.get("skill_title"),
                "skill_version": selected.get("skill_version"),
                "skill_steps": selected.get("workflow_steps") or [],
                "skill_activation_mode": selected.get("activation_mode"),
                "skill_activation_reason": selected.get("activation_reason"),
                "skill_instruction_digest": selected.get("instruction_digest"),
            }
        mapping = context.get("skill_trace_by_tool") or {}
        if not isinstance(mapping, dict):
            return {}
        metadata = mapping.get(tool_name)
        if not isinstance(metadata, dict):
            return {}
        return {
            key: value
            for key, value in metadata.items()
            if key in {"skill_name", "skill_title", "skill_version", "skill_steps"}
        }

    def _team_assignment_context(self, context: dict[str, Any]) -> str:
        members = self._team_members(context)
        if not members:
            return "team_members: []（当前仓库还没有配置 RepoPilot 团队成员。）"
        return "team_members: " + json.dumps(members, ensure_ascii=False)

    def _team_members(self, context: dict[str, Any]) -> list[dict[str, str]]:
        raw_members = context.get("team_members") or []
        if not isinstance(raw_members, list):
            return []
        members: list[dict[str, str]] = []
        for member in raw_members:
            if not isinstance(member, dict):
                continue
            name = str(member.get("name") or "").strip()
            if not name:
                continue
            members.append(
                {
                    "name": name,
                    "role": str(member.get("role") or "").strip(),
                    "strengths": str(member.get("strengths") or "").strip(),
                    "techStack": str(member.get("techStack") or member.get("tech_stack") or "").strip(),
                }
            )
        return members[:20]

    def _bounded_observation(self, observation: dict[str, Any], max_tokens: int) -> dict[str, Any]:
        result = dict(observation)
        text = str(result.get("answer_preview") or result.get("answer") or result.get("content") or "")
        page_key = "tool_output_page" if "tool_output_page" in result else "page"
        page = result.get(page_key)
        if isinstance(page, dict):
            # Preserve exact whitespace and offsets: no strip() or ellipsis in a page.
            clipped = text
            while clipped and estimate_tokens(clipped) > max_tokens:
                clipped = clipped[:max(0, len(clipped) - max(1, len(clipped) // 10))]
            page = dict(page)
            page["next_offset"] = int(page["offset"]) + len(clipped)
            page["has_more"] = page["next_offset"] < int(page["total_chars"])
            result[page_key] = page
        else:
            clipped = clip_to_token_budget(text, max_tokens)
        result["answer_preview"] = clipped
        return result

    def _summarize_observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        answer = str(observation.get("answer") or "")
        analysis = observation.get("analysis")
        analysis_metadata = {
            key: analysis[key] for key in ("analysis_source", "degraded", "analysis_notice", "analysis_diagnostics") if key in analysis
        } if isinstance(analysis, dict) else {}
        budget = default_context_budget()
        limit = budget.tool_observation_tokens if str(observation.get("route") or "").startswith("workspace_") else max(300, budget.tool_observation_tokens // 3)
        preview = self._bounded_observation(
            {"answer_preview": answer, **{key: observation[key] for key in ("page", "tool_output_page") if observation.get(key)}},
            limit,
        )
        return {
            **preview,
            **analysis_metadata,
            **{key: observation[key] for key in ("reused", "canonical_target", "error_kind", "retryable") if key in observation},
            "route": observation.get("route"),
            "compression": {
                "mode": "tool_observation_budget",
                "original_estimated_tokens": estimate_tokens(answer),
                "compressed_estimated_tokens": estimate_tokens(preview["answer_preview"]),
                "budget_tokens": limit,
            },
            "citations_count": len(observation.get("citations", [])),
        }

    def _initial_evaluation_trace(self, message: str, context: dict[str, Any]) -> dict[str, Any]:
        evidence = context.get("evidence") if isinstance(context.get("evidence"), list) else []
        contexts: list[str] = []
        sources: list[dict[str, Any]] = []
        for item in evidence:
            if not isinstance(item, dict):
                continue
            rendered_context = self._render_evaluation_context(item)
            if rendered_context:
                contexts.append(rendered_context)
            sources.append(
                {
                    "id": str(item.get("id") or ""),
                    "source_id": str(item.get("source_id") or ""),
                    "source_type": str(item.get("source_type") or ""),
                    "title": str(item.get("title") or ""),
                    "score": item.get("score"),
                }
            )
        retrievals = []
        if contexts or sources:
            retrievals.append(
                {
                    "stage": "prefetch",
                    "query": message,
                    "contexts": contexts,
                    "sources": sources,
                }
            )
        return {
            "target": "ChatAgent",
            "retrievals": retrievals,
            "tool_observations": [],
        }

    def _capture_evaluation_observation(
        self,
        state: ConversationState,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        observation: dict[str, Any],
    ) -> None:
        if not (state.get("context") or {}).get("evaluation_mode"):
            return
        trace = dict(state.get("evaluation_trace") or {})
        tool_observations = list(trace.get("tool_observations") or [])
        tool_observations.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "status": "error"
                if any(
                    call.get("status") == "error"
                    for call in observation.get("tool_calls", [])
                    if isinstance(call, dict)
                )
                else "success",
                "content": str(observation.get("answer") or ""),
            }
        )
        trace["tool_observations"] = tool_observations

        raw_sources = observation.get("retrieval_results")
        sources = [dict(item) for item in raw_sources if isinstance(item, dict)] if isinstance(raw_sources, list) else []
        contexts = [self._render_evaluation_context(item) for item in sources]
        contexts = [item for item in contexts if item]
        if not contexts:
            contexts = [
                str(item).strip()
                for item in observation.get("retrieved_contexts", [])
                if str(item).strip()
            ]
        if tool_name == "rag.search_similar_documents" or contexts or sources:
            retrievals = list(trace.get("retrievals") or [])
            retrievals.append(
                {
                    "stage": "agent_tool",
                    "query": str(arguments.get("query") or arguments.get("message") or ""),
                    "contexts": contexts,
                    "sources": sources,
                }
            )
            trace["retrievals"] = retrievals
        state["evaluation_trace"] = trace

    @staticmethod
    def _render_evaluation_context(item: dict[str, Any]) -> str:
        """Render the same title/source/snippet evidence shape shown to ChatAgent."""

        source_type = str(item.get("source_type") or "").strip()
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("snippet") or item.get("content") or "").strip()
        heading = " ".join(part for part in ([f"[{source_type}]" if source_type else "", title]) if part)
        if heading and snippet:
            return f"{heading}: {snippet}"
        return heading or snippet

    def _evaluation_result(self, state: ConversationState) -> dict[str, Any]:
        if not (state.get("context") or {}).get("evaluation_mode"):
            return {}
        trace = dict(state.get("evaluation_trace") or {})
        contexts: list[str] = []
        seen: set[str] = set()
        for retrieval in trace.get("retrievals") or []:
            if not isinstance(retrieval, dict):
                continue
            for item in retrieval.get("contexts") or []:
                text = str(item).strip()
                if text and text not in seen:
                    seen.add(text)
                    contexts.append(text)
        trace["retrieved_contexts"] = contexts
        trace["agent_events"] = self._tool_event_transcript(state)
        return {"evaluation_trace": trace}

    def _message_content(self, message: BaseMessage) -> str:
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("content") or ""))
            return "".join(parts)
        return str(content or "")

    async def _stream_answer(self, answer: str) -> AsyncIterator[dict[str, Any]]:
        for part in self._chunk_text(answer):
            yield self._event("delta", {"content": part})

    def _chunk_text(self, text: str, size: int = 36) -> list[str]:
        if not text:
            return []
        return [text[index : index + size] for index in range(0, len(text), size)]

    def _event(self, event: str, data: dict[str, Any]) -> dict[str, Any]:
        return {"event": event, "data": data}


def encode_sse(event: dict[str, Any]) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
