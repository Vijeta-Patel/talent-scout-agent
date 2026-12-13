"""A LangChain chat model that runs Claude through the Claude Agent SDK.

Why this exists: the Agent SDK drives the locally installed Claude Code CLI,
so it can authenticate with a Claude Code login instead of an
ANTHROPIC_API_KEY. Wrapping it as a LangChain `BaseChatModel` means the rest
of the agent (graph, nodes, `@tool`, `with_structured_output`) is unchanged:
`llm.py` just picks this class instead of `ChatAnthropic`.

How each LangChain feature maps onto the SDK:
- Plain call: one `query()` with no built-in tools; the reply text becomes an
  `AIMessage`.
- `with_structured_output(Schema)`: the SDK's `output_format` (JSON schema
  constrained output); the result is validated by Pydantic.
- `bind_tools([...])`: the model returns its tool decisions as structured
  output (`tool_calls: [{name, args}]`) constrained to the tools' own argument
  schemas. We turn that into a normal `AIMessage.tool_calls`, so the fetch
  node runs the LangChain `@tool` exactly as it does with `ChatAnthropic`.
  The model still decides which searches to run; only the wire format differs
  from native tool use (see docs/ARCHITECTURE.md).

Isolation: every call passes `tools=[]` (no file/bash tools for the model)
and `setting_sources=[]` (no CLAUDE.md or user settings leak into prompts).
Each call is stateless; the whole message history is rendered into the prompt.
"""

from __future__ import annotations

import copy
import json
import uuid
from typing import Any, Sequence

import anyio
from claude_agent_sdk import ClaudeAgentOptions, ProcessError, ResultMessage, query
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel


class AgentSDKError(RuntimeError):
    """The SDK run ended in an error or without the expected output."""


def _strict(schema: dict[str, Any]) -> dict[str, Any]:
    """Structured outputs want closed objects: set additionalProperties=false everywhere."""
    schema = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node.setdefault("additionalProperties", False)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    return schema


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _render(messages: Sequence[BaseMessage]) -> tuple[str, str]:
    """Split LangChain messages into (system prompt, user prompt)."""
    system = "\n\n".join(_text(m.content) for m in messages if isinstance(m, SystemMessage))
    rest = [m for m in messages if not isinstance(m, SystemMessage)]
    if len(rest) == 1 and isinstance(rest[0], HumanMessage):
        return system, _text(rest[0].content)

    parts = ["Conversation so far (oldest first). Reply as the assistant to the latest turn."]
    for m in rest:
        if isinstance(m, HumanMessage):
            parts.append(f"[user]\n{_text(m.content)}")
        elif isinstance(m, AIMessage):
            calls = [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
            body = _text(m.content)
            if calls:
                body = f"{body}\ntool_calls: {json.dumps(calls)}".strip()
            parts.append(f"[assistant]\n{body}")
        elif isinstance(m, ToolMessage):
            parts.append(f"[tool result]\n{_text(m.content)}")
    return system, "\n\n".join(parts)


class ChatClaudeAgentSDK(BaseChatModel):
    model: str = "claude-opus-5-5"
    effort: str | None = "medium"
    timeout: float = 300.0
    max_turns: int = 4
    bound_tools: list[dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "claude-agent-sdk"

    # --- the one place that talks to the SDK -------------------------------
    def _run(self, system: str, prompt: str, schema: dict[str, Any] | None) -> ResultMessage:
        options = ClaudeAgentOptions(
            model=self.model,
            system_prompt=system or None,
            tools=[],
            setting_sources=[],
            max_turns=self.max_turns,
            effort=self.effort,
            output_format={"type": "json_schema", "schema": _strict(schema)} if schema else None,
        )

        async def go() -> ResultMessage | None:
            result = None
            with anyio.fail_after(self.timeout):
                async for message in query(prompt=prompt, options=options):
                    if isinstance(message, ResultMessage):
                        result = message
            return result

        try:
            result = anyio.run(go)
        except ProcessError as exc:  # e.g. ResultError for a usage limit: keep the CLI's own message
            reason = getattr(exc, "result", None) or str(exc)
            status = getattr(exc, "api_error_status", None)
            raise AgentSDKError(f"Agent SDK run failed{f' (HTTP {status})' if status else ''}: {reason}") from exc
        if result is None or result.is_error:
            detail = (result.subtype, result.errors, result.result) if result else "no result"
            raise AgentSDKError(f"Agent SDK run failed: {detail}")
        if schema is not None and result.structured_output is None:
            raise AgentSDKError("Agent SDK returned no structured output")
        return result

    # --- LangChain interface ----------------------------------------------
    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        system, prompt = _render(messages)
        if not self.bound_tools:
            result = self._run(system, prompt, None)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=result.result or ""))])

        result = self._run(system + "\n\n" + self._tool_instructions(), prompt, self._tool_schema())
        out = result.structured_output
        calls = [
            {"name": c["name"], "args": c.get("args", {}), "id": f"call_{uuid.uuid4().hex[:12]}",
             "type": "tool_call"}
            for c in out.get("tool_calls", [])
        ]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=out.get("text", ""),
                                                                        tool_calls=calls))])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ChatClaudeAgentSDK":
        specs = [convert_to_openai_tool(t)["function"] for t in tools]
        return self.model_copy(update={"bound_tools": specs})

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> Runnable:
        # `method=` and friends are accepted for drop-in compatibility and ignored:
        # the SDK only has one structured-output mechanism.
        json_schema = schema.model_json_schema()

        def call(messages: Any) -> BaseModel:
            if isinstance(messages, str):
                messages = [HumanMessage(messages)]
            elif hasattr(messages, "to_messages"):
                messages = messages.to_messages()
            system, prompt = _render(messages)
            result = self._run(system, prompt, json_schema)
            return schema.model_validate(result.structured_output)

        return RunnableLambda(call)

    # --- tool-call emulation helpers ----------------------------------------
    def _tool_instructions(self) -> str:
        lines = ["You can call tools. To call one or more, list them in `tool_calls` with their "
                 "arguments; they run and you see the results on your next turn. When you need no "
                 "more tool calls, return an empty `tool_calls` list and put your final answer in "
                 "`text`.", "Available tools:"]
        for t in self.bound_tools:
            lines.append(f"- {t['name']}: {t.get('description', '')}")
        return "\n".join(lines)

    def _tool_schema(self) -> dict[str, Any]:
        variants = [
            {"type": "object",
             "properties": {"name": {"type": "string", "enum": [t["name"]]},
                            "args": t.get("parameters", {"type": "object", "properties": {}})},
             "required": ["name", "args"]}
            for t in self.bound_tools
        ]
        item = variants[0] if len(variants) == 1 else {"anyOf": variants}
        return {"type": "object",
                "properties": {"text": {"type": "string"},
                               "tool_calls": {"type": "array", "items": item}},
                "required": ["text", "tool_calls"]}
