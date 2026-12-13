"""Every LLM call in the agent goes through the two helpers in this file.

Reliability layers, from the inside out:
1. The Anthropic client retries transient HTTP errors itself (max_retries).
2. `method="json_schema"` uses Claude's structured outputs: the response is
   constrained to the Pydantic schema, then validated by Pydantic.
3. `.with_retry(...)` re-asks once more if parsing/validation still fails.
4. `.with_fallbacks([...])` switches to a second model if the main one keeps
   failing (malformed output, refusal, overload).

Note on the model: Claude Opus 5.5 rejects *forced* tool choice, which is how
LangChain's default `function_calling` structured output works. That's why we
use `json_schema` mode here.

Backend: with LLM_BACKEND=agent_sdk (the default when no ANTHROPIC_API_KEY is
set) `_chat` returns `ChatClaudeAgentSDK` instead, which runs Claude through
the Claude Agent SDK and the local Claude Code login. It implements the same
`with_structured_output` / `bind_tools` interface, so nothing below changes.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from .config import SETTINGS

T = TypeVar("T", bound=BaseModel)


@lru_cache(maxsize=4)
def _chat(model: str):
    if SETTINGS.resolved_backend == "agent_sdk":
        from .agent_sdk_chat import ChatClaudeAgentSDK

        return ChatClaudeAgentSDK(model=model, effort=SETTINGS.llm_effort)
    return ChatAnthropic(
        model=model,
        max_tokens=16000,
        max_retries=2,
        timeout=180,
        effort=SETTINGS.llm_effort,
    )


def _structured_runnable(schema: type[T]) -> Runnable:
    primary = _chat(SETTINGS.llm_model).with_structured_output(schema, method="json_schema")
    fallback = _chat(SETTINGS.llm_fallback_model).with_structured_output(schema, method="json_schema")
    return primary.with_retry(stop_after_attempt=2).with_fallbacks([fallback.with_retry(stop_after_attempt=2)])


def structured(schema: type[T], system: str, user: str) -> T:
    """One LLM call whose answer is parsed into `schema`."""
    runnable = _structured_runnable(schema)
    return runnable.invoke([SystemMessage(system), HumanMessage(user)])


def tool_model(tools: list) -> Runnable:
    """A chat model with tools bound. The model decides whether/how to call them."""
    primary = _chat(SETTINGS.llm_model).bind_tools(tools)
    fallback = _chat(SETTINGS.llm_fallback_model).bind_tools(tools)
    return primary.with_fallbacks([fallback])
