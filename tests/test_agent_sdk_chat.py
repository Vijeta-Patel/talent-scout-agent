"""Offline tests for the Agent SDK adapter: `_run` is replaced, no CLI is started."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from talent_scout.agent_sdk_chat import AgentSDKError, ChatClaudeAgentSDK, _render, _strict
from talent_scout.config import Settings
from talent_scout.schemas import ParsedRequest
from talent_scout.tools import search_jobs


def _fake_run(output=None, text=""):
    seen = {}

    def run(self, system, prompt, schema):
        seen.update(system=system, prompt=prompt, schema=schema)
        return SimpleNamespace(structured_output=output, result=text)

    return run, seen


def test_strict_closes_every_object():
    s = _strict({"type": "object", "properties": {"a": {"type": "object", "properties": {}}}})
    assert s["additionalProperties"] is False
    assert s["properties"]["a"]["additionalProperties"] is False


def test_render_single_turn_and_history():
    system, prompt = _render([SystemMessage("sys"), HumanMessage("hello")])
    assert (system, prompt) == ("sys", "hello")

    ai = AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "x"}, "id": "1"}])
    _, prompt = _render([SystemMessage("sys"), HumanMessage("go"), ai, ToolMessage("3 found", tool_call_id="1")])
    assert "[assistant]" in prompt and '"what": "x"' in prompt and "[tool result]\n3 found" in prompt


def test_structured_output_is_validated(monkeypatch):
    out = {"role": "Data Analyst", "location": "Bangalore", "country_code": "in", "seniority": "",
           "work_mode": "", "currency": "INR", "is_clear": True, "questions": [], "assumptions": []}
    run, seen = _fake_run(output=out)
    monkeypatch.setattr(ChatClaudeAgentSDK, "_run", run)
    parsed = ChatClaudeAgentSDK().with_structured_output(ParsedRequest, method="json_schema").invoke(
        [SystemMessage("s"), HumanMessage("u")])
    assert isinstance(parsed, ParsedRequest) and parsed.role == "Data Analyst"
    assert seen["schema"]["title"] == "ParsedRequest"


def test_bound_tools_become_langchain_tool_calls(monkeypatch):
    run, seen = _fake_run(output={"text": "searching", "tool_calls": [
        {"name": "search_jobs", "args": {"what": "data analyst", "country": "in"}}]})
    monkeypatch.setattr(ChatClaudeAgentSDK, "_run", run)
    ai = ChatClaudeAgentSDK().bind_tools([search_jobs]).invoke([HumanMessage("find jobs")])
    assert ai.tool_calls[0]["name"] == "search_jobs"
    assert ai.tool_calls[0]["args"]["what"] == "data analyst"
    assert ai.tool_calls[0]["id"].startswith("call_")
    # the tool's own argument schema constrains the model's output
    assert seen["schema"]["properties"]["tool_calls"]["items"]["properties"]["args"]["properties"]["what"]
    assert "search_jobs" in seen["system"]


def test_errors_propagate_so_retry_and_fallback_can_act(monkeypatch):
    def boom(self, system, prompt, schema):
        raise AgentSDKError("failed")

    monkeypatch.setattr(ChatClaudeAgentSDK, "_run", boom)
    with pytest.raises(AgentSDKError):
        ChatClaudeAgentSDK().invoke("hi")


def test_backend_resolution(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BACKEND", "auto")
    assert Settings().resolved_backend == "agent_sdk"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert Settings().resolved_backend == "api"
    monkeypatch.setenv("LLM_BACKEND", "agent_sdk")
    assert Settings().resolved_backend == "agent_sdk"
