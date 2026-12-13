from __future__ import annotations

import uuid

import pytest
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout import adzuna, llm
from talent_scout.graph import build_graph

from .fakes import FakeAdzuna, FakeLLM, FakeToolModel


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch, tmp_path):
    """Tests must never spend the real Adzuna quota or touch the real cache."""
    def blocked(*args, **kwargs):
        raise AssertionError("a test tried to make a real HTTP call")

    monkeypatch.setattr(adzuna.httpx, "get", blocked)
    monkeypatch.setattr(adzuna, "CACHE_DIR", tmp_path / "adzuna_cache")
    adzuna.reset_call_budget()


@pytest.fixture
def fake_llm(monkeypatch):
    f = FakeLLM()
    monkeypatch.setattr(llm, "structured", f.structured)
    monkeypatch.setattr(llm, "tool_model", lambda tools: FakeToolModel())
    return f


@pytest.fixture
def fake_adzuna(monkeypatch):
    f = FakeAdzuna()
    monkeypatch.setattr(adzuna, "search", f.search)
    return f


class Runner:
    """Drives the graph like a UI would: run, read interrupt, resume."""

    def __init__(self, store=None):
        self.store = store or InMemoryStore()
        self.graph = build_graph(store=self.store)
        self.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        self.pauses: list[dict] = []

    def start(self, request: str, auto_approve: bool = True, user_id: str = "tester"):
        self.graph.invoke({"request": request, "auto_approve_plan": auto_approve, "user_id": user_id}, self.config)
        return self.pending()

    def pending(self):
        snap = self.graph.get_state(self.config)
        if snap.interrupts:
            self.pauses.append(snap.interrupts[0].value)
            return snap.interrupts[0].value
        return None

    def resume(self, value):
        self.graph.invoke(Command(resume=value), self.config)
        return self.pending()

    @property
    def values(self):
        return self.graph.get_state(self.config).values


@pytest.fixture
def runner():
    return Runner()
