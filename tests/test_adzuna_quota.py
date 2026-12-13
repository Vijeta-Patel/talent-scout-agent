"""Quota protection in the Adzuna client. httpx is faked: no real calls."""

from __future__ import annotations

import dataclasses

import pytest

from talent_scout import adzuna


class FakeResp:
    status_code = 200

    def __init__(self, n):
        self._n = n

    def json(self):
        return {"results": [{"id": i, "title": "Data Analyst"} for i in range(self._n)]}


@pytest.fixture
def setup(monkeypatch, tmp_path):
    calls = []

    def fake_get(url, params, timeout):
        calls.append((url, params.get("what")))
        return FakeResp(50)

    settings = dataclasses.replace(adzuna.SETTINGS, adzuna_app_id="id", adzuna_app_key="key",
                                   adzuna_max_calls_per_run=3, adzuna_cache_hours=72)
    monkeypatch.setattr(adzuna, "SETTINGS", settings)
    monkeypatch.setattr(adzuna, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(adzuna.httpx, "get", fake_get)
    adzuna.reset_call_budget()
    return calls


def test_budget_stops_real_calls(setup):
    posts, err = adzuna.search("data analyst", "in", pages=4)
    assert len(setup) == 3 and len(posts) == 150
    assert "call budget" in err
    assert adzuna.budget_left() == 0


def test_cache_makes_repeat_searches_free(setup):
    adzuna.search("data analyst", "in", pages=2)
    assert len(setup) == 2
    adzuna.reset_call_budget()
    posts, err = adzuna.search("data analyst", "in", pages=2)
    assert len(setup) == 2  # served from cache
    assert len(posts) == 100 and err == "" and adzuna.calls_used() == 0


def test_cache_key_ignores_credentials(setup):
    p1 = adzuna._cache_path({"what": "x", "app_id": "a", "app_key": "b"}, "in", 1)
    p2 = adzuna._cache_path({"what": "x", "app_id": "c", "app_key": "d"}, "in", 1)
    assert p1 == p2
