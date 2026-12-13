"""Unit tests for the deterministic pieces: salary, dedupe, relevance, Adzuna client."""

from __future__ import annotations

import dataclasses

import httpx

from talent_scout import adzuna, analysis
from talent_scout.memory import get_prefs, load_store, save_store, update_prefs


def _p(**kw):
    base = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore",
            "created": "2026-12-01T00:00:00Z", "salary_min": None, "salary_max": None,
            "salary_is_predicted": False}
    return {**base, **kw}


def test_annualise_handles_hourly_monthly_annual():
    assert analysis.annualise(30, "USD") == (30 * 2080, "hourly")
    assert analysis.annualise(5_000, "USD") == (60_000, "monthly")
    assert analysis.annualise(90_000, "USD") == (90_000, "annual")
    assert analysis.annualise(50_000, "INR") == (600_000, "monthly")


def test_predicted_and_missing_salaries_are_not_disclosed():
    posts = [_p(salary_min=100_000, salary_max=120_000),
             _p(id="2", salary_min=90_000, salary_max=90_000, salary_is_predicted=True),
             _p(id="3")]
    comp = analysis.compensation(posts, "USD")
    assert comp["postings_with_disclosed_pay"] == 1
    assert comp["share_disclosing_pay"] == round(1 / 3, 3)
    assert comp["median"] == 110_000


def test_no_salary_at_all_gives_no_median():
    comp = analysis.compensation([_p(), _p(id="2")], "USD")
    assert "median" not in comp and comp["share_disclosing_pay"] == 0


def test_dedupe_by_id_and_by_title_company_location():
    posts = [_p(), _p(), _p(id="9", title="Data  Analyst!"), _p(id="10", company="Other")]
    assert [p["id"] for p in analysis.dedupe(posts)] == ["1", "10"]


def test_relevance_filter():
    assert analysis.is_relevant(_p(title="Senior Data Analyst"), ["Data Analyst"])
    assert not analysis.is_relevant(_p(title="Data Entry Operator"), ["Data Analyst"])


def test_confidence_thresholds():
    assert analysis.confidence_for(30) == "High"
    assert analysis.confidence_for(29) == "Medium"
    assert analysis.confidence_for(9) == "Low"


def test_adzuna_missing_credentials_returns_error(monkeypatch):
    monkeypatch.setattr(adzuna, "SETTINGS", type("S", (), {"adzuna_app_id": "", "adzuna_app_key": ""})())
    posts, err = adzuna.search("x", "in")
    assert posts == [] and "credentials" in err


def test_adzuna_retries_on_timeout_and_429(monkeypatch):
    monkeypatch.setattr(adzuna, "SETTINGS", dataclasses.replace(adzuna.SETTINGS, adzuna_app_id="a", adzuna_app_key="b", adzuna_max_calls_per_run=10))
    monkeypatch.setattr(adzuna.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def fake_get(url, params, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow")
        if calls["n"] == 2:
            return httpx.Response(429)
        return httpx.Response(200, json={"results": [{"id": 5, "title": "Data Analyst",
                                                      "company": {"display_name": "Acme"}}]})

    monkeypatch.setattr(adzuna.httpx, "get", fake_get)
    posts, err = adzuna.search("data analyst", "in")
    assert err == "" and len(posts) == 1 and posts[0]["company"] == "Acme"
    assert calls["n"] == 3


def test_adzuna_gives_up_cleanly(monkeypatch):
    monkeypatch.setattr(adzuna, "SETTINGS", dataclasses.replace(adzuna.SETTINGS, adzuna_app_id="a", adzuna_app_key="b", adzuna_max_calls_per_run=10))
    monkeypatch.setattr(adzuna.time, "sleep", lambda s: None)
    monkeypatch.setattr(adzuna.httpx, "get", lambda url, params, timeout: httpx.Response(503))
    posts, err = adzuna.search("data analyst", "in")
    assert posts == [] and "gave up" in err


def test_memory_store_persists_to_disk(tmp_path):
    path = tmp_path / "memory.json"
    s1 = load_store(path)
    update_prefs(s1, "u1", currency="INR", country_code="in")
    save_store(s1, path)
    s2 = load_store(path)
    assert get_prefs(s2, "u1") == {"currency": "INR", "country_code": "in"}


def test_employer_name_variants_count_once():
    assert analysis.employer_key("Oracle Corporation") == analysis.employer_key("Oracle")
    assert analysis.employer_key("Acme Pvt. Ltd.") == analysis.employer_key("ACME")
    posts = [{"company": c, "created": ""} for c in ["Oracle"] * 3 + ["Oracle Corporation"] * 2 + ["Elastic"]]
    d = analysis.demand(posts)
    assert d["distinct_employers"] == 2
    assert d["top_employers"][0] == {"employer": "Oracle", "postings": 5}


def test_remembered_currency_does_not_leak_across_countries(monkeypatch):
    from langgraph.store.memory import InMemoryStore

    from talent_scout import llm, nodes
    from talent_scout.schemas import ParsedRequest

    store = InMemoryStore()
    update_prefs(store, "u", currency="INR", country_code="in")
    parsed = ParsedRequest(role="Software Engineer", location="Austin, Texas", country_code="us",
                           is_clear=True)
    monkeypatch.setattr(llm, "structured", lambda schema, system, user: parsed)
    out = nodes.intake({"request": "Software Engineer, Austin", "user_id": "u"}, store)
    assert out["currency"] == "USD"
    assert not any("INR" in a for a in out["assumptions"])
