"""End-to-end graph tests with the LLM and Adzuna faked (no network, no keys)."""

from __future__ import annotations

from talent_scout import llm
from talent_scout.memory import get_prefs
from talent_scout.schemas import BriefDraft, MarketBrief

from .conftest import Runner
from .fakes import FakeAdzuna, FakeToolModel


def test_clear_request_goes_straight_through(fake_llm, fake_adzuna, runner):
    assert runner.start("Data Analyst, Bangalore") is None  # no pause at all
    v = runner.values
    brief = MarketBrief.model_validate(v["brief"])  # output matches the schema
    assert brief.run_notes.questions_and_answers == []
    assert v.get("broaden_retries", 0) == 0
    assert "Data Entry Operator" not in {p["title"] for p in v["analysis_postings"]}
    assert "# Talent Market Brief" in v["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes(fake_llm, fake_adzuna, runner):
    pause = runner.start("Engineer, Texas")
    assert pause["type"] == "clarify"
    assert 1 <= len(pause["questions"]) <= 3
    assert runner.resume(["Software engineer", "Austin"]) is None
    v = runner.values
    assert v["role"] == "Software Engineer" and v["location"] == "Austin"
    qa = v["brief"]["run_notes"]["questions_and_answers"]
    assert [x["answer"] for x in qa] == ["Software engineer", "Austin"]


def test_vague_answers_stop_after_max_rounds(fake_llm, fake_adzuna, runner):
    assert runner.start("Engineer, Texas")["type"] == "clarify"
    assert runner.resume(["maybe", "maybe"])["type"] == "clarify"  # still vague: asks again
    assert runner.resume("maybe") is None                          # cap reached: proceeds
    v = runner.values
    assert v["clarify_rounds"] == 2
    assert any("software engineer" in a.lower() for a in v["assumptions"])


def test_plan_approval_pause_accepts_free_text_edit(fake_llm, fake_adzuna, runner):
    pause = runner.start("Data Analyst, Bangalore", auto_approve=False)
    assert pause["type"] == "approve_plan"
    assert runner.resume("only the last two weeks please") is None
    v = runner.values
    assert v["plan"]["max_days_old"] == 14
    assert "edited" in v["plan_review"]


def test_plan_approval_plain_yes(fake_llm, fake_adzuna, runner):
    runner.start("Data Analyst, Bangalore", auto_approve=False)
    assert runner.resume("yes") is None
    assert runner.values["plan_review"].startswith("Approved")


def test_niche_role_broadens_twice_then_reports_shortfall(fake_llm, monkeypatch, runner):
    from talent_scout import adzuna
    few = FakeAdzuna(per_query=3)
    monkeypatch.setattr(adzuna, "search", few.search)
    assert runner.start("Underwater Basket Weaver, Pune") is None
    v = runner.values
    assert v["broaden_retries"] == 2
    assert "Only" in v["search_shortfall"]
    assert few.calls[-1]["where"] == ""             # retry 2 searched the whole country
    assert all(i["confidence"] == "Low" for i in v["brief"]["insights"])


def test_large_result_set_is_analysed_in_parallel_batches(fake_llm, monkeypatch, runner):
    from talent_scout import adzuna
    big = FakeAdzuna(per_query=200)
    monkeypatch.setattr(adzuna, "search", big.search)
    runner.start("Data Analyst, Bangalore")
    v = runner.values
    n = len(v["analysis_postings"])
    assert n > 200
    assert len(v["batch_results"]) >= 4                      # one Send per batch
    assert sorted(b["batch_index"] for b in v["batch_results"]) == list(range(len(v["batch_results"])))
    assert v["brief"]["run_notes"]["postings_analysed"] == n


def test_api_errors_do_not_crash(fake_llm, monkeypatch, runner):
    from talent_scout import adzuna
    broken = FakeAdzuna(error="Adzuna 'x' page 1: HTTP 429")
    monkeypatch.setattr(adzuna, "search", broken.search)
    assert runner.start("Data Analyst, Bangalore") is None
    v = runner.values
    assert v["brief"]["run_notes"]["postings_analysed"] == 0
    assert any("429" in e for e in v["brief"]["run_notes"]["errors"])
    assert v["brief"]["recommendations"]["salary_band"]["low"] is None


def test_model_making_no_tool_calls_falls_back_to_direct_search(fake_llm, fake_adzuna, monkeypatch, runner):
    monkeypatch.setattr(llm, "tool_model", lambda tools: FakeToolModel(no_calls=True))
    runner.start("Data Analyst, Bangalore")
    assert len(fake_adzuna.calls) >= 2
    assert runner.values["relevant_count"] > 0


def test_brief_llm_failure_uses_fallback(fake_llm, fake_adzuna, runner):
    fake_llm.fail_on = {BriefDraft}
    runner.start("Data Analyst, Bangalore")
    notes = runner.values["brief"]["run_notes"]
    assert any("brief LLM failed" in e for e in notes["errors"])


def test_confidence_and_counts_are_enforced_in_code(fake_llm, fake_adzuna, runner):
    runner.start("Data Analyst, Bangalore")
    b = runner.values["brief"]
    n = b["run_notes"]["postings_analysed"]
    for ins in b["insights"]:
        assert ins["supporting_postings"] <= n             # "Overclaimed" was capped
        expected = "High" if ins["supporting_postings"] >= 30 else "Medium" if ins["supporting_postings"] >= 10 else "Low"
        assert ins["confidence"] == expected
    comp = b["market_facts"]["compensation"]
    band = b["recommendations"]["salary_band"]
    assert (band["low"], band["high"]) == (comp["p25"], comp["p75"])


def test_skill_variants_merge_and_count_once_per_posting(fake_llm, fake_adzuna, runner):
    runner.start("Data Analyst, Bangalore")
    skills = {s["skill"]: s["postings"] for s in runner.values["market_facts"]["skills"]["top_skills"]}
    n = len(runner.values["analysis_postings"])
    assert "Postgres" not in skills and "PostgreSQL" in skills
    assert skills["SQL"] == n                          # every posting, counted once each
    assert skills["PostgreSQL"] <= n                   # 'Postgres' + 'PostgreSQL' in one posting = 1


def test_preferences_are_remembered_across_runs(fake_llm, fake_adzuna):
    r1 = Runner()
    r1.start("Data Analyst, Bangalore", user_id="csm-1")
    prefs = get_prefs(r1.store, "csm-1")
    assert prefs["currency"] == "INR" and prefs["country_code"] == "in"
    r2 = Runner(store=r1.store)                         # new thread, same store
    r2.start("Data Analyst, Bangalore", user_id="csm-1")
    assert r2.values["remembered_prefs"]["currency"] == "INR"


def test_budget_skips_become_one_run_note(fake_llm, fake_adzuna, runner, monkeypatch):
    from talent_scout import adzuna

    real = fake_adzuna.search

    def limited(what, country, where="", max_days_old=30, pages=1):
        if what != "Data Analyst":
            return [], f"Adzuna '{what}' page 1: call budget for this run used up"
        return real(what, country, where, max_days_old, pages)

    monkeypatch.setattr(adzuna, "search", limited)
    runner.start("Data Analyst, Bangalore")
    errors = runner.values["errors"]
    budget = [e for e in errors if "budget" in e]
    assert len(budget) >= 1 and all("not fully searched" in e for e in budget)


def test_thin_search_still_broadens_within_call_budget(fake_llm, runner, monkeypatch):
    """A niche role: every page returns few postings. The first fetch must not
    spend the whole budget, so both broaden retries still get a call."""
    import dataclasses

    import httpx

    from talent_scout import adzuna

    monkeypatch.setattr(adzuna, "SETTINGS", dataclasses.replace(
        adzuna.SETTINGS, adzuna_app_id="a", adzuna_app_key="b", adzuna_max_calls_per_run=4))
    counter = {"n": 0}

    def thin_page(url, params, timeout):
        counter["n"] += 1
        return httpx.Response(200, json={"results": [
            {"id": f"{counter['n']}-{i}", "title": "Data Analyst", "company": {"display_name": f"C{i}"}}
            for i in range(3)]})

    monkeypatch.setattr(adzuna.httpx, "get", thin_page)
    runner.start("Data Analyst, Bangalore")
    v = runner.values
    assert v["broaden_retries"] == 2
    assert counter["n"] <= 4


def test_clarify_pause_offers_clickable_options_and_search_log_is_kept(fake_llm, fake_adzuna, runner):
    pause = runner.start("Engineer, Texas")
    assert pause["type"] == "clarify"
    assert pause["options"][0] == ["Software", "Civil", "Mechanical"]
    assert len(pause["options"]) == len(pause["questions"])
    runner.resume(["Software", "Austin"])
    log = runner.values["search_log"]
    assert log and all({"args", "returned", "error", "decided_by"} <= set(e) for e in log)
    assert log[0]["decided_by"] == "model" and log[0]["args"]["what"]


def test_every_cited_source_is_an_analysed_posting_with_a_link(fake_llm, fake_adzuna, runner):
    runner.start("Data Analyst, Bangalore")
    v = runner.values
    b = v["brief"]
    analysed = {p["id"]: p for p in v["analysis_postings"]}
    assert b["sources"], "the brief should cite postings"
    assert [s["n"] for s in b["sources"]] == list(range(1, len(b["sources"]) + 1))
    for s in b["sources"]:
        assert s["id"] in analysed                     # never a posting we did not analyse
        assert s["url"] == analysed[s["id"]]["url"] and s["url"].startswith("https://")
    # every number used anywhere in the brief points at a listed source
    def nums(x):
        if isinstance(x, int):
            yield x
        elif isinstance(x, dict):
            for y in x.values(): yield from nums(y)
        elif isinstance(x, list):
            for y in x: yield from nums(y)
    used = set(nums(b["citations"]))
    assert used and used <= {s["n"] for s in b["sources"]}
    assert b["citations"]["salary_band"], "the salary band cites postings that disclose pay"


def test_markdown_and_csv_carry_the_citations(fake_llm, fake_adzuna, runner):
    import csv, io
    from talent_scout import citations
    runner.start("Data Analyst, Bangalore")
    v = runner.values
    b, md = v["brief"], v["brief_markdown"]
    assert "## Sources" in md
    for s in b["sources"]:
        assert s["url"] in md and f'id="source-{s["n"]}"' in md
    assert "](#source-" in md                          # claims link to their sources
    rows = list(csv.DictReader(io.StringIO(citations.sources_csv(v["analysis_postings"], b["sources"], "INR"))))
    assert len(rows) == len(v["analysis_postings"])     # every analysed posting, with its link
    cited = [r for r in rows if r["cited_as"]]
    assert [int(r["cited_as"]) for r in cited] == [s["n"] for s in b["sources"]]
    assert all(r["url"].startswith("https://") for r in rows)
