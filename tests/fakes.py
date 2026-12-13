"""Offline stand-ins for the LLM and the Adzuna API.

They let the whole graph run end to end in tests with no network and no keys:
the real routing, interrupts, Send fan-out, analysis and rendering all run;
only the two external services are replaced.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.messages import AIMessage

from talent_scout.schemas import (
    BatchSkills,
    BriefDraft,
    HiringOutlook,
    Insight,
    ParsedRequest,
    PlanReview,
    PostingSkills,
    SearchPlan,
    SkillAlias,
    SkillMerge,
)


class FakeLLM:
    """Answers each structured call based on the requested schema."""

    def __init__(self, fail_on: set[type] | None = None):
        self.fail_on = fail_on or set()
        self.calls: list[str] = []

    def structured(self, schema, system: str, user: str):
        self.calls.append(schema.__name__)
        if schema in self.fail_on:
            raise RuntimeError(f"simulated LLM failure for {schema.__name__}")
        return getattr(self, f"_{schema.__name__}")(user)

    # -- intake
    def _ParsedRequest(self, user: str) -> ParsedRequest:
        if "Engineer, Texas" in user:
            if "Q:" not in user:
                return ParsedRequest(role="Engineer", location="Texas", country_code="us", is_clear=False,
                                     questions=["Which kind of engineer: software, civil, or mechanical?",
                                                "All of Texas, or one city such as Austin or Houston?"],
                                     answer_options=[["Software", "Civil", "Mechanical"],
                                                     ["All of Texas", "Austin", "Houston"]])
            if "maybe" in user and "MUST set is_clear" not in user:
                return ParsedRequest(role="Engineer", location="Texas", country_code="us", is_clear=False,
                                     questions=["Software, civil, or mechanical?"])
            if "MUST set is_clear" in user:
                return ParsedRequest(role="Software Engineer", location="Texas", country_code="us",
                                     is_clear=True, assumptions=["Read 'Engineer' as software engineer."])
            return ParsedRequest(role="Software Engineer", location="Austin", country_code="us", is_clear=True)
        if "Underwater Basket" in user:
            return ParsedRequest(role="Underwater Basket Weaver", location="Pune", country_code="in", is_clear=True)
        return ParsedRequest(role="Data Analyst", location="Bangalore", country_code="in", is_clear=True,
                             currency="USD" if "USD" in user else "")

    def _SearchPlan(self, user: str) -> SearchPlan:
        role = user.split("\n")[0].removeprefix("Role: ")
        loc = user.split("\n")[1].removeprefix("Location: ")
        cc = user.split("\n")[2].removeprefix("Country code: ")
        return SearchPlan(title_variants=[role, f"Senior {role}"], location=loc, country_code=cc,
                          max_days_old=30, target_postings=150, rationale="test")

    def _PlanReview(self, user: str) -> PlanReview:
        plan = json.loads(user.split("Current plan:\n")[1].split("\n\nUser reply")[0])
        plan["max_days_old"] = 14
        return PlanReview(approved=False, plan=SearchPlan(**plan))

    def _BatchSkills(self, user: str) -> BatchSkills:
        out = []
        for line in user.splitlines():
            if line.startswith("{"):
                pid = json.loads(line)["posting_id"]
                n = int(pid.split("-")[-1]) if pid.split("-")[-1].isdigit() else 0
                skills = ["SQL", "Postgres", "PostgreSQL"] if n % 2 == 0 else ["SQL", "MS Excel", "Python"]
                out.append(PostingSkills(posting_id=pid, skills=skills))
        return BatchSkills(postings=out)

    def _SkillMerge(self, user: str) -> SkillMerge:
        names = user.splitlines()
        canon = {"Postgres": "PostgreSQL", "MS Excel": "Excel"}
        return SkillMerge(aliases=[SkillAlias(raw=n, canonical=canon.get(n, n)) for n in names])

    def _BriefDraft(self, user: str) -> BriefDraft:
        facts = json.loads(user.split("MARKET FACTS:\n")[1])
        n = facts["demand"]["relevant_postings"]
        paid = facts["compensation"]["postings_with_disclosed_pay"]
        return BriefDraft(
            summary=f"{n} postings analysed.",
            insights=[
                Insight(finding="Demand insight", supporting_postings=n, confidence="High"),
                Insight(finding="Pay insight", supporting_postings=paid, confidence="High"),
                Insight(finding="Overclaimed", supporting_postings=n + 500, confidence="High"),
            ],
            suggested_job_title=facts["role"],
            lead_skills=[s["skill"] for s in facts["skills"]["top_skills"][:3]],
            hiring_outlook=HiringOutlook(rating="Competitive", reason="test"),
        )


class FakeToolModel:
    """First turn: one search_jobs call per title variant. Second turn: stop."""

    def __init__(self, no_calls: bool = False):
        self.turn = 0
        self.no_calls = no_calls

    def invoke(self, msgs):
        self.turn += 1
        if self.no_calls or self.turn > 1:
            return AIMessage(content="Done.")
        plan = json.loads(msgs[1].content.split("Search plan:\n")[1].split("\nPostings already")[0])
        calls = [
            {"name": "search_jobs", "id": f"call_{i}", "type": "tool_call",
             "args": {"what": t, "country": plan["country_code"], "where": plan["location"],
                      "max_days_old": plan["max_days_old"], "pages": 2}}
            for i, t in enumerate(plan["title_variants"])
        ]
        return AIMessage(content="", tool_calls=calls)


class FakeAdzuna:
    """Generates realistic-looking postings, including messy salary data."""

    def __init__(self, per_query: int = 100, error: str = "", seed: int = 7):
        self.per_query = per_query
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.rng = random.Random(seed)

    def search(self, what, country, where="", max_days_old=30, pages=1):
        self.calls.append({"what": what, "where": where, "max_days_old": max_days_old, "pages": pages})
        if self.error:
            return [], self.error
        now = datetime.now(timezone.utc)
        out = []
        for i in range(self.per_query):
            kind = i % 5
            sal_min = sal_max = None
            predicted = False
            if kind == 0:
                sal_min, sal_max = 600_000 + i * 1000, 900_000 + i * 1000   # annual
            elif kind == 1:
                sal_min, sal_max = 400, 600                                  # hourly-looking
            elif kind == 2:
                sal_min, sal_max = 50_000, 70_000                            # monthly-looking
            elif kind == 3:
                sal_min, sal_max, predicted = 750_000, 750_000, True         # Adzuna estimate
            out.append({
                "id": f"{what}-{where}-{i}",
                "title": what.title() if i % 7 else "Data Entry Operator",
                "company": f"Company {i % 25}",
                "location": f"{where or 'India'} zone {i // 25}",
                "created": (now - timedelta(days=self.rng.randint(0, 40))).isoformat(),
                "description": f"We need {what} with SQL skills.",
                "salary_min": sal_min, "salary_max": sal_max, "salary_is_predicted": predicted,
                "contract_time": "full_time", "country": country, "url": f"https://www.adzuna.example/ad/{i}",
            })
        # one duplicate repost
        if out:
            dup = dict(out[1]); dup["id"] = dup["id"] + "-repost"; out.append(dup)
        return out, ""
