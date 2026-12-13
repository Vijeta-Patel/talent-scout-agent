"""The graph state: the single typed object every node reads from and writes to.

Each node returns a *partial* dict; LangGraph merges it into the state.
Fields annotated with a reducer (operator.add) are *appended to* instead of
overwritten. That matters for the parallel analysis batches: several
`analyse_batch` nodes write to `batch_results` in the same step, and the
reducer concatenates their outputs rather than letting the last one win.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    # --- Step 1: intake ------------------------------------------------
    request: str                 # the raw hiring request as typed by the user
    user_id: str                 # key for long-term memory (preferences)
    role: str                    # normalised role, e.g. "Data Analyst"
    location: str                # e.g. "Bangalore"; "" = whole country
    country_code: str            # Adzuna country, e.g. "in"
    seniority: str
    work_mode: str
    currency: str                # e.g. "INR"; report all pay in this
    remembered_prefs: dict[str, Any]  # preferences loaded from long-term memory

    # --- Step 2: clarification (human-in-the-loop) -----------------------
    is_clear: bool               # routing decision 1 reads this
    pending_questions: list[str] # questions to show at the pause
    pending_options: list[list[str]]  # clickable suggested answers, one list per question
    clarify_rounds: int          # how many times we've already asked
    qa_log: Annotated[list[dict[str, str]], operator.add]  # Q&A for run notes
    assumptions: Annotated[list[str], operator.add]

    # --- Step 3: plan + fetch -----------------------------------------
    plan: dict[str, Any]         # SearchPlan as a dict
    plan_review: str             # what happened at the plan-approval pause
    auto_approve_plan: bool      # skip the 2nd pause (non-interactive runs)
    postings: list[dict[str, Any]]  # deduplicated, normalised postings
    relevant_count: int          # postings whose title matches the role
    broaden_retries: int         # routing decision 2 reads this (max 2)
    search_shortfall: str        # set if we gave up broadening below target
    errors: Annotated[list[str], operator.add]  # API/LLM errors, for run notes
    search_log: Annotated[list[dict[str, Any]], operator.add]  # every search_jobs call: args + result count

    # --- Step 4: analysis (map-reduce with Send) ------------------------
    analysis_postings: list[dict[str, Any]]  # the postings actually analysed
    batch_results: Annotated[list[dict[str, Any]], operator.add]
    market_facts: dict[str, Any] # computed numbers: demand, pay, skills

    # --- Step 5: output ----------------------------------------------
    brief: dict[str, Any]        # MarketBrief as a dict
    brief_markdown: str


class BatchInput(TypedDict):
    """The private input each parallel `analyse_batch` node receives via Send."""

    batch_index: int
    postings: list[dict[str, Any]]
    role: str
