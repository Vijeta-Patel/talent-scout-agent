"""Graph nodes. Each node is a plain function: (state) -> partial state update.

Order in the graph:
  intake -> [clarify -> intake]* -> plan -> approve_plan -> fetch
  -> [broaden -> fetch]* -> prepare_analysis -> analyse_batch (xN, parallel)
  -> merge_results -> write_brief
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import adzuna, analysis, citations, llm, prompts
from .config import COUNTRY_CURRENCY, SETTINGS
from .memory import get_prefs, update_prefs
from .render import render_markdown
from .schemas import (
    BatchSkills,
    BriefDraft,
    HiringOutlook,
    Insight,
    MarketBrief,
    ParsedRequest,
    PlanReview,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
    SkillMerge,
)
from .state import BatchInput, ScoutState
from .tools import search_jobs

# =================================================================== Step 1


def intake(state: ScoutState, store: BaseStore) -> dict[str, Any]:
    """Parse the request (plus any answers so far) into typed fields and decide
    whether it is clear enough. Runs again after every clarification round."""
    user_id = state.get("user_id", "default")
    prefs = get_prefs(store, user_id)
    rounds = state.get("clarify_rounds", 0)
    qa = state.get("qa_log", [])

    user_msg = f"Hiring request: {state['request']}\n"
    if qa:
        user_msg += "\nClarifying questions already answered:\n" + "\n".join(
            f"- Q: {x['question']}\n  A: {x['answer']}" for x in qa
        )
    if prefs:
        user_msg += f"\n\nRemembered user preferences from earlier runs: {json.dumps(prefs)}"
    if rounds >= SETTINGS.max_clarify_rounds:
        user_msg += (
            "\n\nYou have already asked the maximum number of clarifying questions. "
            "You MUST set is_clear=true now and record your interpretation in assumptions."
        )

    try:
        parsed = llm.structured(ParsedRequest, prompts.INTAKE, user_msg)
    except Exception as exc:  # LLM down even after retries + fallback
        return {
            "errors": [f"intake LLM failed: {exc}"],
            "is_clear": False,
            "pending_questions": ["Please restate the role and the city/region to research."],
        } if rounds < SETTINGS.max_clarify_rounds else {
            "errors": [f"intake LLM failed: {exc}"],
            "is_clear": True,
            "role": state["request"],
            "location": "",
            "country_code": prefs.get("country_code", "us"),
        }

    # Guardrail: the model must not loop forever on vague answers.
    is_clear = parsed.is_clear or rounds >= SETTINGS.max_clarify_rounds or not parsed.questions
    country = (parsed.country_code or prefs.get("country_code") or "us").lower()[:2]
    local_currency = COUNTRY_CURRENCY.get(country, "USD")

    update: dict[str, Any] = {
        "role": parsed.role or state["request"],
        "location": parsed.location,
        "country_code": country,
        "seniority": parsed.seniority,
        "work_mode": parsed.work_mode,
        "currency": local_currency,
        "remembered_prefs": prefs,
        "is_clear": is_clear,
        "pending_questions": [] if is_clear else parsed.questions[:3],
        "pending_options": [] if is_clear else [list(o)[:5] for o in parsed.answer_options[:3]],
    }
    if is_clear:
        notes = list(parsed.assumptions)
        # A remembered currency only applies to searches in the same country:
        # an INR preference from a Bangalore run must not leak into a Texas run.
        remembered = prefs.get("currency") if prefs.get("country_code") == country else ""
        wanted = (parsed.currency or remembered or "").upper()
        if wanted and wanted != local_currency:
            notes.append(
                f"Pay is reported in {local_currency} (the postings' own currency); "
                f"{wanted} was requested but converting would add exchange-rate noise."
            )
        if rounds >= SETTINGS.max_clarify_rounds and not parsed.is_clear:
            notes.append("Clarifying answers stayed vague; proceeded with the most common interpretation.")
        update["assumptions"] = notes
    return update


def route_after_intake(state: ScoutState) -> str:
    """Routing decision 1: is the request clear?"""
    return "plan" if state.get("is_clear") else "clarify"


# =================================================================== Step 2


def clarify(state: ScoutState) -> dict[str, Any]:
    """HUMAN-IN-THE-LOOP PAUSE #1.

    `interrupt()` stops the graph here and hands the questions to the caller.
    The checkpointer saves the state. When the caller invokes the graph again
    with `Command(resume=answers)`, this node re-runs from the top and
    `interrupt()` returns the answers instead of pausing.
    """
    questions = state.get("pending_questions", [])
    options = state.get("pending_options", [])
    options = options + [[]] * (len(questions) - len(options))  # one (maybe empty) list per question
    answers = interrupt({"type": "clarify", "questions": questions, "options": options})

    # Accept a list (one answer per question), a dict, or a single string.
    if isinstance(answers, dict):
        answers = [answers.get(q, "") for q in questions]
    if isinstance(answers, str):
        answers = [answers] if len(questions) == 1 else [answers] * len(questions)
    answers = list(answers) + [""] * (len(questions) - len(answers))

    qa = [{"question": q, "answer": str(a).strip() or "(no answer)"} for q, a in zip(questions, answers)]
    return {
        "qa_log": qa,
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "pending_questions": [],
        "pending_options": [],
    }


# =================================================================== Step 3


def plan(state: ScoutState) -> dict[str, Any]:
    """Draft the search plan: title variants, location, date range, target."""
    adzuna.reset_call_budget()  # plan runs once per run, right before fetching
    msg = (
        f"Role: {state['role']}\nLocation: {state.get('location') or '(whole country)'}\n"
        f"Country code: {state['country_code']}\nSeniority: {state.get('seniority') or 'any'}\n"
        f"Work mode: {state.get('work_mode') or 'any'}"
    )
    try:
        p = llm.structured(SearchPlan, prompts.PLAN, msg)
        plan_dict = p.model_dump()
    except Exception as exc:
        plan_dict = {
            "title_variants": [state["role"]],
            "location": state.get("location", ""),
            "country_code": state["country_code"],
            "max_days_old": 30,
            "target_postings": 150,
            "rationale": "Fallback plan (LLM unavailable).",
        }
        return {"plan": _clamp_plan(plan_dict, state), "errors": [f"plan LLM failed: {exc}"]}
    return {"plan": _clamp_plan(plan_dict, state)}


def _clamp_plan(p: dict[str, Any], state: ScoutState) -> dict[str, Any]:
    p["country_code"] = (p.get("country_code") or state["country_code"]).lower()[:2]
    p["max_days_old"] = max(7, min(int(p.get("max_days_old") or 30), 120))
    p["target_postings"] = max(20, min(int(p.get("target_postings") or 150), SETTINGS.max_postings))
    variants = [v.strip() for v in p.get("title_variants", []) if v and v.strip()]
    p["title_variants"] = variants[:5] or [state["role"]]
    return p


_APPROVALS = {"", "y", "yes", "ok", "okay", "approve", "approved", "go", "looks good", "lgtm"}


def approve_plan(state: ScoutState) -> dict[str, Any]:
    """HUMAN-IN-THE-LOOP PAUSE #2 (good-to-have): approve or edit the plan."""
    if state.get("auto_approve_plan"):
        return {"plan_review": "Auto-approved (non-interactive run)."}

    reply = interrupt({"type": "approve_plan", "plan": state["plan"]})

    if reply is True or (isinstance(reply, str) and reply.strip().lower() in _APPROVALS):
        return {"plan_review": "Approved by user without changes."}
    if isinstance(reply, dict):  # structured edit from a UI
        merged = _clamp_plan({**state["plan"], **reply}, state)
        return {"plan": merged, "plan_review": f"User edited plan fields: {sorted(reply)}"}

    # Free-text edit: let the LLM apply it to the plan.
    try:
        review = llm.structured(
            PlanReview,
            prompts.PLAN_REVIEW,
            f"Current plan:\n{json.dumps(state['plan'], indent=2)}\n\nUser reply: {reply}",
        )
    except Exception as exc:
        return {"plan_review": f"Could not apply edit '{reply}'; kept original plan.",
                "errors": [f"plan review LLM failed: {exc}"]}
    if review.approved:
        return {"plan_review": f"Approved by user ('{reply}')."}
    return {"plan": _clamp_plan(review.plan.model_dump(), state),
            "plan_review": f"User edited the plan: '{reply}'"}


def fetch(state: ScoutState) -> dict[str, Any]:
    """Tool calling: the model decides which search_jobs calls to make.

    We run a small, bounded tool loop ourselves (rather than a prebuilt agent)
    so we control limits: max rounds, a posting cap, and what the model sees.
    The model only sees a short summary of each tool result (counts and
    sample titles), never the full postings, to keep its context small.
    """
    p = state["plan"]
    collected: list[dict[str, Any]] = []
    errors: list[str] = []
    calls_made = 0
    # Keep one Adzuna call in reserve for each broaden retry still possible, so a
    # thin first search can't spend the whole budget and block decision 2.
    retries_left = SETTINGS.max_broaden_retries - state.get("broaden_retries", 0)
    allowance = max(1, adzuna.budget_left() - retries_left)
    start_calls = adzuna.calls_used()

    msgs: list = [
        SystemMessage(prompts.FETCH),
        HumanMessage(
            f"Search plan:\n{json.dumps(p, indent=2)}\n"
            f"Postings already collected in earlier attempts: {len(state.get('postings', []))}.\n"
            f"Stop once you have about {p['target_postings']} postings in total.\n"
            f"Adzuna calls you may use in this step: {allowance} pages "
            f"(each page = one call = up to 50 postings). Spread it across the title variants, "
            f"most important first; prefer pages=1 per variant unless pages are left over."
        ),
    ]
    budget_skipped: list[str] = []
    search_log: list[dict[str, Any]] = []
    try:
        model = llm.tool_model([search_jobs])
        for _ in range(SETTINGS.max_tool_rounds):
            ai = model.invoke(msgs)
            msgs.append(ai)
            if not ai.tool_calls:
                break
            for call in ai.tool_calls:
                calls_made += 1
                remaining = allowance - (adzuna.calls_used() - start_calls)
                if len(collected) >= SETTINGS.max_postings:
                    result = {"postings": [], "error": "posting cap reached; skipped"}
                elif remaining <= 0:
                    result = {"postings": [], "error": "call budget for this step used up"}
                else:
                    args = {**call["args"], "pages": min(int(call["args"].get("pages", 1) or 1), remaining)}
                    result = search_jobs.invoke(args)
                collected.extend(result["postings"])
                search_log.append(_log_entry(call["args"], result, "model"))
                if "call budget" in (result["error"] or ""):
                    budget_skipped.append(call["args"].get("what", "?"))
                elif result["error"]:
                    errors.append(result["error"])
                msgs.append(ToolMessage(content=_summarise_tool_result(call["args"], result),
                                        tool_call_id=call["id"]))
            if len(collected) >= p["target_postings"]:
                break
    except Exception as exc:
        errors.append(f"fetch LLM failed ({_why(exc)}); used direct search instead")

    if budget_skipped:
        errors.append(
            f"Adzuna call budget ({SETTINGS.adzuna_max_calls_per_run} calls per run, some kept in "
            f"reserve for broadening) ran out in this step; "
            f"not fully searched: {', '.join(dict.fromkeys(budget_skipped))}"
        )

    if calls_made == 0:
        # Safety net: if the model made no tool calls, search each variant directly.
        for title in p["title_variants"]:
            args = {"what": title, "country": p["country_code"], "where": p.get("location", ""),
                    "max_days_old": p["max_days_old"], "pages": 2}
            result = search_jobs.invoke(args)
            collected.extend(result["postings"])
            search_log.append(_log_entry(args, result, "fallback"))
            if result["error"]:
                errors.append(result["error"])

    all_postings = analysis.dedupe(state.get("postings", []) + collected)[: SETTINGS.max_postings]
    relevant = [x for x in all_postings if analysis.is_relevant(x, p["title_variants"])]
    return {"postings": all_postings, "relevant_count": len(relevant), "errors": errors,
            "search_log": search_log}


def _why(exc: Exception) -> str:
    """Short, readable reason for an LLM failure, for the run notes (e.g. a usage limit)."""
    detail = str(exc).strip().splitlines()[0][:160] if str(exc).strip() else ""
    return f"{exc.__class__.__name__}: {detail}" if detail else exc.__class__.__name__


def _log_entry(args: dict[str, Any], result: dict[str, Any], decided_by: str) -> dict[str, Any]:
    """One row of the search log: what was searched, and what came back (for the UI and run notes)."""
    return {"args": dict(args), "returned": len(result["postings"]), "error": result["error"] or "",
            "decided_by": decided_by}


def _summarise_tool_result(args: dict[str, Any], result: dict[str, Any]) -> str:
    posts = result["postings"]
    return json.dumps({
        "query": args,
        "postings_returned": len(posts),
        "sample_titles": [x["title"] for x in posts[:8]],
        "error": result["error"] or None,
    })


def route_after_fetch(state: ScoutState) -> str:
    """Routing decision 2: enough postings, or broaden and fetch again?"""
    if state.get("relevant_count", 0) >= SETTINGS.min_postings:
        return "prepare_analysis"
    if adzuna.budget_left() <= 0:
        return "prepare_analysis"  # no Adzuna calls left this run: broadening can't fetch
    if state.get("broaden_retries", 0) < SETTINGS.max_broaden_retries:
        return "broaden"
    return "prepare_analysis"  # retries used up: continue with what we have


def broaden(state: ScoutState) -> dict[str, Any]:
    """Widen the search deterministically, one notch per retry.

    Retry 1: look further back in time and add looser title variants.
    Retry 2: search the whole country instead of one city.
    Rules in code (not the LLM) make retries predictable and easy to explain.
    """
    p = dict(state["plan"])
    retry = state.get("broaden_retries", 0) + 1
    if retry == 1:
        p["max_days_old"] = max(60, p["max_days_old"] * 2)
        looser = {_strip_seniority(v) for v in p["title_variants"]}
        core = _strip_seniority(state["role"])
        p["title_variants"] = list(dict.fromkeys(p["title_variants"] + sorted(looser) + [core]))[:6]
        note = f"Broadened (retry 1): postings up to {p['max_days_old']} days old, looser titles."
    else:
        p["max_days_old"] = max(90, p["max_days_old"])
        old_loc = p.get("location") or "the country"
        p["location"] = ""
        note = f"Broadened (retry 2): searched the whole country instead of {old_loc}."
    return {"plan": p, "broaden_retries": retry, "assumptions": [note]}


def _strip_seniority(title: str) -> str:
    words = [w for w in title.split() if w.lower().strip(".") not in
             {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "chief", "ii", "iii"}]
    return " ".join(words) or title


# =================================================================== Step 4


def prepare_analysis(state: ScoutState) -> dict[str, Any]:
    """Choose which postings to analyse and record any shortfall."""
    p = state["plan"]
    postings = state.get("postings", [])
    relevant = [x for x in postings if analysis.is_relevant(x, p["title_variants"])]
    update: dict[str, Any] = {}
    chosen = relevant
    if not relevant and postings:
        chosen = postings
        update["assumptions"] = [
            "No posting title matched the role exactly; analysed all fetched postings instead."
        ]
    if len(relevant) < SETTINGS.min_postings:
        update["search_shortfall"] = (
            f"Only {len(relevant)} relevant postings found (target {SETTINGS.min_postings}) "
            f"after {state.get('broaden_retries', 0)} broadening retries; "
            "findings are directional."
        )
    update["analysis_postings"] = chosen
    return update


def fan_out_batches(state: ScoutState):
    """Map step: one Send per batch, so batches are analysed in parallel.

    Each batch stays well within the context window. Their results land in
    `batch_results`, whose operator.add reducer concatenates them.
    """
    posts = state.get("analysis_postings", [])
    if not posts:
        return "merge_results"
    size = SETTINGS.batch_size
    return [
        Send("analyse_batch", BatchInput(batch_index=i // size, postings=posts[i : i + size], role=state["role"]))
        for i in range(0, len(posts), size)
    ]


def analyse_batch(batch: BatchInput) -> dict[str, Any]:
    """LLM extracts skills per posting for one batch (runs in parallel)."""
    lines = [
        json.dumps({"posting_id": x["id"], "title": x["title"], "description": x["description"][:700]})
        for x in batch["postings"]
    ]
    try:
        out = llm.structured(BatchSkills, prompts.ANALYSE_BATCH,
                             f"Role being researched: {batch['role']}\nPostings (JSON lines):\n" + "\n".join(lines))
        ids = {x["id"] for x in batch["postings"]}
        skills = {ps.posting_id: ps.skills[:12] for ps in out.postings if ps.posting_id in ids}
        return {"batch_results": [{"batch_index": batch["batch_index"], "skills": skills}]}
    except Exception as exc:
        return {
            "batch_results": [{"batch_index": batch["batch_index"], "skills": {}}],
            "errors": [f"skill extraction failed for batch {batch['batch_index']}: {_why(exc)}"],
        }


def merge_results(state: ScoutState) -> dict[str, Any]:
    """Reduce step: merge batch outputs and compute every number in code."""
    posts = state.get("analysis_postings", [])
    per_posting: dict[str, list[str]] = {}
    for b in state.get("batch_results", []):
        per_posting.update(b["skills"])

    errors: list[str] = []
    raw_names = sorted({s for skills in per_posting.values() for s in skills})
    extra: dict[str, str] = {}
    if raw_names:
        try:
            merged = llm.structured(SkillMerge, prompts.SKILL_MERGE, "\n".join(raw_names[:600]))
            extra = {a.raw: a.canonical for a in merged.aliases if a.raw and a.canonical}
        except Exception as exc:
            errors.append(f"skill merge LLM failed ({_why(exc)}); used built-in aliases only")

    counts = analysis.skill_counts(per_posting, extra)
    n = len(posts)
    covered = sum(1 for v in per_posting.values() if v)
    titles = Counter(x["title"] for x in posts)

    facts = {
        "role": state["role"],
        "location": state.get("location") or "(whole country)",
        "search": {
            "title_variants": state["plan"]["title_variants"],
            "searched_location": state["plan"].get("location") or "(whole country)",
            "max_days_old": state["plan"]["max_days_old"],
            "postings_fetched": len(state.get("postings", [])),
        },
        "demand": analysis.demand(posts),
        "compensation": analysis.compensation(posts, state.get("currency", "USD")),
        "skills": {
            "postings_with_skills_extracted": covered,
            "top_skills": [
                {"skill": s, "postings": c, "share": round(c / n, 3) if n else 0.0}
                for s, c in counts.most_common(15)
            ],
        },
        "top_titles": [{"title": t, "postings": c} for t, c in titles.most_common(6)],
        "search_shortfall": state.get("search_shortfall", ""),
    }
    return {"market_facts": facts, "errors": errors}


# =================================================================== Step 5


def write_brief(state: ScoutState, store: BaseStore) -> dict[str, Any]:
    """LLM writes the prose; code fills in everything that must be exact."""
    facts = state["market_facts"]
    n = facts["demand"]["relevant_postings"]
    comp = facts["compensation"]
    errors: list[str] = []

    try:
        draft = llm.structured(
            BriefDraft, prompts.BRIEF,
            f"Role: {state['role']}\nLocation: {facts['location']}\n"
            f"Seniority: {state.get('seniority') or 'any'}\n\nMARKET FACTS:\n{json.dumps(facts, indent=2)}",
        )
    except Exception as exc:
        errors.append(f"brief LLM failed ({_why(exc)}); wrote a minimal brief from the facts")
        draft = _fallback_draft(state, facts)

    # Enforce our confidence thresholds from the evidence count, whatever the
    # model wrote. A count can't exceed the postings we actually analysed.
    insights = []
    for ins in draft.insights:
        count = max(0, min(ins.supporting_postings, n))
        level = analysis.confidence_for(count)
        insights.append(Insight(
            finding=ins.finding, supporting_postings=count, confidence=level,
            confidence_reason=f"{count} postings (High >= 30, Medium 10-29, Low < 10)",
        ))

    band = SalaryBand(
        currency=comp["currency"],
        low=comp.get("p25"), high=comp.get("p75"),
        basis=(f"Middle 50% of {comp['postings_with_disclosed_pay']} postings that disclose pay"
               if comp.get("p25") else "No postings disclosed pay; no band recommended"),
    )
    notes = RunNotes(
        questions_and_answers=state.get("qa_log", []),
        plan_review=state.get("plan_review", ""),
        postings_fetched=len(state.get("postings", [])),
        postings_analysed=n,
        broaden_retries=state.get("broaden_retries", 0),
        search_shortfall=state.get("search_shortfall", ""),
        assumptions=state.get("assumptions", []),
        errors=state.get("errors", []) + errors,
    )
    brief = MarketBrief(
        role=state["role"],
        location=facts["location"],
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=draft.summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=draft.suggested_job_title or state["role"],
            salary_band=band,
            lead_skills=draft.lead_skills[:6],
        ),
        hiring_outlook=draft.hiring_outlook,
        market_facts=facts,
        run_notes=notes,
    )

    # Long-term memory: remember this user's working defaults for next time.
    update_prefs(store, state.get("user_id", "default"),
                 country_code=state.get("country_code"), currency=state.get("currency"),
                 last_role=state.get("role"), last_location=state.get("location"))

    brief_dict = brief.model_dump()
    # Tie each claim to the postings behind it. Done in code, after the model wrote
    # the prose, so every source is a real analysed posting with a working link.
    skills_by_posting: dict[str, list[str]] = {}
    for b in state.get("batch_results", []):
        skills_by_posting.update(b.get("skills", {}))
    brief_dict["citations"], brief_dict["sources"] = citations.build(
        brief_dict, state.get("analysis_postings", []), skills_by_posting)
    return {"brief": brief_dict, "brief_markdown": render_markdown(brief_dict), "errors": errors}


def _fallback_draft(state: ScoutState, facts: dict[str, Any]) -> BriefDraft:
    d, comp, skills = facts["demand"], facts["compensation"], facts["skills"]["top_skills"]
    n = d["relevant_postings"]
    insights = [Insight(finding=f"{n} relevant postings from {d['distinct_employers']} employers.",
                        supporting_postings=n, confidence="Low")]
    if comp.get("median"):
        insights.append(Insight(
            finding=f"Median disclosed pay {comp['median']:,} {comp['currency']}/year.",
            supporting_postings=comp["postings_with_disclosed_pay"], confidence="Low"))
    rating = "Hard to fill" if n < 15 else "Competitive"
    return BriefDraft(
        summary=f"Automatic summary: {n} relevant postings were analysed for {state['role']}.",
        insights=insights,
        suggested_job_title=state["role"],
        lead_skills=[s["skill"] for s in skills[:5]],
        hiring_outlook=HiringOutlook(rating=rating, reason="Rule-based fallback from posting volume."),
    )
