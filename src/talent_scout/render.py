"""Render a MarketBrief (as a dict) to readable Markdown. Pure formatting, no logic."""

from __future__ import annotations

from typing import Any


def _money(v: Any, cur: str) -> str:
    return f"{cur} {v:,.0f}" if isinstance(v, (int, float)) else "n/a"


def render_markdown(b: dict[str, Any]) -> str:
    rec = b["recommendations"]
    band = rec["salary_band"]
    facts = b["market_facts"]
    d, comp = facts["demand"], facts["compensation"]
    notes = b["run_notes"]
    out: list[str] = []
    w = out.append

    w(f"# Talent Market Brief: {b['role']}, {b['location']}")
    w(f"_Generated {b['generated_at']} from {notes['postings_analysed']} live postings. Data: [the Adzuna API](https://www.adzuna.co.uk)._\n")

    w("## Summary")
    w(b["summary"] + "\n")

    w(f"## Hiring outlook: **{b['hiring_outlook']['rating']}**")
    w(b["hiring_outlook"]["reason"] + "\n")

    w("## Insights")
    w("| # | Finding | Postings | Confidence |")
    w("|---|---|---|---|")
    for i, ins in enumerate(b["insights"], 1):
        finding = ins["finding"].replace("|", "/")
        w(f"| {i} | {finding} | {ins['supporting_postings']} | {ins['confidence']} |")
    w("\n_Confidence: High = 30+ postings, Medium = 10-29, Low = under 10._\n")

    w("## Recommendations")
    w(f"- **Job title:** {rec['job_title']}")
    if band.get("low") is not None:
        w(f"- **Salary band ({band['period']}):** {_money(band['low'], band['currency'])} to "
          f"{_money(band['high'], band['currency'])} ({band['basis']})")
    else:
        w(f"- **Salary band:** {band['basis']}")
    w(f"- **Lead the job description with:** {', '.join(rec['lead_skills']) or 'n/a'}\n")

    w("## Market facts")
    w(f"- Relevant postings: {d['relevant_postings']} from {d['distinct_employers']} employers "
      f"({d['posted_last_7_days']} in the last 7 days, {d['posted_last_30_days']} in the last 30)")
    if d["top_employers"]:
        w("- Top employers: " + ", ".join(f"{e['employer']} ({e['postings']})" for e in d["top_employers"][:5]))
    if comp.get("median") is not None:
        w(f"- Pay (annual, {comp['currency']}): median {comp['median']:,}, middle 50% "
          f"{comp['p25']:,} to {comp['p75']:,}; {comp['share_disclosing_pay']:.0%} of postings disclose pay")
    else:
        w(f"- Pay: no posting disclosed a salary ({comp['share_disclosing_pay']:.0%} disclosure)")
    top = facts["skills"]["top_skills"][:10]
    if top:
        w("- Top skills: " + ", ".join(f"{s['skill']} ({s['postings']})" for s in top))
    w("")

    w("## Run notes")
    if notes["questions_and_answers"]:
        w("**Clarifying questions**")
        for qa in notes["questions_and_answers"]:
            w(f"- Q: {qa['question']}\n  A: {qa['answer']}")
    else:
        w("- No clarifying questions were needed.")
    if notes["plan_review"]:
        w(f"- Search plan: {notes['plan_review']}")
    w(f"- Postings fetched: {notes['postings_fetched']}; analysed: {notes['postings_analysed']}; "
      f"broadening retries: {notes['broaden_retries']}")
    if notes["search_shortfall"]:
        w(f"- **Shortfall:** {notes['search_shortfall']}")
    for a in notes["assumptions"]:
        w(f"- Assumption: {a}")
    for e in notes["errors"]:
        w(f"- Error handled: {e}")
    return "\n".join(out) + "\n"
