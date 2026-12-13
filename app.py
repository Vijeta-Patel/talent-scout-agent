"""Chat-style web UI (good-to-have). Run with:  uv run streamlit run app.py

The page is a chat between you and the agent. Every graph step shows up as
an agent message: the questions it asks, the search plan, each `search_jobs`
tool call the model decided to make (with its arguments and how many postings
came back), a sample of the real postings, the parallel analysis batches,
the computed numbers and the final brief.

How the pauses work here: Streamlit re-runs this script on every click, so
the thread_id and the chat transcript live in st.session_state, and the
compiled graph (with its MemorySaver checkpointer and long-term Store) lives
in st.cache_resource. After each run we read the pending interrupt from the
saved state, render it (clickable answers, or the plan with an Approve
button), and resume the same thread with Command(resume=...). That is the
same mechanism the CLI uses.
"""

from __future__ import annotations

import json
import math
import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from talent_scout import adzuna, analysis
from talent_scout.config import SETTINGS
from talent_scout.graph import build_graph
from talent_scout.memory import load_store, save_store

st.set_page_config(page_title="Talent Market Scout", layout="wide")


@st.cache_resource
def get_graph():
    store = load_store()
    return build_graph(store=store), store


graph, store = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("chat", [])  # transcript: list of {"role", "md", "table"}


def config() -> dict[str, Any]:
    return {"configurable": {"thread_id": ss.thread_id}}


def pending() -> dict[str, Any] | None:
    if not ss.thread_id:
        return None
    snap = graph.get_state(config())
    return snap.interrupts[0].value if snap.interrupts else None


# ------------------------------------------------------------- rendering

# a posting's "Link" (Adzuna's redirect_url) shows first, as a clickable "open" link
LINK_COL = {"Link": st.column_config.LinkColumn("Ad", display_text="open", width="small")}


def show(msg: dict[str, Any]) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(msg["md"])
        if msg.get("table"):
            st.dataframe(msg["table"], hide_index=True, use_container_width=True, column_config=LINK_COL)


def say(md: str, table: list[dict[str, Any]] | None = None, role: str = "assistant") -> None:
    msg = {"role": role, "md": md, "table": table}
    ss.chat.append(msg)
    show(msg)


def _call_text(args: dict[str, Any]) -> str:
    parts = ", ".join(f"{k}={v!r}" for k, v in args.items() if v not in ("", None))
    return f"`search_jobs({parts})`"


def _posting_rows(postings: list[dict[str, Any]], n: int = 12) -> list[dict[str, Any]]:
    rows = []
    for p in postings[:n]:
        if p.get("salary_min") and not p.get("salary_is_predicted"):
            pay = f"{p['salary_min']:,.0f}" + (f" – {p['salary_max']:,.0f}" if p.get("salary_max") else "")
        else:
            pay = "not disclosed"
        rows.append({"Link": p.get("url") or None, "Title": p["title"], "Employer": p["company"],
                     "Location": p["location"], "Pay": pay, "Posted": (p.get("created") or "")[:10]})
    return rows


def narrate(node: str, u: dict[str, Any]) -> None:
    """Turn one graph step's update into chat messages."""
    if node == "intake":
        if not u.get("is_clear"):
            say(f"I read this as **{u.get('role') or '?'}** in **{u.get('location') or '?'}**, "
                "but that's ambiguous. I need a bit more detail before I search.")
        else:
            notes = "".join(f"\n- {a}" for a in u.get("assumptions", []))
            say(f"Understood: **{u.get('role')}** in **{u.get('location') or 'the whole country'}** "
                f"(Adzuna country `{u.get('country_code')}`, pay reported in {u.get('currency')})."
                + (f"\n\nAssumptions:{notes}" if notes else ""))
    elif node == "plan":
        say("Drafted a search plan.")
    elif node == "approve_plan":
        if u.get("plan_review"):
            say(f"Plan settled: {u['plan_review']}")
    elif node == "fetch":
        for e in u.get("search_log", []):
            who = "the model chose" if e["decided_by"] == "model" else "fallback search"
            result = f"**{e['returned']} postings**" + (f" (error: {e['error']})" if e["error"] else "")
            say(f"Tool call ({who}): {_call_text(e['args'])} → {result}")
        posts = u.get("postings", [])
        variants = graph.get_state(config()).values.get("plan", {}).get("title_variants", [])
        posts = sorted(posts, key=lambda x: not analysis.is_relevant(x, variants))  # matches first
        say(f"After removing duplicates: **{len(posts)} unique postings**, "
            f"**{u.get('relevant_count', 0)}** with a title that matches the role. A sample of the real data:",
            table=_posting_rows(posts))
    elif node == "broaden":
        say(f"Not enough relevant postings, so I'm broadening the search (retry "
            f"{u.get('broaden_retries')} of {SETTINGS.max_broaden_retries}). "
            + " ".join(u.get("assumptions", [])))
    elif node == "prepare_analysis":
        n = len(u.get("analysis_postings", []))
        k = max(1, math.ceil(n / SETTINGS.batch_size))
        say(f"Analysing **{n} postings** in **{k} parallel batches** (LangGraph `Send`), "
            "each one an LLM call that extracts skills.")
    elif node == "analyse_batch":
        for b in u.get("batch_results", []):
            say(f"Batch #{b['batch_index']} done: skills extracted from {len(b.get('skills', {}))} postings.")
    elif node == "merge_results":
        f = u.get("market_facts", {})
        comp, dem = f.get("compensation", {}), f.get("demand", {})
        skills = ", ".join(s["skill"] for s in f.get("skills", {}).get("top_skills", [])[:6])
        pay = (f"median {comp['median']:,} {comp.get('currency', '')} a year, from "
               f"{comp.get('postings_with_disclosed_pay', 0)} postings that disclose pay"
               if comp.get("median") else "too few postings disclose pay")
        say("Merged the batches and computed the numbers in Python (no LLM arithmetic):\n"
            f"- {dem.get('relevant_postings', 0)} postings from {dem.get('distinct_employers', 0)} employers, "
            f"{dem.get('posted_last_7_days', 0)} posted in the last 7 days\n"
            f"- Pay: {pay}\n- Top skills: {skills or 'none found'}")
    elif node == "write_brief":
        say("Here is the market brief.")


def run(payload: Any) -> None:
    with st.spinner("Agent working..."):
        for chunk in graph.stream(payload, config(), stream_mode="updates"):
            for node, update in chunk.items():
                if node != "__interrupt__":
                    narrate(node, update or {})
    save_store(store)


def start(request: str, user_id: str, review_plan: bool) -> None:
    ss.thread_id, ss.chat = str(uuid.uuid4()), []
    say(request, role="user")
    run({"request": request.strip(), "user_id": user_id, "auto_approve_plan": not review_plan})


# ------------------------------------------------------------------ page

# Plain look: hide Streamlit's animated running indicator (the "Agent working..." spinner shows
# progress) and the cartoon chat avatars (user messages are already shaded differently).
st.markdown("<style>[data-testid='stStatusWidget'], [data-testid^='stChatMessageAvatar']{display:none}"
            "</style>", unsafe_allow_html=True)
st.title("Talent Market Scout")
st.caption("Tell me who you're hiring. I'll ask what I need, search live Adzuna postings, and write "
           "an evidence-backed market brief.")

with st.sidebar:
    st.subheader("Settings")
    user_id = st.text_input("Your name (for remembered preferences)", value="default")
    review_plan = st.toggle("Let me approve the search plan", value=True)
    if st.button("New chat"):
        ss.thread_id, ss.chat = None, []
        st.rerun()
    st.divider()
    st.caption(f"Adzuna calls used this run: {adzuna.calls_used()} of "
               f"{SETTINGS.adzuna_max_calls_per_run} (repeat searches come from the cache)")

for msg in ss.chat:
    show(msg)

pause = pending()
values = graph.get_state(config()).values if ss.thread_id else {}

if pause and pause["type"] == "clarify":
    with st.chat_message("assistant"):
        st.markdown("**Please answer:** click a suggestion or type your own.")
        picks = []
        all_options = pause.get("options") or [[] for _ in pause["questions"]]
        for i, q in enumerate(pause["questions"]):
            st.markdown(f"**{i + 1}. {q}**")
            options = all_options[i] if i < len(all_options) else []
            choice = (st.pills(q, options, key=f"pick{len(ss.chat)}_{i}", label_visibility="collapsed")
                      if options else None)
            typed = st.text_input("Or type your own answer", key=f"type{len(ss.chat)}_{i}",
                                  label_visibility="collapsed", placeholder="Or type your own answer")
            picks.append(typed.strip() or choice or "")
        if st.button("Send answers", type="primary", disabled=not any(picks)):
            say("\n".join(f"- {a or '(no answer)'}" for a in picks), role="user")
            run(Command(resume=picks))
            st.rerun()

elif pause and pause["type"] == "approve_plan":
    plan = pause["plan"]
    with st.chat_message("assistant"):
        st.markdown("**Here's my search plan. Approve it, or tell me what to change below.**")
        st.dataframe([{"Field": "Job titles", "Value": ", ".join(plan["title_variants"])},
                      {"Field": "Location", "Value": plan.get("location") or "whole country"},
                      {"Field": "Country", "Value": plan["country_code"]},
                      {"Field": "Posted within", "Value": f"{plan['max_days_old']} days"},
                      {"Field": "Target postings", "Value": str(plan["target_postings"])}],
                     hide_index=True, use_container_width=True)
        if st.button("Approve plan", type="primary"):
            say("Approve the plan.", role="user")
            run(Command(resume="yes"))
            st.rerun()
    edit = st.chat_input("Or describe a change, e.g. 'last 14 days only'")
    if edit:
        say(edit, role="user")
        run(Command(resume=edit))
        st.rerun()

elif "brief_markdown" in values:
    with st.chat_message("assistant"):
        st.markdown(values["brief_markdown"])
        sources = values.get("analysis_postings") or []
        if sources:
            st.markdown(f"**Source postings** ({len(sources)} analysed, from the Adzuna API; "
                        "click *open* to see the original job ad)")
            st.dataframe(_posting_rows(sources, n=len(sources)), hide_index=True,
                         use_container_width=True, column_config=LINK_COL, height=320)
        c1, c2 = st.columns(2)
        c1.download_button("Download brief (JSON)", json.dumps(values["brief"], indent=2),
                           file_name="brief.json", mime="application/json")
        c2.download_button("Download brief (Markdown)", values["brief_markdown"],
                           file_name="brief.md", mime="text/markdown")
    new_request = st.chat_input("Start a new search, e.g. Data Analyst, Bangalore")
    if new_request:
        start(new_request, user_id, review_plan)
        st.rerun()

else:
    if not ss.chat:
        with st.chat_message("assistant"):
            st.markdown("Hi! Who are you hiring, and where? Try **Data Analyst, Bangalore** (clear) "
                        "or **Engineer, Texas** (ambiguous: I'll ask you questions).")
    request = st.chat_input("Who are you hiring? e.g. Engineer, Texas")
    if request:
        start(request, user_id, review_plan)
        st.rerun()
