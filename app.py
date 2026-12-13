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

import html
import json
import math
import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from talent_scout import adzuna, analysis, citations, report_view
from talent_scout.config import SETTINGS
from talent_scout.graph import build_graph
from talent_scout.memory import load_store, save_store

st.set_page_config(page_title="Talent Market Scout", layout="centered")


@st.cache_resource
def get_graph():
    store = load_store()
    return build_graph(store=store), store


graph, store = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("chat", [])  # transcript: list of {"role", "md", "table", "step"}


def config() -> dict[str, Any]:
    return {"configurable": {"thread_id": ss.thread_id}}


def pending() -> dict[str, Any] | None:
    if not ss.thread_id:
        return None
    snap = graph.get_state(config())
    return snap.interrupts[0].value if snap.interrupts else None


# ------------------------------------------------------------- rendering

# a posting's "Link" (Adzuna's redirect_url) shows first, as a small open-in-new-tab arrow
LINK_COL = {"Link": st.column_config.LinkColumn("", display_text=":material/open_in_new:", width=40, help="Open the ad on Adzuna")}


def show(msg: dict[str, Any]) -> None:
    with st.chat_message(msg["role"]):
        # the step label and its text are one block, so they always sit together;
        # text that is not our own HTML has "<" escaped, so nothing in it can render as markup
        body = msg["md"] if msg.get("raw") else msg["md"].replace("<", "&lt;")
        label = f'<p class="step">{html.escape(msg["step"])}</p>\n\n' if msg.get("step") else ""
        st.markdown(label + body, unsafe_allow_html=True)
        if msg.get("table"):
            st.dataframe(msg["table"], hide_index=True, use_container_width=True, column_config=LINK_COL)


def say(md: str, table: list[dict[str, Any]] | None = None, role: str = "assistant", step: str = "",
        raw: bool = False) -> None:
    """Add a chat message. `step` is a small label saying which part of the graph produced it;
    `raw` marks text that is our own escaped HTML (tool-call cards)."""
    msg = {"role": role, "md": md, "table": table, "step": step, "raw": raw}
    ss.chat.append(msg)
    show(msg)


def _call_text(args: dict[str, Any]) -> str:
    parts = ", ".join(f"{k}={v!r}" for k, v in args.items() if v not in ("", None))
    return f'<span class="fn">search_jobs</span>({html.escape(parts)})'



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
            say(f"**{u.get('role') or '?'}** in **{u.get('location') or '?'}** is too broad to search well.",
                step="intake")
        else:
            notes = "".join(f"\n- {a}" for a in u.get("assumptions", []))
            say(f"**{u.get('role')}** in **{u.get('location') or 'the whole country'}**, pay in {u.get('currency')}."
                + (f"{notes}" if notes else ""), step="intake")
    elif node == "approve_plan":
        review = u.get("plan_review") or ""
        if review and "without changes" not in review:  # only worth saying when the plan was edited
            say(review, step="approve_plan")
    elif node == "fetch":
        for e in u.get("search_log", []):
            who = "the model chose" if e["decided_by"] == "model" else "fallback search"
            result = f"{e['returned']} postings" + (f", error: {e['error']}" if e["error"] else "")
            say(f'<div class="call">{_call_text(e["args"])}<span class="res"> → {html.escape(result)}</span></div>',
                step=f"tool call ({who})", raw=True)
        posts = u.get("postings", [])
        variants = graph.get_state(config()).values.get("plan", {}).get("title_variants", [])
        posts = sorted(posts, key=lambda x: not analysis.is_relevant(x, variants))  # matches first
        say(f"**{len(posts)} unique postings**, {u.get('relevant_count', 0)} matching the role.",
            table=_posting_rows(posts), step="fetch")
    elif node == "broaden":
        say(f"Too few matches, broadening (retry {u.get('broaden_retries')} of {SETTINGS.max_broaden_retries}). "
            + " ".join(u.get("assumptions", [])), step="broaden")
    elif node == "prepare_analysis":
        n = len(u.get("analysis_postings", []))
        k = max(1, math.ceil(n / SETTINGS.batch_size))
        say(f"{n} postings in {k} batches, analysed in parallel with `Send`.", step="analyse")
    elif node == "analyse_batch":
        for b in u.get("batch_results", []):
            say(f"Batch {b['batch_index'] + 1}: skills from {len(b.get('skills', {}))} postings.", step="analyse")
    elif node == "merge_results":
        f = u.get("market_facts", {})
        comp, dem = f.get("compensation", {}), f.get("demand", {})
        skills = ", ".join(s["skill"] for s in f.get("skills", {}).get("top_skills", [])[:6])
        pay = (f"median {comp['median']:,} {comp.get('currency', '')} a year, from "
               f"{comp.get('postings_with_disclosed_pay', 0)} postings that disclose pay"
               if comp.get("median") else "too few postings disclose pay")
        say("Numbers computed in code, not by the model:\n"
            f"- {dem.get('relevant_postings', 0)} postings from {dem.get('distinct_employers', 0)} employers, "
            f"{dem.get('posted_last_7_days', 0)} posted in the last 7 days\n"
            f"- Pay: {pay}\n- Top skills: {skills or 'none found'}", step="merge")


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

# Look: matches the research-chat-agent design (see .streamlit/config.toml for colours and fonts).
# Your messages read as headings, agent steps carry a small mono label, the brief is a cited report.
st.markdown("""<style>
:root { --paper:#f4f2ee; --card:#ffffff; --warm:#e6e4df; --ink:#1c1c1c; --muted:#6b6b6b; --faint:#737373;
        --line:#e3e3e3; --night:#000000; --accent:#0077cc; --accent-soft:#e5f4ff; --orange:#ff8133;
        --sans:'DM Sans',system-ui,sans-serif; --mono:'DM Mono',ui-monospace,monospace; --display:'Fredoka','DM Sans',sans-serif; }
[data-testid='stStatusWidget'], [data-testid^='stChatMessageAvatar'] { display:none; }
.stApp p, .stApp li { font-weight:300; }
.stApp strong, .stApp b { font-weight:600; }
.block-container { padding-top:2.2rem; max-width:760px; }
h1.app-title { font-family:var(--display); font-weight:500; font-size:30px; letter-spacing:-0.01em; margin:0; padding:0; }
p.app-sub { color:var(--muted); font-size:15px; margin:4px 0 18px; }
/* rhythm: 20px between agent steps, 36px before each of your messages, 4px from a label to its text */
[data-testid='stChatMessage'] { background:transparent; padding:0; gap:0; margin:0 0 20px; }
[data-testid='stChatMessage'] [data-testid='stVerticalBlock'] { gap:0.6rem; }
[data-testid='stChatMessage'] [data-testid='stElementContainer']:has([data-testid='stDataFrame']),
[data-testid='stChatMessage'] [data-testid='stElementContainer']:has(.stButton) { margin-top:8px; }
[data-testid='stChatMessage']:has([data-testid='stChatMessageAvatarUser']) { margin:12px 0 0; }
div.call { font-family:var(--mono); font-size:12.5px; line-height:1.6; background:var(--card); border-radius:10px;
           padding:10px 14px; color:var(--ink); overflow-wrap:anywhere; }
div.call .fn { color:var(--accent); } div.call .res { color:var(--muted); }
/* buttons: one solid blue primary action; everything else quiet */
.stButton > button, .stDownloadButton > button { border:none; border-radius:10px; min-height:40px; padding:0 16px;
    font-family:var(--sans); font-weight:500; font-size:14px; box-shadow:none; }
.stButton > button[kind='primary'] { background:var(--accent); color:#fff; }
.stButton > button[kind='primary']:hover { filter:brightness(1.1); color:#fff; }
.stButton > button[kind='primary']:disabled { background:var(--warm); color:var(--faint); }
.stButton > button[kind='secondary'], .stDownloadButton > button { background:var(--card); color:var(--ink); }
.stButton > button[kind='secondary']:hover, .stDownloadButton > button:hover { background:var(--warm); color:var(--ink); }
[data-testid='stSidebar'] .stButton > button { background:#1a1a1a; color:#fff; }
[data-testid='stSidebar'] .stButton > button:hover { background:#262626; color:#fff; }
[data-testid='stTextInput'] input { border-radius:10px; }
dl.plan { display:grid; grid-template-columns:130px 1fr; gap:10px 16px; margin:6px 0 12px; }
dl.plan dt { font-family:var(--mono); font-size:11.5px; color:var(--faint); padding-top:5px; }
dl.plan dd { margin:0; font-size:15px; font-weight:400; }
dl.plan .chips { display:flex; flex-wrap:wrap; gap:6px; }
dl.plan .chip { background:var(--card); border-radius:10px; padding:3px 10px; font-size:14px; }
[data-testid='stMain'] [data-testid='stTextInput'] > div > div { border:none; background:var(--card); border-radius:10px; }
[data-testid='stSidebar'] [data-testid='stTextInput'] > div > div { border:none; background:#1a1a1a; border-radius:10px; }
[data-testid='stSidebar'] [data-testid='stTextInput'] input { color:#fff; }
[data-testid='stChatMessage']:has([data-testid='stChatMessageAvatarUser']) p,
[data-testid='stChatMessage']:has([data-testid='stChatMessageAvatarUser']) li {
    font-family:var(--display); font-size:22px; font-weight:400; line-height:1.35; }
p.step { font-family:var(--mono); font-size:11px; line-height:1.4; color:var(--faint); margin:0 0 3px !important; font-weight:400; }
.stApp code { font-family:var(--mono); font-size:0.86em; background:transparent; color:var(--accent); padding:0; }
[data-testid='stChatInput'] { border-radius:14px; }
[data-testid='stSidebar'] p, [data-testid='stSidebar'] label { font-weight:300; }
</style>""" + report_view.CSS, unsafe_allow_html=True)
st.markdown('<h1 class="app-title">talent market scout</h1><p class="app-sub">A market brief for any role, '
            "from live job postings, with every claim linked to its source.</p>", unsafe_allow_html=True)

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

        picks = []
        all_options = pause.get("options") or [[] for _ in pause["questions"]]
        for i, q in enumerate(pause["questions"]):
            label = '<p class="step">clarify, waiting for you</p>\n\n' if i == 0 else ""
            st.markdown(label + f"**{q.replace('<', '&lt;')}**", unsafe_allow_html=True)
            options = all_options[i] if i < len(all_options) else []
            choice = (st.pills(q, options, key=f"pick{len(ss.chat)}_{i}", label_visibility="collapsed")
                      if options else None)
            typed = st.text_input("Or type your own answer", key=f"type{len(ss.chat)}_{i}",
                                  label_visibility="collapsed", placeholder="Or type your own answer")
            picks.append(typed.strip() or choice or "")
        if st.button("Send answers", type="primary", disabled=not any(picks)):
            say(", ".join(a or "(no answer)" for a in picks), role="user")
            run(Command(resume=picks))
            st.rerun()

elif pause and pause["type"] == "approve_plan":
    plan = pause["plan"]
    with st.chat_message("assistant"):
        st.markdown('<p class="step">search plan, waiting for you</p>', unsafe_allow_html=True)
        titles = "".join(f'<span class="chip">{html.escape(t)}</span>' for t in plan["title_variants"])
        st.markdown(
            '<dl class="plan">'
            f'<dt>Job titles</dt><dd class="chips">{titles}</dd>'
            f'<dt>Where</dt><dd>{html.escape(plan.get("location") or "whole country")} '
            f'({html.escape(plan["country_code"].upper())})</dd>'
            f'<dt>Posted within</dt><dd>{plan["max_days_old"]} days</dd>'
            f'<dt>Aim for</dt><dd>{plan["target_postings"]} postings</dd></dl>', unsafe_allow_html=True)
        if st.button("Approve plan", type="primary"):
            say("Approved.", role="user")
            run(Command(resume="yes"))
            st.rerun()
    edit = st.chat_input("Or describe a change, e.g. last 14 days only")
    if edit:
        say(edit, role="user")
        run(Command(resume=edit))
        st.rerun()

elif "brief_markdown" in values:
    brief = values["brief"]
    sources = values.get("analysis_postings") or []
    st.markdown(report_view.render(brief, values.get("market_facts", {}), sources), unsafe_allow_html=True)
    if sources:
        st.markdown(f'<p class="step" style="margin-top:28px !important">all {len(sources)} postings analysed</p>',
                    unsafe_allow_html=True)
        st.dataframe(_posting_rows(sources, n=len(sources)), hide_index=True,
                     use_container_width=True, column_config=LINK_COL, height=300)
    cur = (values.get("market_facts", {}).get("compensation") or {}).get("currency", "")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Brief (Markdown)", values["brief_markdown"],
                       file_name="brief.md", mime="text/markdown", use_container_width=True)
    c2.download_button("Sources with links (CSV)", citations.sources_csv(sources, brief.get("sources", []), cur),
                       file_name="sources.csv", mime="text/csv", use_container_width=True)
    c3.download_button("Brief (JSON)", json.dumps(brief, indent=2, ensure_ascii=False),
                       file_name="brief.json", mime="application/json", use_container_width=True)
    new_request = st.chat_input("Start a new search, e.g. Data Analyst, Bangalore")
    if new_request:
        start(new_request, user_id, review_plan)
        st.rerun()

else:
    if not ss.chat:
        with st.chat_message("assistant"):
            st.markdown("Who are you hiring, and where? For example **Data Analyst, Bangalore** "
                        "or **Engineer, Texas**.")
    request = st.chat_input("Who are you hiring? e.g. Engineer, Texas")
    if request:
        start(request, user_id, review_plan)
        st.rerun()
