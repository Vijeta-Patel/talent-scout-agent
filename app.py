"""Minimal web UI (good-to-have). Run with:  uv run streamlit run app.py

Streamlit re-runs this whole script on every click, so anything that must
survive between clicks lives in st.session_state (the thread_id and the log)
or in st.cache_resource (the compiled graph, which holds the MemorySaver
checkpointer and the long-term Store). Pausing and resuming therefore works
the same way as in the CLI: read the pending interrupt from the saved state,
show it, and resume the same thread with Command(resume=...).
"""

from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.types import Command

from talent_scout.cli import NODE_LABELS
from talent_scout.graph import build_graph
from talent_scout.memory import load_store, save_store

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


@st.cache_resource
def get_graph():
    store = load_store()
    return build_graph(store=store), store


graph, store = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("log", [])


def config():
    return {"configurable": {"thread_id": ss.thread_id}}


def run(payload) -> None:
    with st.status("Agent working...", expanded=True) as status:
        for chunk in graph.stream(payload, config(), stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    continue
                line = NODE_LABELS.get(node, node)
                if node == "fetch":
                    line += f": {len(update.get('postings', []))} unique, {update.get('relevant_count', 0)} relevant"
                for err in (update or {}).get("errors", []) or []:
                    line += f"  (handled error: {err})"
                ss.log.append(line)
                st.write("✓ " + line)
        status.update(label="Paused for your input" if pending() else "Done", state="complete")
    save_store(store)


def pending():
    if not ss.thread_id:
        return None
    snap = graph.get_state(config())
    return snap.interrupts[0].value if snap.interrupts else None


st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief from live Adzuna postings.")

with st.sidebar:
    st.subheader("New run")
    with st.form("start"):
        request = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore")
        user_id = st.text_input("Your name (for remembered preferences)", value="default")
        review_plan = st.checkbox("Let me review the search plan", value=True)
        if st.form_submit_button("Run agent", type="primary") and request.strip():
            ss.thread_id = str(uuid.uuid4())
            ss.log = []
            run({"request": request.strip(), "user_id": user_id, "auto_approve_plan": not review_plan})
            st.rerun()
    if ss.log:
        st.subheader("Steps")
        for line in ss.log:
            st.write("✓ " + line)

pause = pending()

if pause and pause["type"] == "clarify":
    st.info("The request is ambiguous. Please answer:")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(pause["questions"])]
        if st.form_submit_button("Continue", type="primary"):
            run(Command(resume=answers))
            st.rerun()

elif pause and pause["type"] == "approve_plan":
    st.info("Review the search plan before the agent fetches postings.")
    plan = pause["plan"]
    st.json(plan)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Approve plan", type="primary"):
            run(Command(resume="yes"))
            st.rerun()
    with col2:
        with st.form("edit_plan"):
            edit = st.text_input("Or describe changes", placeholder="e.g. add 'BI Analyst', last 60 days only")
            if st.form_submit_button("Apply changes") and edit.strip():
                run(Command(resume=edit.strip()))
                st.rerun()

elif ss.thread_id:
    values = graph.get_state(config()).values
    if "brief_markdown" in values:
        st.markdown(values["brief_markdown"])
        c1, c2 = st.columns(2)
        c1.download_button("Download brief (JSON)", json.dumps(values["brief"], indent=2),
                           file_name="brief.json", mime="application/json")
        c2.download_button("Download brief (Markdown)", values["brief_markdown"],
                           file_name="brief.md", mime="text/markdown")
else:
    st.write("Enter a hiring request in the sidebar to start. Try **Data Analyst, Bangalore** "
             "(clear) or **Engineer, Texas** (ambiguous: the agent will ask you questions).")
