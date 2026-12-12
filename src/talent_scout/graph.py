"""Wires the nodes into a LangGraph StateGraph.

    START
      |
    intake  <-------------------.
      |  route_after_intake      |
      |-- unclear --> clarify ---'      (PAUSE 1: interrupt)
      |-- clear
    plan
      |
    approve_plan                        (PAUSE 2: interrupt, optional)
      |
    fetch  <--------------------.
      |  route_after_fetch       |
      |-- too few --> broaden ---'      (at most 2 retries)
      |-- enough / retries used up
    prepare_analysis
      |  fan_out_batches  (Send x N, parallel)
    analyse_batch  analyse_batch  ...
      |
    merge_results
      |
    write_brief
      |
     END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None, store: BaseStore | None = None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan", nodes.plan)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch", nodes.fetch)
    g.add_node("broaden", nodes.broaden)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("merge_results", nodes.merge_results)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    # Decision 1: clarify or skip
    g.add_conditional_edges("intake", nodes.route_after_intake, ["clarify", "plan"])
    g.add_edge("clarify", "intake")  # re-assess with the answers added
    g.add_edge("plan", "approve_plan")
    g.add_edge("approve_plan", "fetch")
    # Decision 2: enough postings or fetch again
    g.add_conditional_edges("fetch", nodes.route_after_fetch, ["broaden", "prepare_analysis"])
    g.add_edge("broaden", "fetch")
    # Map-reduce: one parallel analyse_batch per batch via Send
    g.add_conditional_edges("prepare_analysis", nodes.fan_out_batches, ["analyse_batch", "merge_results"])
    g.add_edge("analyse_batch", "merge_results")
    g.add_edge("merge_results", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)
