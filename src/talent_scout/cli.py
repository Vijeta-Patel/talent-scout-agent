"""Command-line runner. Shows each node as it runs and handles both pauses.

Usage:
  talent-scout "Data Analyst, Bangalore"
  talent-scout "Engineer, Texas" --answer "Software engineer" --answer "Austin" --yes
  talent-scout "Data Analyst, Bangalore" --yes --save samples/clear_request

How resuming works here: every run gets a thread_id. When the graph hits
interrupt(), streaming stops. We read the pending interrupt from the saved
state, ask the user, then call the graph again with Command(resume=answer)
on the same thread_id, and it continues from the paused node.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.prompt import Prompt

from . import adzuna, citations
from .graph import build_graph
from .memory import load_store, save_store

console = Console()

NODE_LABELS = {
    "intake": "Reading the request",
    "clarify": "Got your answers",
    "plan": "Drafted a search plan",
    "approve_plan": "Search plan settled",
    "fetch": "Fetched postings",
    "broaden": "Too few postings: broadening the search",
    "prepare_analysis": "Chose postings to analyse",
    "analyse_batch": "Analysed a batch",
    "merge_results": "Merged batches and computed the numbers",
    "write_brief": "Wrote the brief",
}


def _describe(node: str, update: dict[str, Any] | None) -> str:
    update = update or {}
    extra = ""
    if node == "intake" and "is_clear" in update:
        extra = (f" -> role='{update.get('role')}', location='{update.get('location')}', "
                 f"clear={update.get('is_clear')}")
    elif node == "fetch":
        extra = f" -> {len(update.get('postings', []))} unique, {update.get('relevant_count', 0)} relevant"
    elif node == "broaden":
        extra = f" (retry {update.get('broaden_retries')})"
    elif node == "prepare_analysis":
        extra = f" -> {len(update.get('analysis_postings', []))} postings"
    elif node == "analyse_batch":
        b = (update.get("batch_results") or [{}])[0]
        extra = f" #{b.get('batch_index')} ({len(b.get('skills', {}))} postings)"
    for err in update.get("errors", []) or []:
        extra += f"\n    [yellow]handled error:[/yellow] {err}"
    return f"[green]-[/green] {NODE_LABELS.get(node, node)}{extra}"


def _ask_clarify(questions: list[str], scripted: list[str]) -> list[str]:
    console.print("\n[bold cyan]The agent needs a bit more detail:[/bold cyan]")
    answers = []
    for q in questions:
        if scripted:
            a = scripted.pop(0)
            console.print(f"  [cyan]?[/cyan] {q}\n    [dim](scripted answer)[/dim] {a}")
        elif sys.stdin.isatty():
            a = Prompt.ask(f"  [cyan]?[/cyan] {q}")
        else:
            a = ""
        answers.append(a)
    return answers


def _ask_plan(plan: dict[str, Any]) -> str:
    console.print("\n[bold cyan]Proposed search plan:[/bold cyan]")
    console.print_json(json.dumps(plan))
    if not sys.stdin.isatty():
        return "yes"
    return Prompt.ask("Approve? Press Enter to approve, or describe changes", default="yes")


def run(request: str, answers: list[str], auto_approve: bool, user_id: str) -> dict[str, Any]:
    store = load_store()
    graph = build_graph(store=store)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    payload: Any = {"request": request, "user_id": user_id, "auto_approve_plan": auto_approve}
    scripted = list(answers)

    while True:
        for chunk in graph.stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node != "__interrupt__":
                    console.print(_describe(node, update))
        snapshot = graph.get_state(config)
        if not snapshot.interrupts:
            break
        pause = snapshot.interrupts[0].value
        if pause["type"] == "clarify":
            payload = Command(resume=_ask_clarify(pause["questions"], scripted))
        else:
            payload = Command(resume=_ask_plan(pause["plan"]))

    save_store(store)
    return graph.get_state(config).values


def save_outputs(values: dict[str, Any], out_dir: Path, request: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(json.dumps(values["brief"], indent=2, ensure_ascii=False))
    (out_dir / "brief.md").write_text(values["brief_markdown"])
    cur = (values.get("market_facts", {}).get("compensation") or {}).get("currency", "")
    (out_dir / "sources.csv").write_text(citations.sources_csv(
        values.get("analysis_postings", []), values["brief"].get("sources", []), cur))
    qa = values.get("qa_log", [])
    lines = [f"# Run transcript\n", f"**Request:** {request}\n", "## Clarifying questions asked\n"]
    lines += [f"- **Q:** {x['question']}\n  **A:** {x['answer']}" for x in qa] or ["- None: the request was clear, so the agent skipped the pause."]
    lines += ["\n## Search plan (after review)\n", "```json", json.dumps(values.get("plan", {}), indent=2), "```",
              f"\nPlan review: {values.get('plan_review', '')}"]
    (out_dir / "questions.md").write_text("\n".join(lines) + "\n")
    console.print(f"\n[bold]Saved to {out_dir}/[/bold]")


def main() -> None:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--answer", action="append", default=[], help="Pre-supply a clarifying answer (repeatable)")
    ap.add_argument("--yes", action="store_true", help="Auto-approve the search plan (skip pause 2)")
    ap.add_argument("--save", type=Path, help="Directory to save brief.json, brief.md, sources.csv, questions.md")
    ap.add_argument("--user", default="default", help="User id for remembered preferences")
    args = ap.parse_args()

    values = run(args.request, args.answer, args.yes, args.user)
    if "brief_markdown" not in values:
        console.print("[red]The run ended without a brief.[/red]")
        sys.exit(1)
    console.print()
    console.print(Markdown(values["brief_markdown"]))
    console.print(f"[dim]Adzuna HTTP calls this run: {adzuna.calls_used()} "
                  f"(cached searches cost none)[/dim]")
    if args.save:
        save_outputs(values, args.save, args.request)


if __name__ == "__main__":
    main()
