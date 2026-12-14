# Talent Market Scout Agent: write-up

## Architecture

A LangGraph `StateGraph` of ten nodes over one typed state, `ScoutState`. The rule throughout: **the LLM handles language, Python handles numbers.** The model parses the request, picks the searches, extracts skills and writes the prose. Every count, median and share is computed in code.

1. `intake` → conditional edge: `clarify` (which loops back to `intake`) or `plan`.
2. `plan` → `approve_plan` → `fetch`. In `fetch` the model calls the `search_jobs` `@tool` in a loop I control, with limits on rounds, postings and API calls.
3. Conditional edge: `broaden` and fetch again, at most twice, by fixed rules (older postings and looser titles, then the whole country), or continue.
4. `prepare_analysis` fans out with **Send** to parallel `analyse_batch` nodes; `merge_results` computes the facts; then `write_brief`.

The routing decisions are plain functions on the state, so the graph itself shows when the agent loops. `operator.add` reducers on `batch_results`, `qa_log`, `errors` and `assumptions` let parallel nodes add to the state without overwriting each other. Every model output is a Pydantic schema (Claude JSON-schema mode, one retry, then a fallback model). After the brief is drafted, code sets what must be exact: confidence from the evidence count (High ≥ 30, Medium 10–29, Low < 10), the salary band from the middle 50%, and the run notes. Code also attaches **citations**: each claim links to the analysed postings behind it. These are stored in the brief, so the UI, `brief.md`, `brief.json` and `sources.csv` share the same numbered sources. A LangGraph **Store** remembers each user's currency and last search across runs.

## Human-in-the-loop

There are two `interrupt()` pauses, saved by a `MemorySaver` checkpointer:

1. **`clarify`**, for ambiguous requests ("Engineer, Texas"): 1–3 questions, each with clickable answers or free text.
2. **`approve_plan`**: the user approves the search plan, or edits it in plain English and the LLM applies the edit.

The UI reads the pending interrupt from the saved state, then calls `graph.invoke(Command(resume=...))` on the same `thread_id`. LangGraph re-runs the paused node, and this time `interrupt()` returns the user's input. `intake` then re-assesses with the answers in state. If the answers are still vague after two rounds, it goes ahead with the most likely reading and records it as an assumption.

## Failure modes (honest)

- **Lexical relevance filter.** A title must contain every core word of a variant, so "Insights Analyst" is dropped for "Data Analyst" and some near-misses pass.
- **Keyword-matched citations.** Only sentences that name pay, an employer, a skill, recency or a title get a citation. A skill citation can point to an ad that only mentions the word in passing.
- **Thin, guessed pay data.** The salary period is inferred from thresholds, and most ads disclose no pay: in the Austin run, only 16 of 89 did.
- **Dedupe undercounts** an employer posting identical openings in one city. Skills come from truncated descriptions.
- **The outlook is a judgement** from demand signals only; there is no candidate-supply data.
- **Memory can bias the questions** ("software, like your last search").
- **One data source, and paused runs live only in memory**, so a restart loses them.

## What's next

- A persistent checkpointer and a deployed UI with rate limiting.
- Embedding-based relevance instead of word matching.
- Model-proposed citations verified in code, so general sentences also link to evidence.
- A second jobs source with cross-source dedupe.
- A labelled evaluation set for skill extraction and pay parsing; then trends over time and pay by seniority.
