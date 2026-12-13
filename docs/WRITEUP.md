# Talent Market Scout Agent: write-up

## Architecture

The agent is a LangGraph `StateGraph` of ten nodes over one typed state (`ScoutState`). The guiding split is **LLM for language, Python for numbers**. The model:

- parses the request
- chooses search calls
- extracts skills
- writes the prose

Every count, median and percentage is computed in code from the fetched postings, so each figure in the brief traces back to real data.

Flow:

1. `intake`, then a conditional edge: clarify or go to `plan`.
2. `plan` → `approve_plan`.
3. `fetch`, then a conditional edge: `broaden` and fetch again (at most twice), or go to `prepare_analysis`.
4. Fan out with the **Send API** to parallel `analyse_batch` nodes.
5. `merge_results` → `write_brief`.

State fields that collect values from several places (`batch_results`, `errors`, `assumptions`, `qa_log`) use `operator.add` reducers. That is what lets parallel batches write results without overwriting each other.

The two routing decisions are plain Python functions on the state, not instructions buried in a prompt, so the graph shows exactly when and why the agent loops. Broadening is deterministic (retry 1: older postings and looser titles; retry 2: whole country) so retries are predictable.

Structured output uses Claude's native JSON-schema mode with Pydantic validation, wrapped in a retry and a fallback model. LangChain's default structured output forces a tool call, which Claude Opus 5.5 rejects. After the LLM writes the brief, code overwrites what must be exact:

- confidence tags, from the posting count behind each insight (High ≥ 30, Medium 10–29, Low < 10)
- the salary band, from the computed middle 50%
- the run notes

## Human-in-the-loop

There are two pauses, both using `interrupt()` with a `MemorySaver` checkpointer:

1. **`clarify`**, when the request is ambiguous ("Engineer, Texas"). It shows 1–3 targeted questions.
2. **`approve_plan`**, which shows the search plan. The user approves it or edits it in free text, which the LLM applies.

The caller reads the pending interrupt from the saved state, collects input and calls `graph.invoke(Command(resume=...))` with the same `thread_id`. LangGraph reloads the state and re-runs the paused node, and this time `interrupt()` returns the user's input. After a clarification, the graph loops back to `intake` to re-assess with the answers in state. If answers stay vague for two rounds, the agent proceeds with the most common reading and records that in the run notes rather than asking forever. The CLI and the Streamlit UI drive the pauses the same way.

## Failure modes (honest)

- **Relevance filter is lexical.** It needs every core word of a title variant in the posting title. It can drop good matches with unusual titles ("Insights Analyst" for "Data Analyst") and keep near-misses.
- **Salary period is guessed** from thresholds when Adzuna data leaks hourly or monthly figures. Figures near the thresholds can be misread; the outlier filter limits but does not remove that risk.
- **Dedupe undercounts** employers who post several identical openings in the same city.
- **Hiring outlook is the model's judgement** from demand signals only (volume, recency, employer concentration). There is no candidate-supply data, so "Hard to fill" really means "high demand relative to what we can see".
- **Skill extraction sees truncated descriptions** and depends on the model's canonical naming. The merge step reduces but does not eliminate near-duplicates.
- **Single source.** Adzuna coverage varies by country; thin markets produce Low-confidence briefs (by design, but still thin).
- **Agent SDK backend emulates tool calls** as schema-constrained JSON instead of native tool-use blocks, and starts a CLI process per call, so it is slower than the direct API.
- **The checkpointer is in memory,** so a paused run is lost if the process restarts.

## What's next

- Persistent checkpointer (SQLite or Postgres) and a deployed UI with rate limiting.
- Embedding-based relevance and title clustering instead of word matching.
- A second jobs source, with cross-source dedupe.
- Evaluation set: hand-labelled postings to measure skill-extraction precision and salary parsing.
- Trend view (this month vs last) and salary by seniority.
- Currency conversion with dated exchange rates, shown alongside local figures.
