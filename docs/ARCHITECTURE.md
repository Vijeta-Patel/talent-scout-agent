# Architecture, piece by piece

This guide explains every component of the agent in the order a request flows through it. It's written so you can explain the code live in an interview.

## 1. The big idea

An "agent" here is a **graph**: boxes (nodes) that each do one job, connected by arrows (edges). Some arrows are **decisions**: a function looks at the current state and picks the next box. LangGraph runs the graph and passes one shared object, the **state**, from node to node.

Three rules shaped the design:

1. **The LLM does language; Python does numbers.** The model parses requests, picks search terms, extracts skills and writes prose. Every count, median and percentage is computed in code (`analysis.py`), so each number traces back to real postings.
2. **Decisions live in the graph, not hidden inside prompts.** "Ask the user?" and "Fetch again?" are conditional edges with plain Python conditions you can read.
3. **Nothing external is allowed to crash a run.** API errors, LLM failures and empty results become notes in the brief, not stack traces.

## 2. State (`state.py`)

`ScoutState` is a `TypedDict`, a dictionary with declared field names and types. Each node returns only the fields it changed, and LangGraph merges that into the state.

| Group | Fields | Written by |
|---|---|---|
| Request | `request`, `user_id`, `role`, `location`, `country_code`, `seniority`, `work_mode`, `currency`, `remembered_prefs` | caller, `intake` |
| Clarification | `is_clear`, `pending_questions`, `clarify_rounds`, `qa_log`, `assumptions` | `intake`, `clarify` |
| Search | `plan`, `plan_review`, `auto_approve_plan`, `postings`, `relevant_count`, `broaden_retries`, `search_shortfall`, `errors` | `plan`, `approve_plan`, `fetch`, `broaden` |
| Analysis | `analysis_postings`, `batch_results`, `market_facts` | `prepare_analysis`, `analyse_batch`, `merge_results` |
| Output | `brief`, `brief_markdown` | `write_brief` |

**Reducers.** Most fields are simply overwritten. Four fields are annotated with `operator.add`: `qa_log`, `assumptions`, `errors` and `batch_results`. For those, LangGraph *appends* new values instead of replacing old ones. This is essential for `batch_results`: several parallel `analyse_batch` nodes write to it in the same step, and without the reducer only the last batch would survive.

`BatchInput` is a separate, smaller type: the private input each parallel batch receives (see section 7).

## 3. Intake (`nodes.intake`)

- Sends the request, any earlier Q&A and remembered preferences to the LLM.
- Gets back a `ParsedRequest` Pydantic object: role, location, country code, optional fields, `is_clear`, up to 3 `questions` and `assumptions`.
- The system prompt (`prompts.INTAKE`) defines ambiguity concretely: a bare "Engineer" or a bare US state is ambiguous; seniority and currency are never worth asking about unless hinted.

**Guardrail against endless questions.** After `max_clarify_rounds` (2), the prompt tells the model it *must* proceed, and the code forces `is_clear=True` regardless. The interpretation it chose is recorded in `assumptions` and shows up in the run notes.

**Currency.** Pay is reported in the currency of the postings' country (INR for India, USD for the US). If the user asked for another currency, the brief says so instead of silently converting.

## 4. Decision 1: clarify or skip (`route_after_intake`)

```python
return "plan" if state.get("is_clear") else "clarify"
```

That's the whole decision. It's registered with `add_conditional_edges("intake", route_after_intake, ["clarify", "plan"])`.

## 5. The human-in-the-loop pause (`nodes.clarify`)

```python
answers = interrupt({"type": "clarify", "questions": questions})
```

What happens, step by step:

1. The first time this line runs, `interrupt()` **stops the graph** and hands the questions to whoever called it.
2. The **checkpointer** (`MemorySaver`, set in `graph.build_graph`) has saved the state under the run's `thread_id`.
3. The caller (CLI or web UI) reads the pending interrupt with `graph.get_state(config).interrupts`, shows the questions and collects answers.
4. The caller calls `graph.invoke(Command(resume=answers), config)` **with the same `thread_id`**.
5. LangGraph reloads the saved state and **re-runs `clarify` from its first line**. This time `interrupt()` returns the answers instead of pausing.
6. `clarify` appends the Q&A to `qa_log`, increments `clarify_rounds`, and the edge `clarify → intake` sends the run back to re-assess the request with the answers.

Because the node re-runs from the top, nothing with side effects happens before `interrupt()`.

Answers can arrive as a list (one per question), a dict, or a single string. All three are normalised.

## 6. Plan, approval, fetch, broaden

**`plan`** asks the LLM for a `SearchPlan`: 2–5 title variants employers really use, location, date window and target count. `_clamp_plan` then forces sane bounds in code (7–120 days, at most `MAX_POSTINGS`, at least one title).

**`approve_plan`** is the **second pause** (a good-to-have). The user can:

- approve (`yes`, `ok`, Enter)
- send a dict of field edits (from a UI)
- type free text such as *"add BI Analyst, last 60 days only"*: the LLM applies it to the plan and returns a `PlanReview`

`--yes` in the CLI (or unticking the box in the UI) sets `auto_approve_plan`, which skips this pause.

**`fetch`** is where **tool calling** happens:

- `llm.tool_model([search_jobs])` binds the `@tool` to the model, so the model sees the tool's name, docstring and argument schema.
- The node runs a small, **bounded** loop: ask the model, execute every `search_jobs` call it requested, return a short `ToolMessage` summary (count, sample titles, any error), and repeat. The loop stops after 4 rounds, at the posting cap, or when the model stops calling tools.
- The model only sees summaries, never full postings, which keeps its context small and cheap. The full postings stay in Python.
- **Safety net:** if the model made no tool calls at all, the node searches each title variant directly.

After fetching, postings are **deduplicated** (same Adzuna id, or same title + employer + location) and filtered for **relevance**: a posting counts only if its title contains all the core words of a title variant. Adzuna matches keywords anywhere in the ad, so "data analyst" also returns "Data Entry Operator", and this filter drops it.

Why a hand-written loop instead of a prebuilt ReAct agent? It makes the limits (rounds, posting cap, what the model sees) explicit and easy to explain.

## 7. Decision 2: enough postings? (`route_after_fetch`) and `broaden`

```python
if relevant_count >= MIN_POSTINGS: return "prepare_analysis"
if broaden_retries < 2:            return "broaden"
return "prepare_analysis"          # give up broadening, continue with what we have
```

`broaden` widens the search with **deterministic rules**, so retries are predictable:

- **Retry 1:** look further back (at least 60 days) and add looser titles (seniority words removed).
- **Retry 2:** search the whole country instead of one city.

Each retry adds an assumption line, and `prepare_analysis` records a `search_shortfall` if the run is still below target. Both appear in the brief.

## 8. Parallel analysis with Send (map-reduce)

**`prepare_analysis`** picks the postings to analyse (the relevant ones, or all fetched postings if none matched, recorded as an assumption).

**`fan_out_batches`** is a conditional edge that returns a *list* of `Send` objects:

```python
Send("analyse_batch", BatchInput(batch_index=..., postings=chunk, role=...))
```

Each `Send` starts its own copy of `analyse_batch` with its own small input, and LangGraph runs them **in parallel** in the same step. Batches are `BATCH_SIZE` (default 60) postings, so a run with 300 postings becomes 5 parallel LLM calls, each well inside the context window. This satisfies the "over 200 postings" requirement for any size.

**`analyse_batch`** asks the LLM for a `BatchSkills` object: a list of canonical skill names for each posting id. Unknown ids are dropped. If a batch fails, its error is recorded and the other batches still count.

**`merge_results`** is the reduce step:

1. Collects all batch outputs (concatenated by the `operator.add` reducer).
2. Asks the LLM once to map every raw skill name to a canonical one (`SkillMerge`), so "Postgres" and "postgresql" become "PostgreSQL". A built-in alias table in `analysis.py` covers common cases even if this call fails.
3. Counts each skill **at most once per posting**.
4. Computes demand (volume, recency, top employers, employer concentration) and compensation (median, middle 50%, share disclosing pay) in `analysis.py`.

**Salary handling** (`analysis.posting_salary`, `annualise`, `compensation`):

- Adzuna's own salary *estimates* (`salary_is_predicted = 1`) are **not** counted as disclosed pay.
- Midpoint of min and max; values that look hourly or monthly (by currency-specific thresholds) are converted to annual.
- Outliers outside 1/4× to 4× the median are dropped and counted.
- With no disclosed pay, no band is recommended, and the brief says so.

## 9. Writing the brief (`nodes.write_brief`)

The LLM receives only the computed `market_facts` JSON and returns a `BriefDraft`: summary, 4–7 insights with posting counts, suggested title, lead skills and hiring outlook. Then code takes over everything that must be exact:

- **Confidence is enforced from the evidence count:** High ≥ 30 postings, Medium 10–29, Low < 10. Whatever level the model wrote is replaced. A claimed count can't exceed the number of postings analysed.
  - *Why these thresholds:* below about 10 postings, one employer can dominate the signal; from about 30, medians and top-N lists stop moving much between runs.
- **Salary band** = the computed middle 50% (p25 to p75) of disclosed pay.
- **Run notes** are assembled from state: Q&A, plan review, counts, retries, shortfall, assumptions and errors. They are never written by the LLM.

If the LLM fails here even after the fallback, a minimal rule-based brief is written from the facts, so the run still produces output.

Finally, the user's working defaults (country, currency, last role) are saved to long-term memory, and the brief is rendered to Markdown (`render.py`).

## 10. LLM reliability (`llm.py`)

Four layers, from the inside out:

1. The Anthropic client retries transient HTTP errors itself (`max_retries=2`).
2. **Structured outputs** (`method="json_schema"`): the response is constrained to the Pydantic schema, then validated by Pydantic.
3. `.with_retry(stop_after_attempt=2)` asks again if parsing still fails.
4. `.with_fallbacks([...])` switches to a second model (`LLM_FALLBACK_MODEL`) if the main one keeps failing.

Why `json_schema` and not LangChain's default? The default (`function_calling`) works by *forcing* a tool call, and Claude Opus 5.5 rejects forced tool choice. Native structured outputs avoid that and are stricter anyway.

### Two backends, one interface (`agent_sdk_chat.py`)

`_chat(model)` returns either `ChatAnthropic` (direct API, needs `ANTHROPIC_API_KEY`) or `ChatClaudeAgentSDK` (the Claude Agent SDK, which runs the local Claude Code CLI and uses its login). `LLM_BACKEND=auto` picks the API when a key is set.

`ChatClaudeAgentSDK` is a LangChain `BaseChatModel`, so the retry and fallback layers above wrap it exactly as they wrap `ChatAnthropic`. Each LangChain feature maps onto one SDK feature:

| LangChain | Agent SDK |
|---|---|
| `invoke(messages)` | one `query()`; system messages become `system_prompt`, the rest is rendered as a transcript |
| `with_structured_output(Schema)` | `output_format={"type": "json_schema", ...}`, then `Schema.model_validate` |
| `bind_tools([search_jobs])` | structured output of `{text, tool_calls: [{name, args}]}`, where `args` is constrained to the tool's own JSON schema; returned as normal `AIMessage.tool_calls` |

So in the fetch node the model still decides which searches to run, and the code still runs the LangChain `@tool` and feeds back `ToolMessage` summaries. The difference from native tool use is only the wire format. Every SDK call passes `tools=[]` (the model gets no file or shell tools) and `setting_sources=[]` (no local CLAUDE.md or settings leak into the prompt). An SDK error or missing structured output raises, which is what triggers `with_retry` and the fallback model.

## 11. Long-term memory (`memory.py`)

LangGraph has two kinds of memory:

| | Checkpointer (`MemorySaver`) | Store (`InMemoryStore`) |
|---|---|---|
| Scope | One run (one `thread_id`) | Across all runs |
| Used for | Pausing and resuming | User preferences |

Nodes receive the store by declaring a `store: BaseStore` parameter, and LangGraph injects it. Preferences live under namespace `("preferences", user_id)`. The store is saved to `.data/memory.json` (gitignored) after each run and reloaded at startup, so preferences survive restarts.

## 12. Adzuna client (`adzuna.py`) and the tool (`tools.py`)

- One HTTP call per page of 50 results, with a 15-second timeout.
- Retries with exponential backoff (1.5s, 3s, 6s) on 429 rate limits, 5xx errors and timeouts. Bad credentials and bad queries fail fast with a clear message.
- **Never raises:** `search()` returns `(postings, error)`, and errors flow into the run notes.
- `normalise()` flattens each raw posting to the handful of fields the agent uses, with safe defaults for anything missing.

## 13. Interfaces

- **`cli.py`** streams node updates (`stream_mode="updates"`) so you can watch the graph run. It handles both pauses, and `--answer` / `--yes` allow scripted runs.
- **`app.py`** is a Streamlit UI. Streamlit re-runs the script on every click, so the compiled graph (with its checkpointer and store) is cached with `st.cache_resource`, and the `thread_id` lives in `st.session_state`. Pausing and resuming then work exactly as in the CLI.

## 14. Testing (`tests/`)

The tests replace only the two external services, with `FakeLLM` / `FakeToolModel` and `FakeAdzuna`. The real graph runs end to end: interrupts and resumes, both routing decisions, `Send` fan-out, analysis and rendering. Covered:

- clear request (no pause)
- ambiguous request (pause and resume)
- vague answers (stops after 2 rounds)
- plan edit and plan approval
- niche role (broadens twice, then reports the shortfall)
- more than 200 postings (multiple parallel batches)
- API errors, a model that makes no tool calls, and an LLM failure during the brief
- confidence enforcement, skill merging, memory persistence
- unit tests for salary handling, dedupe, relevance and Adzuna retries
