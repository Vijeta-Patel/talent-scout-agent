# Talent Market Scout Agent

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request such as *"Data Analyst, Bangalore"* into an evidence-backed **talent market brief**:

- how many jobs are open
- what they pay
- which skills employers want
- how hard the role will be to hire

The agent asks clarifying questions when the request is ambiguous, lets you approve its search plan, pulls real postings from the **Adzuna** jobs API through tool calling, and analyses them in parallel batches. It writes the brief as validated JSON plus readable Markdown.

> Every number in the brief is computed in Python from the fetched postings. The LLM only extracts skill names and writes the prose; it never produces the counts, medians or percentages.

## How it works

```mermaid
graph TD
    START([start]) --> intake
    intake -->|request unclear| clarify[["clarify<br/>(PAUSE: interrupt)"]]
    clarify -->|resume with answers| intake
    intake -->|request clear| plan
    plan --> approve[["approve_plan<br/>(PAUSE: interrupt)"]]
    approve --> fetch["fetch<br/>(LLM calls search_jobs tool)"]
    fetch -->|too few postings,<br/>retries left| broaden
    broaden --> fetch
    fetch -->|enough, or 2 retries used| prepare[prepare_analysis]
    prepare -->|Send x N| b1[analyse_batch]
    prepare -->|Send x N| b2[analyse_batch]
    prepare -->|Send x N| b3[analyse_batch ...]
    b1 --> merge[merge_results]
    b2 --> merge
    b3 --> merge
    merge --> write[write_brief]
    write --> END([end])
```

| Step | Node(s) | What happens |
|---|---|---|
| 1. Intake | `intake` | The LLM parses the request into typed fields (role, location, country, seniority, work mode) and decides whether the request is clear |
| 2. Clarify | `clarify` | **Pause.** `interrupt()` shows 1–3 questions and the run resumes with `Command(resume=answers)`. After 2 rounds of vague answers it proceeds and records its assumptions |
| 3. Plan + gather | `plan`, `approve_plan`, `fetch`, `broaden` | Drafts a plan (title variants, location, date range, target), then a second **pause** to approve or edit it. The model decides which `search_jobs` calls to make. Results are deduplicated and filtered for relevance. Too few postings → broaden and fetch again, at most twice |
| 4. Analyse | `prepare_analysis`, `analyse_batch` ×N, `merge_results` | Postings are split into batches and sent to parallel `analyse_batch` nodes with LangGraph's **Send API**. Skill variants are merged; demand, pay and skills are computed in code |
| 5. Brief | `write_brief` | The LLM writes summary, insights and outlook as a **Pydantic** model. Code enforces confidence thresholds, the salary band and the run notes |

The full piece-by-piece explanation is in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Vijeta-Patel/talent-scout-agent.git
cd talent-scout-agent
uv sync
cp .env.example .env
```

Fill in `.env`:

| Variable | Where to get it |
|---|---|
| `ANTHROPIC_API_KEY` | Optional. [Claude Console](https://platform.claude.com/) → API keys. Leave empty to use the Claude Agent SDK instead (below). |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free account at [developer.adzuna.com](https://developer.adzuna.com/) |

**Protecting a free Adzuna quota.** Free keys allow only a small number of calls, so the client has two guards:

- `ADZUNA_MAX_CALLS_PER_RUN` (default 4) caps real HTTP calls per run, retries included. Each call is one page of 50 postings. One call is held in reserve for each broaden retry still possible, so a thin first search can't block the "enough postings?" retry loop. When the budget is used up, the search stops and the brief notes it. With the default of 4, a run fetches at most 200 postings; raise it to show the >200 batching path on live data (the offline tests cover it with 340).
- `ADZUNA_CACHE_HOURS` (default 72) serves an identical search from `.data/adzuna_cache/` without a call, so rehearsing the same role and location is free.

**Two ways to reach Claude** (`LLM_BACKEND` in `.env`):

- `api`: `ChatAnthropic` with `ANTHROPIC_API_KEY`.
- `agent_sdk`: the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk), which drives the locally installed Claude Code CLI and uses its login, so no API key is needed. It requires `claude` on your PATH and a logged-in Claude Code.
- `auto` (the default) uses `api` when `ANTHROPIC_API_KEY` is set, otherwise `agent_sdk`.

Both backends sit behind the same LangChain interface, so the graph, the `@tool`, structured output, retries and the fallback model are identical. See `src/talent_scout/agent_sdk_chat.py`.

The defaults use `claude-opus-5-5` with `claude-sonnet-5-5` as the fallback model. Change `LLM_MODEL` / `LLM_FALLBACK_MODEL` to use others.

## Run it

**Command line** (shows each node as it runs):

```bash
uv run talent-scout "Data Analyst, Bangalore"
```

```bash
uv run talent-scout "Engineer, Texas"
```

Useful flags:

| Flag | Effect |
|---|---|
| `--yes` | Auto-approve the search plan (skip the second pause) |
| `--answer "..."` | Pre-supply clarifying answers, in order (repeatable) |
| `--save DIR` | Write `brief.json`, `brief.md` and `questions.md` |
| `--user NAME` | Whose remembered preferences to use |

**Web UI**:

```bash
uv run streamlit run app.py
```

**Regenerate the two sample runs** in `samples/`:

```bash
./scripts/make_samples.sh
```

**Tests** (offline: the LLM and Adzuna are replaced by fakes, so no keys are needed):

```bash
uv run pytest -q
```

## Requirements checklist

| Requirement | Where |
|---|---|
| LangGraph `StateGraph` with typed state | `src/talent_scout/state.py`, `graph.py` |
| Pause with `interrupt()`, resume with `Command(resume=...)` | `nodes.clarify`, `nodes.approve_plan`; resumed in `cli.py` / `app.py` |
| Checkpointer so a paused run resumes on the same thread | `MemorySaver` in `graph.build_graph` |
| Conditional edges for both decisions | `route_after_intake`, `route_after_fetch` |
| Jobs API as a LangChain `@tool` bound to the model | `tools.search_jobs`, `llm.tool_model`, `nodes.fetch` |
| Structured output through Pydantic | `schemas.py`, `llm.structured` (`json_schema` mode) |
| Batches over 200 postings, merged | `fan_out_batches` → `analyse_batch` → `merge_results` |
| Brief as JSON + Markdown with confidence tags, outlook, run notes | `nodes.write_brief`, `render.py` |
| Edge cases: >200 postings, niche roles, vague answers, messy pay, API errors | Covered by `tests/test_graph.py` and `tests/test_analysis.py` |
| *Good to have:* minimal web UI handling the pause | `app.py` |
| *Good to have:* second pause to approve/edit the plan | `nodes.approve_plan` |
| *Good to have:* parallel batches with `Send` | `nodes.fan_out_batches` |
| *Good to have:* retries / fallback model on malformed output | `llm.py` (`with_retry` + `with_fallbacks`) |
| *Stretch:* long-term memory with a LangGraph Store | `memory.py` (InMemoryStore persisted to `.data/memory.json`) |
| *Good to have:* deployed app | Not done: see limitations |

## Project layout

```
src/talent_scout/
  state.py     typed graph state (every field commented)
  schemas.py   Pydantic models for every LLM output and the final brief
  graph.py     wires nodes and edges into the StateGraph
  nodes.py     one function per node, plus the two routing functions
  prompts.py   all system prompts in one place
  tools.py     the search_jobs @tool
  adzuna.py    HTTP client: timeouts, retries/backoff, normalisation
  analysis.py  dedupe, relevance, salary normalisation, stats (pure Python)
  llm.py       model setup: structured output, retry, fallback model, backend switch
  agent_sdk_chat.py  LangChain chat model backed by the Claude Agent SDK
  memory.py    long-term preferences (LangGraph Store)
  render.py    brief -> Markdown
  cli.py       terminal runner
app.py         Streamlit web UI
tests/         offline end-to-end and unit tests
samples/       two real runs (clear and ambiguous)
docs/          architecture guide and write-up
```

## Known limitations

- **Adzuna only.** One source means one view of the market. Some employers and boards are missing, and Adzuna's own syndication creates duplicates that dedupe can only partly catch.
- **Dedupe merges real repeat openings.** Postings with the same title, employer and location count as one, so an employer hiring five identical roles in one city counts once.
- **Salary period is inferred.** Adzuna mostly reports annual pay. Values that look hourly or monthly are converted by threshold rules, and extreme outliers (outside 1/4× to 4× the median) are dropped. Adzuna's own salary *estimates* are excluded from "disclosed pay".
- **No currency conversion.** Pay is reported in the currency of the postings' country. A requested foreign currency is noted in the run notes rather than converted.
- **Descriptions are short.** The API returns a truncated description snippet, so skill extraction can miss skills listed further down an ad.
- **Hiring outlook is a judgement.** It is based on posting volume, recency and employer concentration. There is no candidate-supply data.
- **In-memory checkpointer.** A paused run survives only while the process is alive. A persistent checkpointer such as SQLite or Postgres would fix that.
- **Agent SDK tool calls are emulated.** With `LLM_BACKEND=agent_sdk` the model returns its tool decisions as schema-constrained JSON (`tool_calls: [{name, args}]`, args constrained to the tool's own schema) rather than native tool-use blocks. The model still chooses the searches and the LangChain `@tool` still runs them. Each SDK call also starts a CLI subprocess, so it is slower than the direct API.
- **Not deployed.** It needs a hosting account and a way to protect the API keys and quota from public traffic.
