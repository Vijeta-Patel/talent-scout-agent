# Sample runs

Each folder holds one real run of the agent (live Claude model + live Adzuna data):

| Folder | Request | What it shows |
|---|---|---|
| `clear_data_analyst_bangalore/` | "Data Analyst, Bangalore" | Clear request: no clarifying pause, straight to the brief |
| `ambiguous_engineer_texas/` | "Engineer, Texas" | Ambiguous request: the agent pauses, asks questions, resumes with the answers |

Each folder contains:
- `brief.json`: the structured brief (validated `MarketBrief` Pydantic model)
- `brief.md`: the same brief as readable Markdown
- `questions.md`: the questions the agent asked (if any), the answers, and the final search plan

Regenerate them with `./scripts/make_samples.sh` (needs `.env` filled in).
