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

## How these were generated

- Generated on 2026-12-13 with the Claude Agent SDK backend (`claude-opus-5-5`) and a free Adzuna key, capped at 4 Adzuna calls per run (`ADZUNA_MAX_CALLS_PER_RUN=4`). Both runs together took about 3 m 46 s.
- They are kept exactly as produced. Reviewing them found three issues, which were fixed in the code afterwards. The samples were not regenerated, to save the free API quota:
  - **Remembered currency leaked across countries.** The Texas run notes say "INR was requested". It wasn't: the INR preference saved by the Bangalore run was applied to a US search. Pay was still correctly reported in USD. Remembered currency now applies only within the same country.
  - **Employer name variants counted separately.** "Oracle" and "Oracle Corporation" appear as two employers in the Texas brief (the model pointed this out itself). Legal suffixes are now normalised before counting.
  - **Call budget spent unevenly.** The model used two pages on the first titles, so the remaining title variants were skipped, and each skip was a separate run note. The fetch step now tells the model how many calls are left, and the skips are summarised in one note.
