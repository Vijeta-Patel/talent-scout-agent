#!/usr/bin/env bash
# Generates the two sample runs required by the assignment, using the REAL
# Claude model and the REAL Adzuna API (needs .env filled in).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Sample 1: clear request (should go straight through, no questions)"
uv run talent-scout "Data Analyst, Bangalore" --yes --save samples/clear_data_analyst_bangalore

echo
echo "== Sample 2: ambiguous request (should pause and ask questions)"
echo "   Answers below are pre-supplied; if the agent asks something else you'll be prompted."
uv run talent-scout "Engineer, Texas" \
  --answer "Software engineer" \
  --answer "Austin" \
  --yes --save samples/ambiguous_engineer_texas
