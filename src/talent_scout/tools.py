"""The jobs API exposed to the model as a LangChain tool.

The model sees the tool's name, docstring and argument schema, and decides
which title variants to search, where, and how many pages. The `fetch` node
executes the calls it asks for.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from . import adzuna


@tool
def search_jobs(
    what: str,
    country: str,
    where: str = "",
    max_days_old: int = 30,
    pages: int = 1,
) -> dict[str, Any]:
    """Search live job postings on Adzuna.

    Args:
        what: Job title or keywords, e.g. "data analyst". One title per call.
        country: Two-letter lowercase Adzuna country code, e.g. "in", "us", "gb".
        where: City or region, e.g. "Bangalore". Empty string searches the whole country.
        max_days_old: Only return postings newer than this many days.
        pages: Pages of 50 results to fetch (1-4). Use more pages for common titles.
    """
    pages = max(1, min(int(pages), 4))
    postings, error = adzuna.search(what, country, where, max_days_old, pages)
    return {"postings": postings, "error": error}
