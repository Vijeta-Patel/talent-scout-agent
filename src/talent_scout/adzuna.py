"""Thin, defensive client for the Adzuna jobs API.

Responsibilities:
- one HTTP call per page, with a timeout
- retry with backoff on rate limits (429), 5xx and timeouts
- normalise each raw posting into a small, flat dict the rest of the agent uses

It never raises on API trouble: `search()` returns (postings, error_message),
so the graph can record the error in the run notes and keep going.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from .config import SETTINGS

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50  # Adzuna's maximum per page
TIMEOUT_S = 15.0
MAX_ATTEMPTS = 3


class AdzunaError(Exception):
    pass


def _get_page(params: dict[str, Any], country: str, page: int) -> dict[str, Any]:
    url = BASE_URL.format(country=country, page=page)
    last_err = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = httpx.get(url, params=params, timeout=TIMEOUT_S)
        except httpx.TimeoutException:
            last_err = "timeout"
        except httpx.HTTPError as exc:
            last_err = f"network error: {exc.__class__.__name__}"
        else:
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (401, 403):
                raise AdzunaError("Adzuna rejected the credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY)")
            if resp.status_code == 400:
                raise AdzunaError(f"Adzuna rejected the query (HTTP 400) for country '{country}'")
            last_err = f"HTTP {resp.status_code}"
            if resp.status_code not in (429, 500, 502, 503, 504):
                raise AdzunaError(last_err)
        time.sleep(1.5 * (2**attempt))  # 1.5s, 3s, 6s
    raise AdzunaError(f"gave up after {MAX_ATTEMPTS} attempts ({last_err})")


def normalise(raw: dict[str, Any], country: str) -> dict[str, Any]:
    """Keep only the fields we analyse, with safe defaults for missing data."""
    company = (raw.get("company") or {}).get("display_name") or "Unknown employer"
    location = (raw.get("location") or {}).get("display_name") or ""
    predicted = str(raw.get("salary_is_predicted", "0")) == "1"
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": company.strip(),
        "location": location,
        "created": raw.get("created") or "",
        "description": (raw.get("description") or "")[:1200],
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        # Adzuna fills in its own *estimate* when the employer gave no salary.
        # Those are not "disclosed pay", so we flag them and exclude them.
        "salary_is_predicted": predicted,
        "contract_time": raw.get("contract_time") or "",
        "country": country,
        "url": raw.get("redirect_url") or "",
    }


def search(
    what: str,
    country: str,
    where: str = "",
    max_days_old: int = 30,
    pages: int = 1,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch up to `pages` pages. Returns (postings, error). Never raises."""
    if not (SETTINGS.adzuna_app_id and SETTINGS.adzuna_app_key):
        return [], "Adzuna credentials missing: set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env"

    params: dict[str, Any] = {
        "app_id": SETTINGS.adzuna_app_id,
        "app_key": SETTINGS.adzuna_app_key,
        "results_per_page": RESULTS_PER_PAGE,
        "what": what,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if where:
        params["where"] = where

    postings: list[dict[str, Any]] = []
    for page in range(1, max(1, pages) + 1):
        try:
            data = _get_page(params, country.lower(), page)
        except AdzunaError as exc:
            # Keep whatever earlier pages returned; report the failure.
            return postings, f"Adzuna '{what}' page {page}: {exc}"
        results = data.get("results") or []
        postings.extend(normalise(r, country) for r in results)
        if len(results) < RESULTS_PER_PAGE:
            break  # no more pages
    return postings, ""
