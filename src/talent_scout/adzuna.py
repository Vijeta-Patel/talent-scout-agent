"""Thin, defensive client for the Adzuna jobs API.

Responsibilities:
- one HTTP call per page, with a timeout
- retry with backoff on rate limits (429), 5xx and timeouts
- normalise each raw posting into a small, flat dict the rest of the agent uses
- protect a small free-tier quota: a disk cache (a repeated search costs no
  call) and a hard budget of real HTTP calls per run

It never raises on API trouble: `search()` returns (postings, error_message),
so the graph can record the error in the run notes and keep going.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

from .config import SETTINGS

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50  # Adzuna's maximum per page
TIMEOUT_S = 15.0
MAX_ATTEMPTS = 3


CACHE_DIR = Path(".data/adzuna_cache")


class AdzunaError(Exception):
    pass


# --- call budget ------------------------------------------------------------
# Counts real HTTP requests (retries included). Reset once per run by the
# plan node. Cache hits are free.
_calls_used = 0


def reset_call_budget() -> None:
    global _calls_used
    _calls_used = 0


def calls_used() -> int:
    return _calls_used


def budget_left() -> int:
    return max(0, SETTINGS.adzuna_max_calls_per_run - _calls_used)


# --- cache --------------------------------------------------------------------
def _cache_path(params: dict[str, Any], country: str, page: int) -> Path:
    public = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}
    key = json.dumps({"country": country, "page": page, **public}, sort_keys=True)
    return CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"


def _cache_get(path: Path) -> dict[str, Any] | None:
    if SETTINGS.adzuna_cache_hours <= 0 or not path.exists():
        return None
    if time.time() - path.stat().st_mtime > SETTINGS.adzuna_cache_hours * 3600:
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _cache_put(path: Path, data: dict[str, Any]) -> None:
    if SETTINGS.adzuna_cache_hours <= 0:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    except OSError:
        pass  # caching is best effort


def _get_page(params: dict[str, Any], country: str, page: int) -> dict[str, Any]:
    global _calls_used
    cache_file = _cache_path(params, country, page)
    cached = _cache_get(cache_file)
    if cached is not None:
        return cached

    url = BASE_URL.format(country=country, page=page)
    last_err = ""
    for attempt in range(MAX_ATTEMPTS):
        if budget_left() <= 0:
            raise AdzunaError(
                f"call budget for this run used up (ADZUNA_MAX_CALLS_PER_RUN="
                f"{SETTINGS.adzuna_max_calls_per_run})"
            )
        _calls_used += 1
        try:
            resp = httpx.get(url, params=params, timeout=TIMEOUT_S)
        except httpx.TimeoutException:
            last_err = "timeout"
        except httpx.HTTPError as exc:
            last_err = f"network error: {exc.__class__.__name__}"
        else:
            if resp.status_code == 200:
                data = resp.json()
                _cache_put(cache_file, data)
                return data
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
