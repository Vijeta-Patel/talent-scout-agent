"""Deterministic analysis: every number in the brief is computed here, in code.

The LLM is only trusted with language tasks (extracting skill names, writing
prose). Counting, medians, percentages and dedupe are done in plain Python so
each number traces back to specific postings and is reproducible.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------- dedupe


def _key(p: dict[str, Any]) -> str:
    """Same job reposted (or syndicated) = same title + company + location."""
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()  # noqa: E731
    return f"{norm(p['title'])}|{norm(p['company'])}|{norm(p['location'])}"


def dedupe(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    out = []
    for p in postings:
        if p["id"] and p["id"] in seen_ids:
            continue
        k = _key(p)
        if k in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(k)
        out.append(p)
    return out


# ---------------------------------------------------------------- relevance

_STOP = {"and", "or", "of", "the", "a", "an", "senior", "junior", "lead", "sr", "jr", "ii", "iii", "i"}


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#]+", s.lower()) if t not in _STOP}


def is_relevant(posting: dict[str, Any], title_variants: list[str]) -> bool:
    """A posting is relevant if its title contains all core words of any variant.

    Adzuna matches keywords anywhere in the ad, so 'data analyst' also returns
    'Data Entry Operator'. This filter keeps only real matches.
    """
    title = _tokens(posting["title"])
    for v in title_variants:
        core = _tokens(v)
        if core and core <= title:
            return True
    return False


# ---------------------------------------------------------------- salary


# Below these annual figures a value is probably hourly or monthly, not annual.
# (Adzuna mostly reports annual salaries, but employer text leaks through.)
_HOURLY_MAX = {"INR": 2_000, "default": 200}
_MONTHLY_MAX = {"INR": 200_000, "default": 15_000}
HOURS_PER_YEAR = 2080


def annualise(value: float, currency: str) -> tuple[float, str]:
    """Return (annual value, period it was interpreted as)."""
    hourly_max = _HOURLY_MAX.get(currency, _HOURLY_MAX["default"])
    monthly_max = _MONTHLY_MAX.get(currency, _MONTHLY_MAX["default"])
    if value <= hourly_max:
        return value * HOURS_PER_YEAR, "hourly"
    if value <= monthly_max:
        return value * 12, "monthly"
    return value, "annual"


def posting_salary(p: dict[str, Any], currency: str) -> tuple[float | None, str]:
    """Midpoint annual salary for a posting, or None if not disclosed."""
    if p.get("salary_is_predicted"):
        return None, "predicted"
    lo, hi = p.get("salary_min"), p.get("salary_max")
    vals = [float(v) for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None, "missing"
    mid = sum(vals) / len(vals)
    annual, period = annualise(mid, currency)
    return annual, period


def _percentile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def compensation(postings: list[dict[str, Any]], currency: str) -> dict[str, Any]:
    salaries: list[float] = []
    periods: Counter[str] = Counter()
    for p in postings:
        value, period = posting_salary(p, currency)
        periods[period] += 1
        if value is not None:
            salaries.append(value)
    # Drop implausible outliers (e.g. a mis-entered figure, or an hourly rate we
    # couldn't detect): anything under 1/4 or over 4x the raw median.
    outliers = 0
    if len(salaries) >= 5:
        mid = statistics.median(salaries)
        kept = [s for s in salaries if mid / 4 <= s <= mid * 4]
        outliers = len(salaries) - len(kept)
        salaries = kept
    n = len(postings)
    out: dict[str, Any] = {
        "currency": currency,
        "period": "annual",
        "outliers_excluded": outliers,
        "postings_with_disclosed_pay": len(salaries),
        "share_disclosing_pay": round(len(salaries) / n, 3) if n else 0.0,
        "pay_interpretation_counts": dict(periods),
        "note": "Adzuna's own salary estimates are excluded; hourly/monthly values converted to annual.",
    }
    if salaries:
        s = sorted(salaries)
        out.update(
            median=round(statistics.median(s)),
            p25=round(_percentile(s, 0.25)),
            p75=round(_percentile(s, 0.75)),
            min=round(s[0]),
            max=round(s[-1]),
        )
    return out


# ---------------------------------------------------------------- demand


def _age_days(created: str, now: datetime) -> float | None:
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400)


_LEGAL_SUFFIX = re.compile(
    r"[\s,.]+(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|plc|pvt|private|"
    r"technologies|technology)\.?$", re.I)


def employer_key(name: str) -> str:
    """'Oracle Corporation', 'Oracle, Inc.' and 'Oracle' count as one employer."""
    key = name.strip().lower()
    while True:
        stripped = _LEGAL_SUFFIX.sub("", key).strip(" ,.")
        if stripped == key or not stripped:
            return key
        key = stripped


def demand(postings: list[dict[str, Any]], now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p["created"], now) for p in postings) if a is not None]
    named = [p["company"] for p in postings if p["company"] != "Unknown employer"]
    # Count by normalised key; display the most common original spelling.
    keyed = Counter(employer_key(c) for c in named)
    spelling: dict[str, Counter] = {}
    for c in named:
        spelling.setdefault(employer_key(c), Counter())[c] += 1
    employers = Counter({spelling[k].most_common(1)[0][0]: n for k, n in keyed.items()})
    n = len(postings)
    return {
        "relevant_postings": n,
        "posted_last_7_days": sum(a <= 7 for a in ages),
        "posted_last_30_days": sum(a <= 30 for a in ages),
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "distinct_employers": len(employers),
        "top_employers": [{"employer": e, "postings": c} for e, c in employers.most_common(8)],
        "top_employer_share": round(employers.most_common(1)[0][1] / n, 3) if employers and n else 0.0,
    }


# ---------------------------------------------------------------- skills

# Small built-in alias table. The LLM merge step handles the long tail;
# this catches the common cases even if that step fails.
ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP",
    "ml": "Machine Learning", "machine learning": "Machine Learning", "sql": "SQL",
    "python": "Python", "python3": "Python", "react.js": "React", "reactjs": "React", "react": "React",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js", "autocad": "AutoCAD",
}


def canonical(skill: str, extra: dict[str, str] | None = None) -> str:
    s = skill.strip()
    low = s.lower()
    if extra and s in extra:
        return extra[s]
    return ALIASES.get(low, s)


def skill_counts(
    per_posting: dict[str, list[str]], extra_aliases: dict[str, str] | None = None
) -> Counter[str]:
    """Count each skill at most once per posting, after merging variants."""
    counts: Counter[str] = Counter()
    for skills in per_posting.values():
        counts.update({canonical(s, extra_aliases) for s in skills if s.strip()})
    return counts


# ---------------------------------------------------------------- confidence

from .config import CONFIDENCE_HIGH_MIN, CONFIDENCE_MEDIUM_MIN  # noqa: E402


def confidence_for(n_postings: int) -> str:
    if n_postings >= CONFIDENCE_HIGH_MIN:
        return "High"
    if n_postings >= CONFIDENCE_MEDIUM_MIN:
        return "Medium"
    return "Low"
