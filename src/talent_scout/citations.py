"""Tie every claim in the brief to the real job postings behind it.

Runs in code inside `write_brief`, after the model has written the prose; the
model never chooses or invents a source. The result is stored in the brief
itself (`brief["citations"]` and `brief["sources"]`), so the on-screen report,
the Markdown and JSON downloads, and the sources CSV all carry the same numbers.

How a claim's postings are chosen (only from the postings that were analysed):
  pay claims        -> postings that disclose pay, closest to the median first
  employer mentions -> that employer's postings
  skill mentions    -> postings whose extracted skills, or text, mention the skill
  recency claims    -> the newest postings
  job titles        -> postings with exactly that title
"""
from __future__ import annotations

import csv
import io
import re
from datetime import datetime
from typing import Any

from . import analysis

PER_CLAIM = 3  # at most this many citations after one claim


# ---------------------------------------------------------------- formatting

def disclosed(p: dict[str, Any]) -> bool:
    return bool(p.get("salary_min")) and not p.get("salary_is_predicted")


def money(v: float | None, cur: str) -> str:
    if v is None:
        return "n/a"
    sym = {"USD": "$", "INR": "₹", "GBP": "£", "EUR": "€"}.get(cur, "")
    if cur == "INR" and v >= 100000:
        return f"₹{v / 100000:.1f}L"
    return f"{sym}{v:,.0f}" if sym else f"{v:,.0f} {cur}"


def pay_text(p: dict[str, Any], cur: str) -> str:
    if not disclosed(p):
        return "pay not disclosed"
    hi = (f" to {money(p.get('salary_max'), cur)}"
          if p.get("salary_max") and p["salary_max"] != p["salary_min"] else "")
    return f"{money(p.get('salary_min'), cur)}{hi} a year"


def date_text(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%-d %b %Y")
    except ValueError:
        return iso[:10]


# ---------------------------------------------------------------- evidence

def _mid(p: dict[str, Any]) -> float:
    lo = float(p.get("salary_min") or 0)
    return (lo + float(p.get("salary_max") or lo)) / 2


class Evidence:
    """Finds the analysed postings that back up a given claim."""

    def __init__(self, posts: list[dict[str, Any]], facts: dict[str, Any],
                 skills_by_posting: dict[str, list[str]]):
        self.posts = [p for p in posts if (p.get("url") or "").startswith("https://")]
        self.facts = facts
        self.skills = {pid: [s.lower() for s in v] for pid, v in skills_by_posting.items()}
        median = (facts.get("compensation") or {}).get("median") or 0
        self.pay = sorted((p for p in self.posts if disclosed(p)), key=lambda p: abs(_mid(p) - median))
        self.recent = sorted(self.posts, key=lambda p: p.get("created") or "", reverse=True)

    def employer(self, name: str) -> list[dict[str, Any]]:
        key = analysis.employer_key(name)
        return [p for p in self.posts if analysis.employer_key(p.get("company", "")) == key]

    def skill(self, name: str) -> list[dict[str, Any]]:
        s = name.lower()
        hits = [p for p in self.posts if s in self.skills.get(p.get("id", ""), [])]
        if len(hits) < PER_CLAIM:
            pat = re.compile(r"(?<![\w+#])" + re.escape(s) + r"(?![\w+#])")
            hits += [p for p in self.posts if p not in hits and pat.search((p.get("description") or "").lower())]
        return hits

    def title(self, name: str) -> list[dict[str, Any]]:
        return [p for p in self.posts if (p.get("title") or "").strip().lower() == name.strip().lower()]

    def for_text(self, text: str) -> list[dict[str, Any]]:
        t = text.lower()
        picked: list[dict[str, Any]] = []

        def add(posts: list[dict[str, Any]], k: int = 1) -> None:
            for p in posts:
                if k == 0 or len(picked) >= PER_CLAIM:
                    return
                if p not in picked:
                    picked.append(p)
                    k -= 1

        for emp in (self.facts.get("demand") or {}).get("top_employers", []):
            if emp["employer"].lower() in t:
                add(self.employer(emp["employer"]))
        for sk in (self.facts.get("skills") or {}).get("top_skills", []):
            if sk["skill"].lower() in t:
                add(self.skill(sk["skill"]))
        if re.search(r"\bpay\b|salar|median|\$|₹|£|€|disclos", t):
            add(self.pay, 2)
        if re.search(r"7 days|last week|recent|fresh|fast-moving|this week", t):
            add(self.recent, 2)
        for tt in self.facts.get("top_titles", []):
            if tt["title"].lower() in t:
                add(self.title(tt["title"]))
        return picked


# ---------------------------------------------------------------- build

def build(brief: dict[str, Any], posts: list[dict[str, Any]],
          skills_by_posting: dict[str, list[str]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (citations, sources) for a brief dict.

    citations maps each part of the brief to source numbers, e.g.
      {"summary": [1, 2], "insights": [[3], [1, 4]], "salary_band": [2, 5], ...}
    sources is the numbered list those numbers point to, in order of first use.
    """
    facts = brief.get("market_facts") or {}
    cur = (facts.get("compensation") or {}).get("currency") or ""
    ev = Evidence(posts, facts, skills_by_posting)
    sources: list[dict[str, Any]] = []
    num: dict[str, int] = {}

    def cite(found: list[dict[str, Any]], limit: int = PER_CLAIM) -> list[int]:
        out = []
        for p in found[:limit]:
            pid = p.get("id") or p["url"]
            if pid not in num:
                num[pid] = len(sources) + 1
                sources.append({
                    "n": num[pid], "id": p.get("id", ""), "title": p.get("title", ""),
                    "employer": p.get("company", ""), "location": p.get("location", ""),
                    "pay": pay_text(p, cur), "posted": (p.get("created") or "")[:10], "url": p["url"],
                })
            out.append(num[pid])
        return out

    d = facts.get("demand") or {}
    rec = brief["recommendations"]
    citations = {
        "outlook": cite(ev.for_text(brief["hiring_outlook"]["reason"])),
        "stats": {"relevant": cite(ev.recent, 1), "pay": cite(ev.pay, 2), "recent": cite(ev.recent[1:], 1)},
        "summary": cite(ev.for_text(brief["summary"])),
        "insights": [cite(ev.for_text(i["finding"])) for i in brief["insights"]],
        "job_title": cite(ev.title(rec["job_title"]), 1),
        "salary_band": cite(ev.pay, 2),
        "lead_skills": {s: cite(ev.skill(s), 1) for s in rec["lead_skills"]},
        "employers": {x["employer"]: cite(ev.employer(x["employer"]), 1) for x in d.get("top_employers", [])[:6]},
        "skills": {x["skill"]: cite(ev.skill(x["skill"]), 1)
                   for x in (facts.get("skills") or {}).get("top_skills", [])[:6]},
    }
    return citations, sources


def sources_csv(posts: list[dict[str, Any]], sources: list[dict[str, Any]], currency: str) -> str:
    """Every analysed posting with its link; `cited_as` is its number in the brief, if cited."""
    cited = {s["id"]: s["n"] for s in sources if s.get("id")}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["cited_as", "title", "employer", "location", "pay", "posted", "url"])
    rows = sorted(posts, key=lambda p: (cited.get(p.get("id", ""), 10**6), p.get("title", "")))
    for p in rows:
        w.writerow([cited.get(p.get("id", ""), ""), p.get("title", ""), p.get("company", ""),
                    p.get("location", ""), pay_text(p, currency), (p.get("created") or "")[:10], p.get("url", "")])
    return buf.getvalue()
