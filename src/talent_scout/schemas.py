"""Pydantic models: every LLM output in the agent is parsed into one of these.

The LLM never returns free text that we regex apart. It is constrained to a
JSON schema (Claude structured outputs), and Pydantic validates the result.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------- intake


class ParsedRequest(BaseModel):
    """What the intake node understood from the hiring request (+ answers so far)."""

    role: str = Field(description="Normalised job title, e.g. 'Software Engineer'. Empty if unknown.")
    location: str = Field(description="City or region as the user means it, e.g. 'Austin, Texas'. Empty if unknown.")
    country_code: str = Field(description="Two-letter Adzuna country code, lowercase: in, us, gb, ca, au, de, ...")
    seniority: str = Field(default="", description="junior / mid / senior / lead, or empty if not given.")
    work_mode: str = Field(default="", description="remote / hybrid / on-site, or empty if not given.")
    currency: str = Field(default="", description="ISO currency the user wants, or empty to use the country's.")
    is_clear: bool = Field(description="True if role AND location are specific enough to search well.")
    questions: list[str] = Field(
        default_factory=list,
        description="If not clear: 1-3 short, targeted questions. Empty if clear.",
    )
    answer_options: list[list[str]] = Field(
        default_factory=list,
        description="For each question, in the same order, 2-5 short suggested answers the user "
        "can click, e.g. ['Software', 'Civil', 'Mechanical']. Empty if clear.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything you had to assume, e.g. 'Texas read as the whole state'.",
    )


# ---------------------------------------------------------------- plan


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        description="2-5 job titles employers actually use for this role, most common first."
    )
    location: str = Field(description="Location string to search, e.g. 'Bangalore'. Empty = whole country.")
    country_code: str
    max_days_old: int = Field(description="Only postings newer than this many days (14-90).")
    target_postings: int = Field(description="How many postings to aim for (50-300).")
    rationale: str = Field(description="One sentence on why this plan fits the request.")


class PlanReview(BaseModel):
    """Used when the user edits the plan in free text at the approval pause."""

    approved: bool = Field(description="True if the user simply approved the plan without changes.")
    plan: SearchPlan = Field(description="The plan with the user's edits applied (unchanged if approved).")


# ---------------------------------------------------------------- analysis


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(
        description="Canonical skill names in this posting, e.g. 'PostgreSQL' not 'Postgres'. Max 12."
    )


class BatchSkills(BaseModel):
    postings: list[PostingSkills]


class SkillAlias(BaseModel):
    raw: str
    canonical: str


class SkillMerge(BaseModel):
    """Maps raw skill names to one canonical name (merges spelling variants).

    A list of pairs rather than a dict: strict JSON-schema output works best
    with fixed object shapes.
    """

    aliases: list[SkillAlias] = Field(
        description="One entry per input name: the raw name and its canonical name."
    )


# ---------------------------------------------------------------- brief

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class Insight(BaseModel):
    finding: str = Field(description="One specific finding with numbers from the facts.")
    supporting_postings: int = Field(description="How many postings this finding is based on.")
    confidence: Confidence
    confidence_reason: str = Field(default="", description="Why this confidence level.")


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    low: float | None = None
    high: float | None = None
    basis: str = Field(default="", description="Where the band comes from.")


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    lead_skills: list[str] = Field(description="Top 3-6 skills to lead the job description with.")


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str = Field(description="One sentence, citing the evidence.")


class RunNotes(BaseModel):
    questions_and_answers: list[dict[str, str]] = Field(default_factory=list)
    plan_review: str = ""
    postings_fetched: int = 0
    postings_analysed: int = 0
    broaden_retries: int = 0
    search_shortfall: str = ""
    assumptions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class BriefDraft(BaseModel):
    """What the LLM writes. Run notes and the salary band are filled in by code."""

    summary: str = Field(description="2 or 3 sentences (never more) on the market for this role and location.")
    insights: list[Insight] = Field(description="4-7 insights, each tied to a posting count.")
    suggested_job_title: str
    lead_skills: list[str]
    hiring_outlook: HiringOutlook


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    market_facts: dict = Field(description="The computed numbers every insight is based on.")
    run_notes: RunNotes
    citations: dict = Field(default_factory=dict,
                            description="Source numbers behind each claim, chosen in code (see citations.py).")
    sources: list[dict] = Field(default_factory=list,
                                description="The cited job postings, numbered, each with its link.")
