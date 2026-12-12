"""All tunable settings in one place, read from the environment (.env).

Keeping thresholds here (not buried in nodes) makes them easy to explain and
to change during the live demo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-opus-5-5"))
    llm_fallback_model: str = field(
        default_factory=lambda: os.getenv("LLM_FALLBACK_MODEL", "claude-sonnet-5-5")
    )
    llm_effort: str = field(default_factory=lambda: os.getenv("LLM_EFFORT", "medium"))

    adzuna_app_id: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_ID", ""))
    adzuna_app_key: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_KEY", ""))

    # Routing decision 2: "enough postings?"
    min_postings: int = field(default_factory=lambda: _int("MIN_POSTINGS", 40))
    max_broaden_retries: int = 2  # fixed by the assignment

    # Routing decision 1: how many times we may ask the user before proceeding
    # with stated assumptions (protects against vague answers looping forever).
    max_clarify_rounds: int = 2

    batch_size: int = field(default_factory=lambda: _int("BATCH_SIZE", 60))
    max_postings: int = field(default_factory=lambda: _int("MAX_POSTINGS", 400))

    # Max model<->tool round trips inside one fetch step.
    max_tool_rounds: int = 4


SETTINGS = Settings()

# Confidence thresholds (number of postings behind an insight).
# Justification: below 10 postings one employer can dominate the signal; 30+
# postings is where medians and top-N lists stop moving much between runs.
CONFIDENCE_HIGH_MIN = 30
CONFIDENCE_MEDIUM_MIN = 10

# Adzuna country code -> currency. Adzuna reports salaries in local currency.
COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "de": "EUR",
    "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "at": "EUR", "be": "EUR",
    "sg": "SGD", "nz": "NZD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN",
    "ch": "CHF",
}
