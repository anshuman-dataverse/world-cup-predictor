"""Pinned data source URLs. Single source of truth — never hardcode URLs elsewhere."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataSource:
    name: str
    url: str
    expected_columns: tuple[str, ...]
    description: str


MARTJ42_RESULTS = DataSource(
    name="martj42_international_results",
    url="https://raw.githubusercontent.com/martj42/international_results/master/results.csv",
    expected_columns=(
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "tournament",
        "city",
        "country",
        "neutral",
    ),
    description=(
        "International football results from 1872 to present. Maintained by "
        "GitHub user martj42. Public raw CSV — no auth required."
    ),
)
