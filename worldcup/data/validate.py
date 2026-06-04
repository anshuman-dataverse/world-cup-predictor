"""Validate the raw CSV against expected schema. Fails loudly on schema drift."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from worldcup.data.sources import MARTJ42_RESULTS

KEY_FIELDS = ("date", "home_team", "away_team", "home_score", "away_score", "tournament")
MIN_EXPECTED_DATE = pd.Timestamp("1872-11-30")  # documented first international
MIN_ROWS = 40_000  # sanity floor — dataset has >47k rows as of 2026


class SchemaDriftError(ValueError):
    """Raised when the CSV no longer matches the expected schema."""


@dataclass
class ValidationReport:
    rows: int
    columns: list[str]
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    null_counts: dict[str, int]
    unique_tournaments: int
    world_cup_rows: int
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"  rows                : {self.rows:,}",
            f"  columns             : {self.columns}",
            f"  date range          : {self.date_min.date()} → {self.date_max.date()}",
            f"  unique tournaments  : {self.unique_tournaments:,}",
            f"  FIFA World Cup rows : {self.world_cup_rows:,}",
            f"  nulls in key fields : {self.null_counts}",
        ]
        if self.warnings:
            lines.append("  warnings:")
            lines.extend(f"    - {w}" for w in self.warnings)
        return "\n".join(lines)


def validate_results(df: pd.DataFrame) -> ValidationReport:
    """Validate the raw martj42 results dataframe. Raises SchemaDriftError on failure."""
    cols = list(df.columns)
    expected = list(MARTJ42_RESULTS.expected_columns)
    missing = [c for c in expected if c not in cols]
    if missing:
        raise SchemaDriftError(f"Missing expected columns: {missing}. Got: {cols}")

    if len(df) < MIN_ROWS:
        raise SchemaDriftError(f"Row count {len(df)} below floor {MIN_ROWS}")

    null_counts = {c: int(df[c].isna().sum()) for c in KEY_FIELDS}
    key_nulls = {c: n for c, n in null_counts.items() if n > 0}
    if key_nulls:
        raise SchemaDriftError(f"Nulls in key fields: {key_nulls}")

    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        raise SchemaDriftError(f"{int(dates.isna().sum())} unparseable dates")

    if dates.min() > MIN_EXPECTED_DATE:
        raise SchemaDriftError(
            f"Earliest date {dates.min().date()} later than expected {MIN_EXPECTED_DATE.date()}"
        )

    for c in ("home_score", "away_score"):
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise SchemaDriftError(f"Column {c!r} is not numeric: dtype={df[c].dtype}")

    world_cup_rows = int(df["tournament"].str.contains("FIFA World Cup", case=False, na=False).sum())
    warnings: list[str] = []
    if world_cup_rows < 800:
        warnings.append(f"FIFA World Cup row count low: {world_cup_rows}")

    return ValidationReport(
        rows=len(df),
        columns=cols,
        date_min=dates.min(),
        date_max=dates.max(),
        null_counts=null_counts,
        unique_tournaments=int(df["tournament"].nunique()),
        world_cup_rows=world_cup_rows,
        warnings=warnings,
    )


__all__ = ["validate_results", "ValidationReport", "SchemaDriftError"]
