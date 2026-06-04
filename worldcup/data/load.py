"""Load + cache the cleaned matches dataframe as parquet."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from worldcup.config import (
    MANIFEST_PATH,
    MATCHES_PARQUET,
    RESULTS_RAW_PATH,
    ensure_dirs,
)
from worldcup.data.validate import validate_results


def _read_raw_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    # Drop scheduled-but-not-yet-played matches (null scores). The martj42 dataset
    # includes upcoming fixtures; we only model results that have actually happened.
    before = len(df)
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    dropped = before - len(df)
    if dropped:
        print(f"[load] dropped {dropped} unplayed matches (null scores)")
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(bool)
    df = df.sort_values("date").reset_index(drop=True)
    df["match_id"] = df.index.astype(int)
    return df


def load_matches(*, force_rebuild: bool = False) -> pd.DataFrame:
    """Return the cleaned matches dataframe.

    On first call (or when ``force_rebuild=True``) reads raw CSV, validates,
    and writes the parquet cache. Subsequent calls read the parquet directly.
    """
    ensure_dirs()
    if MATCHES_PARQUET.exists() and not force_rebuild:
        return pd.read_parquet(MATCHES_PARQUET)

    if not RESULTS_RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw data not found at {RESULTS_RAW_PATH}. "
            "Run `python scripts/download_data.py` first."
        )

    df = _read_raw_csv(RESULTS_RAW_PATH)
    validate_results(df)  # raises if schema drifted
    df.to_parquet(MATCHES_PARQUET, index=False)
    return df


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"No manifest at {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text())


def world_cup_matches(
    df: pd.DataFrame | None = None,
    *,
    include_qualifiers: bool = False,
) -> pd.DataFrame:
    """Filter to FIFA World Cup matches.

    By default returns only the tournament proper (964 matches as of 2022).
    Set ``include_qualifiers=True`` to also include qualification matches.
    """
    df = df if df is not None else load_matches()
    if include_qualifiers:
        mask = df["tournament"].str.contains("FIFA World Cup", case=False, na=False)
    else:
        mask = df["tournament"].str.fullmatch("FIFA World Cup", case=False, na=False)
    return df.loc[mask].reset_index(drop=True)


def matches_in_year(df: pd.DataFrame, year: int, *, world_cup_only: bool = True) -> pd.DataFrame:
    """Return matches played in ``year``. WC tournament only by default."""
    src = world_cup_matches(df) if world_cup_only else df
    return src[src["date"].dt.year == year].reset_index(drop=True)


__all__ = ["load_matches", "load_manifest", "world_cup_matches", "matches_in_year"]
