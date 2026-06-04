"""Data layer smoke tests + schema sanity."""
from __future__ import annotations

import pandas as pd
import pytest

from worldcup.config import BACKTEST_WORLD_CUPS, MANIFEST_PATH, RESULTS_RAW_PATH
from worldcup.data.load import (
    load_manifest,
    load_matches,
    matches_in_year,
    world_cup_matches,
)
from worldcup.data.validate import SchemaDriftError, validate_results


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    if not RESULTS_RAW_PATH.exists():
        pytest.skip("Raw data missing — run scripts/download_data.py first.")
    return load_matches()


def test_manifest_has_required_fields():
    if not MANIFEST_PATH.exists():
        pytest.skip("No manifest — run scripts/download_data.py first.")
    m = load_manifest()
    assert m["sources"], "manifest has no sources"
    entry = m["sources"][0]
    for key in ("name", "url", "downloaded_at", "rows", "sha256"):
        assert key in entry, f"manifest entry missing {key}"
    assert len(entry["sha256"]) == 64


def test_loader_returns_clean_df(df: pd.DataFrame):
    assert len(df) > 40_000
    assert df["home_score"].isna().sum() == 0
    assert df["away_score"].isna().sum() == 0
    assert df["date"].is_monotonic_increasing
    assert df["match_id"].is_monotonic_increasing


def test_validation_detects_drift(df: pd.DataFrame):
    bad = df.drop(columns=["home_score"])
    with pytest.raises(SchemaDriftError):
        validate_results(bad)


def test_world_cup_filter_modes(df: pd.DataFrame):
    proper = world_cup_matches(df)
    incl_q = world_cup_matches(df, include_qualifiers=True)
    # Tournament proper is a strict subset of the broader filter
    assert len(proper) < len(incl_q)
    # We expect the full WC era covered
    assert proper["date"].min().year <= 1930
    assert proper["date"].max().year >= 2022


def test_backtest_years_have_matches(df: pd.DataFrame):
    for year in BACKTEST_WORLD_CUPS:
        n = len(matches_in_year(df, year))
        assert n >= 32, f"WC {year} has only {n} matches"
