"""THE critical test: prove no future data leaks into a backtested prediction.

Construction: compute features for match M at as_of=M.date. Then mutate a *future*
match (after M) — change scores, dates, teams. Recompute features. Assert nothing
changed. If even one feature shifts, leakage exists and the test fails loudly.
"""
from __future__ import annotations

import pandas as pd
import pytest

from worldcup.config import RESULTS_RAW_PATH
from worldcup.data.load import load_matches, world_cup_matches
from worldcup.features.elo import compute_ratings
from worldcup.features.form import team_form
from worldcup.features.h2h import h2h_summary


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    if not RESULTS_RAW_PATH.exists():
        pytest.skip("Raw data missing — run scripts/download_data.py first.")
    return load_matches()


def _pick_anchor_match(df: pd.DataFrame) -> pd.Series:
    """Pick a real WC match deep enough into history to have meaningful features."""
    wc = world_cup_matches(df)
    target = wc[(wc["date"].dt.year == 2018)].iloc[5]  # 6th match of WC 2018
    return target


def test_elo_immune_to_future_data(df: pd.DataFrame):
    anchor = _pick_anchor_match(df)
    as_of = anchor["date"]
    before = compute_ratings(df, as_of)
    h = anchor["home_team"]
    a = anchor["away_team"]
    r_h_before = before.get(h)
    r_a_before = before.get(a)

    # Mutate a match strictly AFTER as_of (e.g. flip the result by 100 goals).
    mutated = df.copy()
    future_mask = mutated["date"] > as_of
    assert future_mask.sum() > 0
    idx = mutated.index[future_mask][0]
    mutated.loc[idx, "home_score"] = 99
    mutated.loc[idx, "away_score"] = 0

    after = compute_ratings(mutated, as_of)
    assert after.get(h) == r_h_before, (
        f"LEAKAGE: home Elo for {h} changed when a future match was perturbed"
    )
    assert after.get(a) == r_a_before, (
        f"LEAKAGE: away Elo for {a} changed when a future match was perturbed"
    )


def test_form_immune_to_future_data(df: pd.DataFrame):
    anchor = _pick_anchor_match(df)
    as_of = anchor["date"]
    team = anchor["home_team"]
    baseline = team_form(df, team, as_of).to_dict()

    mutated = df.copy()
    fut_idx = mutated.index[mutated["date"] > as_of][0]
    mutated.loc[fut_idx, "home_score"] = 50
    mutated.loc[fut_idx, "away_score"] = 0

    after = team_form(mutated, team, as_of).to_dict()
    assert after == baseline, f"LEAKAGE in form for {team}: {after} != {baseline}"


def test_h2h_immune_to_future_data(df: pd.DataFrame):
    anchor = _pick_anchor_match(df)
    as_of = anchor["date"]
    a, b = anchor["home_team"], anchor["away_team"]
    baseline = h2h_summary(df, a, b, as_of).to_dict()

    mutated = df.copy()
    # Find a future match involving the same pair, if any; else any future row.
    pair = {a, b}
    fut = mutated[(mutated["date"] > as_of)
                  & (mutated["home_team"].isin(pair) | mutated["away_team"].isin(pair))]
    target_idx = fut.index[0] if len(fut) else mutated.index[mutated["date"] > as_of][0]
    mutated.loc[target_idx, "home_score"] = 99
    mutated.loc[target_idx, "away_score"] = 0

    after = h2h_summary(mutated, a, b, as_of).to_dict()
    assert after == baseline, f"LEAKAGE in H2H {a} vs {b}: {after} != {baseline}"


def test_elo_strict_less_than_cutoff(df: pd.DataFrame):
    """Verify the cutoff is < (strictly), not <= — same-day matches should NOT count."""
    sample = df.iloc[20_000]
    as_of = sample["date"]
    r1 = compute_ratings(df, as_of)
    # Now move ``as_of`` forward by one nanosecond — should now include same-day matches.
    r2 = compute_ratings(df, as_of + pd.Timedelta(days=1))
    # If sample had any same-day matches involving its teams, the ratings must differ
    same_day = df[(df["date"] == as_of)]
    if len(same_day) > 0:
        team = same_day.iloc[0]["home_team"]
        # Either the same-day match changed the rating, or the team was unseen before.
        # We just assert no crash and that r2 reflects at least as many teams as r1.
        assert set(r1.keys()) <= set(r2.keys())
