"""One-command pipeline regeneration.

Runs:
  1. ensure raw data + manifest (downloads if missing)
  2. rebuild the parquet cache
  3. rebuild the Chroma vector index
  4. run the walk-forward backtest and print the leaderboard
  5. run a 1k-trial Monte Carlo on WC 2022 teams as a smoke test

Usage:
    python -m worldcup.reproduce
"""
from __future__ import annotations

import sys
import time

from worldcup.config import RESULTS_RAW_PATH
from worldcup.data.download import download_all
from worldcup.data.load import load_matches
from worldcup.data.validate import validate_results
from worldcup.eval.backtest import run_backtest
from worldcup.model.monte_carlo import simulate_from_df
from worldcup.rag.indexer import build_index


WC_2022_TEAMS = [
    "Brazil", "Argentina", "France", "England", "Spain", "Portugal", "Netherlands",
    "Germany", "Belgium", "Croatia", "Uruguay", "Mexico", "Denmark", "Switzerland",
    "Morocco", "Senegal", "Japan", "South Korea", "Australia", "United States",
    "Canada", "Poland", "Serbia", "Wales", "Iran", "Saudi Arabia", "Tunisia",
    "Cameroon", "Ghana", "Ecuador", "Qatar", "Costa Rica",
]


def main() -> int:
    t0 = time.time()
    print("[1/5] checking raw data…")
    if not RESULTS_RAW_PATH.exists():
        print("[1/5] downloading…")
        download_all()
    print("[2/5] loading + validating parquet…")
    df = load_matches(force_rebuild=True)
    print(validate_results(df).summary())

    print("[3/5] building Chroma vector index…")
    store = build_index(df, rebuild=True)
    print(f"  indexed {store._collection.count()} World-Cup match docs")

    print("[4/5] running backtest 2010–2022…")
    result = run_backtest(df, verbose=False)
    print(result.leaderboard().to_string(index=False))
    print()
    print("Paul comparison:", result.paul_simulation["interpretation"])

    print("[5/5] Monte Carlo (1k sims) WC 2022 — top 5 intrinsic champion odds:")
    tr = simulate_from_df(df, WC_2022_TEAMS, "2022-11-20", n_sims=1000)
    for t, p in tr.top(5):
        print(f"  {t:20s} {p:6.2%}")

    print(f"\nReproduce complete in {time.time() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
