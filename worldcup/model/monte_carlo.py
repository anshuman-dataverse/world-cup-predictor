"""Monte Carlo tournament simulator.

Given a list of teams and current Elo ratings, simulate a round-robin group stage
plus single-elimination knockouts for ``n_sims`` trials, and report per-team
championship probability.

This is intentionally simpler than a true WC bracket (which depends on draws and
seedings) — it estimates *intrinsic* championship odds by playing each team against
every other in a tournament. A bracket-aware variant could be layered on later.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from worldcup.config import MC_DEFAULT_SIMS, MC_SEED
from worldcup.features.elo import compute_ratings, team_rating
from worldcup.model.poisson import scoreline_matrix, wdl_from_matrix
from worldcup.model.predictor import rating_diff_to_lambdas


@dataclass
class TournamentResult:
    sims: int
    champion_probs: dict[str, float]
    finalist_probs: dict[str, float]
    semi_probs: dict[str, float]

    def top(self, k: int = 10) -> list[tuple[str, float]]:
        return sorted(self.champion_probs.items(), key=lambda kv: -kv[1])[:k]


def _draw_winner(rng: np.random.Generator, lam_h: float, lam_a: float) -> int:
    """Return 0 if home wins, 1 if away. Draws -> sudden death via comparing weighted dice."""
    grid = scoreline_matrix(lam_h, lam_a)
    p_h, p_d, p_a = wdl_from_matrix(grid)
    # Knockout: split draws 50/50.
    p_h_eff = p_h + p_d / 2.0
    return 0 if rng.random() < p_h_eff else 1


def simulate_tournament(
    teams: list[str],
    ratings: dict[str, float],
    *,
    n_sims: int = MC_DEFAULT_SIMS,
    seed: int = MC_SEED,
) -> TournamentResult:
    """Run a simple single-elimination tournament ``n_sims`` times.

    Each sim shuffles the team order into a bracket of size ``len(teams)`` (assumed
    a power of two; non-power-of-two gets nearest power and pads).
    """
    rng = np.random.default_rng(seed)
    n = 1
    while n < len(teams):
        n *= 2
    pad = teams + ["__BYE__"] * (n - len(teams))

    champ_counts = {t: 0 for t in teams}
    final_counts = {t: 0 for t in teams}
    semi_counts = {t: 0 for t in teams}

    for _ in range(n_sims):
        bracket = list(pad)
        rng.shuffle(bracket)
        # Track at which round each team is alive.
        alive = bracket
        round_id = 0
        while len(alive) > 1:
            next_round = []
            for i in range(0, len(alive), 2):
                a, b = alive[i], alive[i + 1]
                if a == "__BYE__":
                    next_round.append(b)
                    continue
                if b == "__BYE__":
                    next_round.append(a)
                    continue
                r_a = team_rating(ratings, a)
                r_b = team_rating(ratings, b)
                lam_a, lam_b = rating_diff_to_lambdas(r_a - r_b, r_b - r_a)
                winner = _draw_winner(rng, lam_a, lam_b)
                next_round.append(a if winner == 0 else b)
            # Count semifinal / final participants.
            survivors = [t for t in next_round if t != "__BYE__"]
            if len(survivors) == 4:
                for t in survivors:
                    if t in semi_counts:
                        semi_counts[t] += 1
            if len(survivors) == 2:
                for t in survivors:
                    if t in final_counts:
                        final_counts[t] += 1
            alive = next_round
            round_id += 1
        champ = [t for t in alive if t != "__BYE__"]
        if champ and champ[0] in champ_counts:
            champ_counts[champ[0]] += 1

    return TournamentResult(
        sims=n_sims,
        champion_probs={t: c / n_sims for t, c in champ_counts.items()},
        finalist_probs={t: c / n_sims for t, c in final_counts.items()},
        semi_probs={t: c / n_sims for t, c in semi_counts.items()},
    )


def simulate_from_df(
    df: pd.DataFrame,
    teams: list[str],
    as_of_date: datetime | pd.Timestamp,
    *,
    n_sims: int = MC_DEFAULT_SIMS,
    seed: int = MC_SEED,
) -> TournamentResult:
    """Convenience: compute ratings from the dataframe at ``as_of_date`` and simulate."""
    ratings = compute_ratings(df, as_of_date)
    return simulate_tournament(teams, ratings, n_sims=n_sims, seed=seed)


__all__ = ["TournamentResult", "simulate_tournament", "simulate_from_df"]
