"""Recent form features. All queries are gated by an ``as_of_date`` cutoff."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd


@dataclass
class TeamForm:
    team: str
    matches: int
    wins: int
    draws: int
    losses: int
    goals_for: int
    goals_against: int
    last_match_date: pd.Timestamp | None
    rest_days: float | None  # days since last match relative to as_of_date

    @property
    def points(self) -> int:
        return 3 * self.wins + self.draws

    @property
    def win_rate(self) -> float:
        return self.wins / self.matches if self.matches else 0.0

    @property
    def goal_diff(self) -> int:
        return self.goals_for - self.goals_against

    def to_dict(self) -> dict:
        return {
            "team": self.team,
            "matches": self.matches,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "goals_for": self.goals_for,
            "goals_against": self.goals_against,
            "points": self.points,
            "win_rate": round(self.win_rate, 3),
            "goal_diff": self.goal_diff,
            "last_match_date": self.last_match_date.date().isoformat()
            if self.last_match_date is not None
            else None,
            "rest_days": self.rest_days,
        }


def team_form(
    df: pd.DataFrame,
    team: str,
    as_of_date: datetime | pd.Timestamp,
    *,
    last_n: int = 10,
    lookback_days: int | None = None,
) -> TeamForm:
    """Compute recent-form summary for ``team`` strictly before ``as_of_date``.

    Uses up to ``last_n`` most recent matches. Optional ``lookback_days`` further
    restricts to matches within that many days.
    """
    as_of = pd.Timestamp(as_of_date)
    mask = (df["date"] < as_of) & ((df["home_team"] == team) | (df["away_team"] == team))
    if lookback_days is not None:
        mask &= df["date"] >= (as_of - pd.Timedelta(days=lookback_days))

    recent = df.loc[mask].sort_values("date").tail(last_n)
    if recent.empty:
        return TeamForm(team, 0, 0, 0, 0, 0, 0, None, None)

    wins = draws = losses = gf = ga = 0
    for row in recent.itertuples(index=False):
        if row.home_team == team:
            mine, theirs = int(row.home_score), int(row.away_score)
        else:
            mine, theirs = int(row.away_score), int(row.home_score)
        gf += mine
        ga += theirs
        if mine > theirs:
            wins += 1
        elif mine < theirs:
            losses += 1
        else:
            draws += 1

    last_date = recent["date"].max()
    rest = (as_of - last_date) / pd.Timedelta(days=1)
    return TeamForm(team, len(recent), wins, draws, losses, gf, ga, last_date, float(rest))


__all__ = ["TeamForm", "team_form"]
