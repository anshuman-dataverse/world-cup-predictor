"""Head-to-head lookups, gated by ``as_of_date``."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd


@dataclass
class H2HSummary:
    team_a: str
    team_b: str
    matches: int
    a_wins: int
    draws: int
    b_wins: int
    goals_a: int
    goals_b: int
    last_meeting: pd.Timestamp | None

    def to_dict(self) -> dict:
        return {
            "team_a": self.team_a,
            "team_b": self.team_b,
            "matches": self.matches,
            "a_wins": self.a_wins,
            "draws": self.draws,
            "b_wins": self.b_wins,
            "goals_a": self.goals_a,
            "goals_b": self.goals_b,
            "last_meeting": self.last_meeting.date().isoformat()
            if self.last_meeting is not None
            else None,
        }


def h2h_rows(
    df: pd.DataFrame,
    team_a: str,
    team_b: str,
    as_of_date: datetime | pd.Timestamp,
    *,
    limit: int | None = None,
) -> pd.DataFrame:
    """Return raw head-to-head match rows before ``as_of_date``, newest first."""
    as_of = pd.Timestamp(as_of_date)
    pair = {team_a, team_b}
    mask = (df["date"] < as_of) & df["home_team"].isin(pair) & df["away_team"].isin(pair)
    rows = df.loc[mask].sort_values("date", ascending=False)
    return rows.head(limit) if limit else rows


def h2h_summary(
    df: pd.DataFrame,
    team_a: str,
    team_b: str,
    as_of_date: datetime | pd.Timestamp,
) -> H2HSummary:
    """Aggregate head-to-head record before ``as_of_date``."""
    rows = h2h_rows(df, team_a, team_b, as_of_date)
    if rows.empty:
        return H2HSummary(team_a, team_b, 0, 0, 0, 0, 0, 0, None)

    a_wins = draws = b_wins = ga = gb = 0
    for r in rows.itertuples(index=False):
        if r.home_team == team_a:
            sa, sb = int(r.home_score), int(r.away_score)
        else:
            sa, sb = int(r.away_score), int(r.home_score)
        ga += sa
        gb += sb
        if sa > sb:
            a_wins += 1
        elif sa < sb:
            b_wins += 1
        else:
            draws += 1

    return H2HSummary(
        team_a,
        team_b,
        len(rows),
        a_wins,
        draws,
        b_wins,
        ga,
        gb,
        rows["date"].max(),
    )


__all__ = ["H2HSummary", "h2h_rows", "h2h_summary"]
