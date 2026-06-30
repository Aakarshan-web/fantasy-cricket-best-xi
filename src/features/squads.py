"""Build per-team, per-season squads (with roles) for match selection."""

from __future__ import annotations

import pandas as pd


def _season(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["date"], errors="coerce").dt.year


def build_squads(df: pd.DataFrame, roles: pd.DataFrame) -> pd.DataFrame:
    """One row per (competition, team, season, player) with role + appearances."""
    d = df.dropna(subset=["team"]).copy()
    # competition can be null for bilateral series (no event name); groupby would
    # otherwise drop those rows, so fill it.
    d["competition"] = d["competition"].fillna("Unknown")
    d["season"] = _season(d)
    d = d.dropna(subset=["season"])
    d["season"] = d["season"].astype(int)
    squads = (
        d.groupby(["competition", "team", "season", "player"])
         .agg(matches=("match_id", "nunique"))
         .reset_index()
         .merge(roles[["player", "role"]], on="player", how="left")
    )
    return squads


def latest_squad(squads: pd.DataFrame, team: str, competition: str | None = None) -> pd.DataFrame:
    """Players who played for a team in its most recent season in the data."""
    s = squads[squads["team"] == team]
    if competition:
        s = s[s["competition"] == competition]
    if s.empty:
        return s
    latest = s["season"].max()
    return (s[s["season"] == latest]
            .sort_values("matches", ascending=False)
            .reset_index(drop=True))
