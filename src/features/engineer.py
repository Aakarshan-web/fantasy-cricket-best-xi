"""Feature engineering: build the model-training table.

For every player-match we attach features describing the player's form and
context BEFORE that match, paired with the fantasy points they then scored
(the target). The cardinal rule is NO LEAKAGE: every feature uses strictly
prior matches, achieved with a shift(1) inside each player group before any
rolling/expanding aggregation.
"""

from __future__ import annotations

import pandas as pd

RECENT_WINDOWS = (3, 5)          # rolling "recent form" windows
TARGET = "total_points"
ID_COLS = ["match_id", "date", "competition", "venue", "player", "team", "opposition"]


def _prior_expanding_mean(grouped) -> pd.Series:
    """Mean of all STRICTLY PRIOR rows within each group (NaN on the first)."""
    return grouped.transform(lambda s: s.shift(1).expanding().mean())


def build_model_dataset(stats: pd.DataFrame,
                        roles: pd.DataFrame | None = None,
                        min_history: int = 1) -> pd.DataFrame:
    """Return one feature row per player-match (chronological, leakage-free).

    min_history: drop a player's first `min_history` matches (no prior data to
    build features from). Default 1 => we keep rows from a player's 2nd match on.
    """
    df = stats.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = (df.dropna(subset=["date"])
            .sort_values(["player", "date", "match_id"])
            .reset_index(drop=True))

    by_player = df.groupby("player")

    # experience: number of matches BEFORE this one
    df["career_matches"] = by_player.cumcount()

    # career-to-date prior averages
    df["prev_avg_pts"] = _prior_expanding_mean(by_player[TARGET])
    df["prev_avg_runs"] = _prior_expanding_mean(by_player["runs"])
    df["prev_avg_wkts"] = _prior_expanding_mean(by_player["wickets"])

    # recent form: rolling mean of the last N matches (prior only)
    for n in RECENT_WINDOWS:
        df[f"form_{n}"] = by_player[TARGET].transform(
            lambda s: s.shift(1).rolling(n, min_periods=1).mean()
        )

    # venue & opposition history (prior); fall back to overall prior average
    df["venue_avg_pts"] = (df.groupby(["player", "venue"])[TARGET]
                             .transform(lambda s: s.shift(1).expanding().mean()))
    df["opp_avg_pts"] = (df.groupby(["player", "opposition"])[TARGET]
                           .transform(lambda s: s.shift(1).expanding().mean()))
    df["venue_avg_pts"] = df["venue_avg_pts"].fillna(df["prev_avg_pts"])
    df["opp_avg_pts"] = df["opp_avg_pts"].fillna(df["prev_avg_pts"])

    # role (categorical) from M2
    if roles is not None:
        df = df.merge(roles[["player", "role"]], on="player", how="left")

    # drop the earliest matches with no usable history
    df = df[df["career_matches"] >= min_history].reset_index(drop=True)

    feature_cols = ["career_matches", "prev_avg_pts", "prev_avg_runs",
                    "prev_avg_wkts", *[f"form_{n}" for n in RECENT_WINDOWS],
                    "venue_avg_pts", "opp_avg_pts"]
    if roles is not None:
        feature_cols.append("role")

    keep = [c for c in ID_COLS if c in df.columns] + feature_cols + [TARGET]
    return df[keep]


FEATURE_COLUMNS = ["career_matches", "prev_avg_pts", "prev_avg_runs", "prev_avg_wkts",
                   "form_3", "form_5", "venue_avg_pts", "opp_avg_pts", "role"]
