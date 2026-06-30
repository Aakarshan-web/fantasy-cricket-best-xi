"""Infer each player's primary role from career involvement.

CricSheet does not label player roles, so we infer them from how a player
actually contributed across matches:
  - Wicketkeeper : credited with at least one stumping (only keepers stump).
  - Bowler       : bowls in a large share of matches but faces few balls.
  - AllRounder   : bowls regularly AND contributes meaningfully with the bat.
  - Batter       : everyone else.

These are heuristics, not ground truth; thresholds are tunable below and a
manual override can refine specific players later.
"""

from __future__ import annotations

import pandas as pd

# --- tunable thresholds ---
BOWL_SHARE_THRESHOLD = 0.40   # bowls in >= 40% of their matches => "bowls regularly"
BAT_RUNS_MEANINGFUL = 15.0    # avg runs/match to count as a real batting contribution
                              # (runs separate tail bowlers from real batters far better
                              #  than balls faced, which inflates Test tailenders)
MIN_MATCHES = 3               # fewer matches => role flagged low-confidence

ROLES = ("Batter", "Bowler", "AllRounder", "Wicketkeeper")


def infer_roles(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per player: role + the involvement stats behind it."""
    agg = df.groupby("player").agg(
        matches=("match_id", "nunique"),
        runs=("runs", "sum"),
        balls_faced=("balls_faced", "sum"),
        balls_bowled=("balls_bowled", "sum"),
        bowl_inns=("balls_bowled", lambda s: (s > 0).sum()),
        stumpings=("stumpings", "sum"),
        total_points=("total_points", "mean"),
    ).reset_index()

    agg["bowl_share"] = agg["bowl_inns"] / agg["matches"]
    agg["avg_runs"] = agg["runs"] / agg["matches"]
    agg["avg_balls_faced"] = agg["balls_faced"] / agg["matches"]

    def classify(r) -> str:
        if r["stumpings"] > 0:
            return "Wicketkeeper"
        bowls_regularly = r["bowl_share"] >= BOWL_SHARE_THRESHOLD
        bats_meaningfully = r["avg_runs"] >= BAT_RUNS_MEANINGFUL
        if bowls_regularly and bats_meaningfully:
            return "AllRounder"
        if bowls_regularly:
            return "Bowler"
        return "Batter"

    agg["role"] = agg.apply(classify, axis=1)
    agg["low_confidence"] = agg["matches"] < MIN_MATCHES
    return agg.rename(columns={"total_points": "avg_fantasy_points"})
