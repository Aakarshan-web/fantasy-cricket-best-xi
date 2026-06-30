"""Explainability layer: confidence, risk, plain-English reasons, ranking.

All derived from data we already have (historical points + the M3 features) —
no model retraining. Reasons are rule-based on purpose: deterministic, free,
and easy to justify.
"""

from __future__ import annotations

import pandas as pd

# risk thresholds on coefficient of variation (std/mean of historical points)
CV_SAFE = 0.6
CV_BALANCED = 1.0
FULL_CONFIDENCE_MATCHES = 8     # matches at which the sample factor maxes out


def player_consistency(stats: pd.DataFrame) -> pd.DataFrame:
    """Per-player consistency, confidence (40-95) and risk tag, from history."""
    g = stats.groupby("player")["total_points"]
    out = g.agg(matches="count", mean_pts="mean", std_pts="std").reset_index()
    out["std_pts"] = out["std_pts"].fillna(0.0)
    out["cv"] = out["std_pts"] / out["mean_pts"].clip(lower=1.0)

    sample_factor = (out["matches"] / FULL_CONFIDENCE_MATCHES).clip(upper=1.0)
    consistency = 1.0 / (1.0 + out["cv"])           # 1 when perfectly steady
    out["confidence"] = (100 * consistency * sample_factor).clip(40, 95).round().astype(int)

    def risk(r):
        if r["matches"] < 3:
            return "Differential"                   # too little data to trust
        if r["cv"] < CV_SAFE:
            return "Safe"
        if r["cv"] < CV_BALANCED:
            return "Balanced"
        return "Differential"

    out["risk"] = out.apply(risk, axis=1)
    return out[["player", "matches", "mean_pts", "cv", "confidence", "risk"]]


def build_reasons(row, points_col: str = "pred_points") -> list:
    """Generate up to ~4 salient, human-readable reasons for one player-fixture."""
    def num(key):
        v = row.get(key)
        return float(v) if v is not None and pd.notna(v) else None

    reasons = []
    pred = num(points_col)
    if pred is not None:
        reasons.append(f"Projected {pred:.0f} fantasy pts")

    base = num("prev_avg_pts")
    form = num("form_3")
    if base and form:
        if form >= 1.15 * base:
            reasons.append(f"In form — {form:.0f} avg last 3 (career {base:.0f})")
        elif form <= 0.70 * base:
            reasons.append(f"Out of form — {form:.0f} avg last 3 (career {base:.0f})")

    venue = num("venue_avg_pts")
    if base and venue and venue >= 1.15 * base:
        reasons.append(f"Strong at this venue ({venue:.0f} avg)")

    opp = num("opp_avg_pts")
    opp_name = row.get("opposition")
    if base and opp and opp >= 1.15 * base:
        reasons.append(f"Good record vs {opp_name} ({opp:.0f} avg)")

    matches = num("career_matches")
    if matches is not None:
        if matches >= 30:
            reasons.append(f"Experienced ({int(matches)} prior matches)")
        elif matches < 5:
            reasons.append(f"Limited data ({int(matches)} prior matches)")

    return reasons[:4]


def annotate(fixture: pd.DataFrame, consistency: pd.DataFrame,
             points_col: str = "pred_points") -> pd.DataFrame:
    """Add rank, confidence, risk, and reasons to a fixture's player rows."""
    df = fixture.merge(consistency[["player", "confidence", "risk"]],
                       on="player", how="left")
    df["confidence"] = df["confidence"].fillna(45).astype(int)
    df["risk"] = df["risk"].fillna("Differential")
    df = df.sort_values(points_col, ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    df["reasons"] = df.apply(lambda r: build_reasons(r, points_col), axis=1)
    return df
