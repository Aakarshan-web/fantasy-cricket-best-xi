"""Tests for confidence, risk, and reason generation."""

import numpy as np
import pandas as pd

from src.recommend.explain import player_consistency, build_reasons, annotate


def _history():
    rows = []
    # steady veteran: consistent ~50 pts over 20 matches -> Safe, high confidence
    rows += [{"player": "Steady", "total_points": 50 + (i % 3)} for i in range(20)]
    # volatile veteran: swings 0..120 -> Differential
    rows += [{"player": "Volatile", "total_points": 0 if i % 2 else 120} for i in range(20)]
    # newcomer: 2 matches -> Differential (too little data)
    rows += [{"player": "Newbie", "total_points": 60} for _ in range(2)]
    return pd.DataFrame(rows)


def test_confidence_and_risk():
    c = player_consistency(_history()).set_index("player")
    assert c.loc["Steady", "risk"] == "Safe"
    assert c.loc["Volatile", "risk"] == "Differential"
    assert c.loc["Newbie", "risk"] == "Differential"          # low sample
    # steady should be more confident than volatile
    assert c.loc["Steady", "confidence"] > c.loc["Volatile", "confidence"]
    assert 40 <= c.loc["Steady", "confidence"] <= 95


def test_reasons_mention_form_and_projection():
    row = {"pred_points": 72, "prev_avg_pts": 40, "form_3": 60,
           "venue_avg_pts": 38, "opp_avg_pts": 38, "career_matches": 50,
           "opposition": "CSK"}
    reasons = build_reasons(pd.Series(row))
    assert any("Projected 72" in r for r in reasons)
    assert any("In form" in r for r in reasons)
    assert any("Experienced" in r for r in reasons)


def test_annotate_ranks_and_tags():
    fixture = pd.DataFrame({
        "player": ["A", "B", "C"], "pred_points": [30, 50, 40],
        "prev_avg_pts": [30, 50, 40], "form_3": [30, 50, 40],
        "venue_avg_pts": [30, 50, 40], "opp_avg_pts": [30, 50, 40],
        "career_matches": [10, 10, 10], "opposition": ["X", "X", "X"],
    })
    cons = pd.DataFrame({"player": ["A", "B", "C"], "confidence": [70, 80, 60],
                         "risk": ["Safe", "Safe", "Balanced"]})
    out = annotate(fixture, cons).set_index("player")
    assert out.loc["B", "rank"] == 1            # highest projected
    assert out.loc["A", "rank"] == 3
    assert isinstance(out.loc["B", "reasons"], list)
