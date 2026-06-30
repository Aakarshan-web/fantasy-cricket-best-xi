"""Tests for the recommendation service (feature assembly + end-to-end)."""

import numpy as np
import pandas as pd

from src.recommend.service import build_candidate_features, recommend


class _DummyModel:
    """Stand-in model: predicts the player's prior average (no training needed)."""
    def predict(self, X):
        return X["prev_avg_pts"].to_numpy()


def _stats():
    rows = []
    rng = np.random.default_rng(0)
    comp = ["Wicketkeeper", "Batter", "Batter", "Batter", "Batter",
            "AllRounder", "AllRounder", "Bowler", "Bowler", "Bowler", "Bowler"]
    for team, opp in [("A", "B"), ("B", "A")]:
        for j, role in enumerate(comp):
            base = 60 - j * 3
            for mexp in range(8):       # 8 matches of history each
                rows.append({"player": f"{team}{j}", "team": team, "opposition": opp,
                             "date": f"2023-04-{mexp+1:02d}", "runs": base // 2,
                             "wickets": 1, "total_points": base + rng.integers(-5, 5)})
    return pd.DataFrame(rows)


def _squads(stats):
    s = stats[["player", "team"]].drop_duplicates()
    comp = ["Wicketkeeper", "Batter", "Batter", "Batter", "Batter",
            "AllRounder", "AllRounder", "Bowler", "Bowler", "Bowler", "Bowler"]
    s = s.copy()
    s["role"] = [comp[int(p[1:])] for p in s["player"]]
    s["season"] = 2023
    s["competition"] = "IPL"
    s["matches"] = 8
    return s


def test_opponent_history_feature():
    stats = _stats()
    sq = _squads(stats)
    cands = build_candidate_features(sq[sq.team == "A"][["player", "team", "role"]],
                                     sq[sq.team == "B"][["player", "team", "role"]],
                                     "A", "B", stats)
    # opp_avg_pts for an A player must equal their mean vs B in the data
    a0 = cands[cands.player == "A0"].iloc[0]
    expected = stats[(stats.player == "A0") & (stats.opposition == "B")]["total_points"].mean()
    assert abs(a0["opp_avg_pts"] - expected) < 1e-6


def test_recommend_end_to_end():
    stats = _stats()
    sq = _squads(stats)
    res = recommend("A", "B", squads=sq, stats=stats, model=_DummyModel())
    assert res["status"] == "optimal"
    assert len(res["xi"]) == 11
    assert res["total_credits"] <= 100
    # captain is the top-ranked player in the XI
    assert res["xi"].iloc[0]["player"] == res["captain"]
    assert "rankings" in res and len(res["rankings"]) >= 11
