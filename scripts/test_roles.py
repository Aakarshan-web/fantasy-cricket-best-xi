"""Unit tests for role inference, using synthetic players with clear profiles."""

import pandas as pd

from src.features.roles import infer_roles


def _rows(player, n, runs, balls_bowled, stumpings=0):
    return [{"match_id": f"m{i}", "player": player, "runs": runs,
             "balls_faced": max(runs, 1), "balls_bowled": balls_bowled,
             "stumpings": stumpings, "total_points": 0} for i in range(n)]


def test_role_classification():
    rows = []
    rows += _rows("PureBatter", 10, runs=40, balls_bowled=0)       # scores lots, never bowls
    rows += _rows("PureBowler", 10, runs=4, balls_bowled=24)       # bowls every game, tail bat
    rows += _rows("AllRounder", 10, runs=25, balls_bowled=24)      # contributes both
    rows += _rows("Keeper", 10, runs=20, balls_bowled=0, stumpings=1)  # stumps => WK
    roles = infer_roles(pd.DataFrame(rows)).set_index("player")["role"].to_dict()

    assert roles["PureBatter"] == "Batter"
    assert roles["PureBowler"] == "Bowler"
    assert roles["AllRounder"] == "AllRounder"
    assert roles["Keeper"] == "Wicketkeeper"


def test_low_confidence_flag():
    out = infer_roles(pd.DataFrame(_rows("Newbie", 2, runs=30, balls_bowled=0))).iloc[0]
    assert out["low_confidence"]
