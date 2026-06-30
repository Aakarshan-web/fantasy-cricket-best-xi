"""Unit tests for the fantasy points engine, using hand-computed scorecards."""

from src.fantasy.scoring import score_record, batting_points, bowling_points, fielding_points
from src.fantasy.rules import get_rules

R = get_rules("T20")


def test_batter_fifty_with_strike_rate_bonus():
    # 50 off 30 (SR 166.67): 50 runs + 4 fours(+4) + 2 sixes(+4) + fifty(+8) + SR tier(+4)
    rec = {"runs": 50, "balls_faced": 30, "fours": 4, "sixes": 2, "out": 1}
    assert batting_points(rec, R) == 50 + 4 + 4 + 8 + 4          # 70
    assert score_record(rec, R)["total_points"] == 70 + 4         # + playing XI


def test_century_replaces_fifty():
    # 100 should add only the century bonus (+16), not fifty as well
    rec = {"runs": 100, "balls_faced": 50, "fours": 0, "sixes": 0, "out": 0}
    # 100 runs + century 16 + SR(200 -> +6)
    assert batting_points(rec, R) == 100 + 16 + 6


def test_duck_penalty():
    rec = {"runs": 0, "balls_faced": 3, "out": 1}
    assert batting_points(rec, R) == -2          # SR not applied (<10 balls)


def test_bowler_three_for_with_economy():
    # 3 wickets, 4 overs (24 balls), 20 runs (econ 5.0): 75 + maiden 12 + 3w(+4) + econ(+4)
    rec = {"wickets": 3, "balls_bowled": 24, "runs_conceded": 20, "maidens": 1}
    assert bowling_points(rec, R) == 75 + 12 + 4 + 4             # 95


def test_bowler_five_for_takes_only_highest_haul():
    rec = {"wickets": 5, "balls_bowled": 24, "runs_conceded": 30, "maidens": 0}
    # 125 + 5w(16) + econ(30/4=7.5 -> 0 tier) ; not 3w+4w+5w stacked
    assert bowling_points(rec, R) == 125 + 16


def test_keeper_fielding_with_catch_bonus():
    rec = {"catches": 3, "stumpings": 1, "run_outs": 0}
    assert fielding_points(rec, R) == 3 * 8 + 4 + 12            # 40


def test_economy_needs_minimum_overs():
    # only 6 balls bowled (<2 overs): no economy points even though econ is huge
    rec = {"wickets": 0, "balls_bowled": 6, "runs_conceded": 20, "maidens": 0}
    assert bowling_points(rec, R) == 0


def test_all_rounder_combines_disciplines():
    rec = {"runs": 30, "balls_faced": 20, "fours": 3, "sixes": 0, "out": 1,
           "wickets": 2, "balls_bowled": 24, "runs_conceded": 24, "maidens": 0,
           "catches": 1}
    out = score_record(rec, R)
    # bat: 30 + 3 fours + thirty(4) + SR(150 -> +2) = 39
    assert out["bat_points"] == 30 + 3 + 4 + 2
    # bowl: 2*25 + econ(24/4=6.0 -> +2) = 52
    assert out["bowl_points"] == 52
    # field: 1 catch = 8
    assert out["field_points"] == 8
    assert out["total_points"] == 39 + 52 + 8 + 4
