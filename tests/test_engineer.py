"""Tests for feature engineering, focused on correctness and NO LEAKAGE."""

import pandas as pd

from src.features.engineer import build_model_dataset


def _player_series(player, dates, points, venue="V1", opp="OppX"):
    return [{"match_id": f"{player}{i}", "date": d, "competition": "IPL",
             "venue": venue, "player": player, "team": "T", "opposition": opp,
             "runs": 0, "wickets": 0, "total_points": p}
            for i, (d, p) in enumerate(zip(dates, points))]


def test_no_leakage_prior_mean():
    # points 10,20,30,40 on consecutive days
    rows = _player_series("P", ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"],
                          [10, 20, 30, 40])
    out = build_model_dataset(pd.DataFrame(rows), roles=None, min_history=0)
    out = out.sort_values("date").reset_index(drop=True)

    # row 0 (first match): no prior history -> NaN
    assert pd.isna(out.loc[0, "prev_avg_pts"])
    # row 3 (4th match): prior mean of 10,20,30 = 20  (NOT 25, which would include current 40)
    assert out.loc[3, "prev_avg_pts"] == 20
    assert out.loc[3, "prev_avg_pts"] != (10 + 20 + 30 + 40) / 4   # leakage guard
    # the target is the CURRENT match's points, untouched
    assert out.loc[3, "total_points"] == 40


def test_recent_form_window():
    rows = _player_series("Q", [f"2023-02-0{i+1}" for i in range(5)],
                          [10, 20, 30, 40, 50])
    out = build_model_dataset(pd.DataFrame(rows), roles=None, min_history=0)
    out = out.sort_values("date").reset_index(drop=True)
    # 5th match: form_3 = mean of prior 3 (20,30,40) = 30
    assert out.loc[4, "form_3"] == 30
    # form_5 at 5th match = mean of prior 4 (10,20,30,40) = 25
    assert out.loc[4, "form_5"] == 25


def test_min_history_drops_debut():
    rows = _player_series("R", ["2023-03-01", "2023-03-02"], [10, 20])
    out = build_model_dataset(pd.DataFrame(rows), roles=None, min_history=1)
    # only the 2nd match survives (debut dropped)
    assert len(out) == 1
    assert out.iloc[0]["total_points"] == 20
