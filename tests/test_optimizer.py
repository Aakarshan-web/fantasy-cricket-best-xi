"""Tests for the XI optimizer: constraints honored, captain logic correct."""

import pandas as pd

from src.optimizer.credits import assign_credits
from src.optimizer.select_xi import select_xi, DEFAULT_CONSTRAINTS


def _pool():
    """A realistic 22-player pool: each team fields a full mix of roles."""
    # one team's XI composition (mirrors a real side)
    comp = (["Wicketkeeper"] + ["Batter"] * 4 + ["AllRounder"] * 2 + ["Bowler"] * 4)
    rows = []
    pts = 70
    for team in ["A", "B"]:
        for j, role in enumerate(comp):
            rows.append({"player": f"{team}{j}", "team": team,
                         "role": role, "pred_points": pts})
            pts -= 2                       # all points distinct & descending
    df = pd.DataFrame(rows)
    df["credits"] = assign_credits(df["pred_points"])
    return df


def test_xi_respects_all_constraints():
    res = select_xi(_pool())
    xi = res["xi"]
    assert res["status"] == "optimal"
    assert len(xi) == DEFAULT_CONSTRAINTS["team_size"]            # exactly 11
    assert xi["credits"].sum() <= DEFAULT_CONSTRAINTS["budget"]   # within budget
    # per-team cap
    assert xi["team"].value_counts().max() <= DEFAULT_CONSTRAINTS["max_per_team"]
    # role bounds
    for role, (lo, hi) in DEFAULT_CONSTRAINTS["roles"].items():
        n = (xi["role"] == role).sum()
        assert lo <= n <= hi


def test_captain_is_highest_predicted_in_xi():
    res = select_xi(_pool())
    xi = res["xi"]
    top = xi.sort_values("pred_points", ascending=False)["player"].tolist()
    assert res["captain"] == top[0]
    assert res["vice_captain"] == top[1]


def test_credits_within_band():
    c = assign_credits(pd.Series([10, 20, 30, 40, 50]))
    assert c.min() >= 7.0 and c.max() <= 11.0
