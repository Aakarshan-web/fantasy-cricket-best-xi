"""Pick the optimal fantasy XI via 0/1 integer linear programming (PuLP).

Maximize total predicted points subject to Dream11 constraints: squad size,
credit budget, per-role min/max, and a per-team cap. Captain (2x) and
vice-captain (1.5x) are the two highest-predicted players in the chosen XI.
If the role minimums can't be met by the available pool, they're relaxed and
the result is flagged, so the function always returns a usable team.
"""

from __future__ import annotations

import pandas as pd
import pulp

DEFAULT_CONSTRAINTS = {
    "team_size": 11,
    "budget": 100.0,
    "max_per_team": 7,
    "roles": {                       # role -> (min, max)
        "Wicketkeeper": (1, 4),
        "Batter": (3, 6),
        "AllRounder": (1, 4),
        "Bowler": (3, 6),
    },
}


def _solve(cands: pd.DataFrame, points_col, credit_col, c, enforce_roles: bool):
    prob = pulp.LpProblem("best_xi", pulp.LpMaximize)
    idx = list(cands.index)
    x = pulp.LpVariable.dicts("pick", idx, cat="Binary")

    # objective: maximize total predicted points
    prob += pulp.lpSum(cands.loc[i, points_col] * x[i] for i in idx)

    # squad size + budget
    prob += pulp.lpSum(x[i] for i in idx) == c["team_size"]
    prob += pulp.lpSum(cands.loc[i, credit_col] * x[i] for i in idx) <= c["budget"]

    # per-team cap
    for team in cands["team"].unique():
        members = [i for i in idx if cands.loc[i, "team"] == team]
        prob += pulp.lpSum(x[i] for i in members) <= c["max_per_team"]

    # per-role min/max
    if enforce_roles:
        for role, (lo, hi) in c["roles"].items():
            members = [i for i in idx if cands.loc[i, "role"] == role]
            prob += pulp.lpSum(x[i] for i in members) >= lo
            prob += pulp.lpSum(x[i] for i in members) <= hi

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[prob.status] != "Optimal":
        return None
    return [i for i in idx if x[i].value() and x[i].value() > 0.5]


def select_xi(candidates: pd.DataFrame,
              points_col: str = "pred_points",
              credit_col: str = "credits",
              constraints: dict | None = None) -> dict:
    """Return {xi, captain, vice_captain, expected_points, roles_relaxed, status}."""
    c = constraints or DEFAULT_CONSTRAINTS
    cands = candidates.reset_index(drop=True)

    chosen = _solve(cands, points_col, credit_col, c, enforce_roles=True)
    roles_relaxed = False
    if chosen is None:                       # pool can't satisfy role mins -> relax
        chosen = _solve(cands, points_col, credit_col, c, enforce_roles=False)
        roles_relaxed = True
    if chosen is None:
        return {"status": "infeasible", "xi": cands.iloc[0:0]}

    xi = cands.loc[chosen].sort_values(points_col, ascending=False).reset_index(drop=True)
    captain = xi.iloc[0]["player"]
    vice_captain = xi.iloc[1]["player"] if len(xi) > 1 else None

    # expected points with captaincy multipliers (C 2x => +1x, VC 1.5x => +0.5x)
    expected = xi[points_col].sum() + xi.iloc[0][points_col] + 0.5 * xi.iloc[1][points_col]

    return {
        "status": "optimal",
        "xi": xi,
        "captain": captain,
        "vice_captain": vice_captain,
        "expected_points": round(float(expected), 1),
        "total_credits": round(float(xi[credit_col].sum()), 1),
        "roles_relaxed": roles_relaxed,
    }
