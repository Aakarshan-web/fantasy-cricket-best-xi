"""Fantasy points engine: convert one player-match record into fantasy points.

Pure functions, no I/O. All values come from rules.py, so the system is fully
config-driven. Input is a per-player-per-match record (dict or pandas Series)
from the M0 ETL, with keys: runs, balls_faced, fours, sixes, out, wickets,
runs_conceded, balls_bowled, maidens, catches, stumpings, run_outs
(and optionally bowled_lbw_wickets).
"""

from __future__ import annotations

from .rules import FantasyRules, get_rules


def _g(rec, key, default=0):
    """Safe getter that works for both dicts and pandas Series."""
    val = rec.get(key, default)
    return default if val is None else val


def _tier_points(value, tiers) -> float:
    for low, high, pts in tiers:
        if low <= value <= high:
            return pts
    return 0


def batting_points(rec, rules: FantasyRules) -> float:
    r = rules.batting
    runs = _g(rec, "runs")
    balls = _g(rec, "balls_faced")

    pts = runs * r.run
    pts += _g(rec, "fours") * r.four_bonus
    pts += _g(rec, "sixes") * r.six_bonus

    # one milestone bonus only (the highest reached)
    if runs >= 100:
        pts += r.bonus_100
    elif runs >= 50:
        pts += r.bonus_50
    elif runs >= 30:
        pts += r.bonus_30

    # duck (dismissed for 0). Bowler exclusion handled in M2 once roles exist.
    if _g(rec, "out") == 1 and runs == 0:
        pts += r.duck

    # strike-rate bonus / penalty (gated by a minimum number of balls)
    if balls >= r.sr_min_balls:
        strike_rate = runs / balls * 100
        pts += _tier_points(strike_rate, r.sr_tiers)

    return float(pts)


def bowling_points(rec, rules: FantasyRules) -> float:
    b = rules.bowling
    wickets = _g(rec, "wickets")
    balls = _g(rec, "balls_bowled")

    pts = wickets * b.wicket
    pts += _g(rec, "maidens") * b.maiden
    pts += _g(rec, "bowled_lbw_wickets") * b.bowled_lbw_bonus  # 0 if column absent

    # one haul bonus only (the highest reached)
    if wickets >= 5:
        pts += b.bonus_5w
    elif wickets == 4:
        pts += b.bonus_4w
    elif wickets == 3:
        pts += b.bonus_3w

    # economy bonus / penalty (gated by a minimum number of balls)
    if balls >= b.econ_min_balls:
        economy = _g(rec, "runs_conceded") / (balls / 6)
        pts += _tier_points(economy, b.econ_tiers)

    return float(pts)


def fielding_points(rec, rules: FantasyRules) -> float:
    f = rules.fielding
    catches = _g(rec, "catches")

    pts = catches * f.catch
    if catches >= 3:
        pts += f.catch3_bonus
    pts += _g(rec, "stumpings") * f.stumping
    pts += _g(rec, "run_outs") * f.run_out

    return float(pts)


def score_record(rec, rules: FantasyRules | None = None) -> dict:
    """Return {bat_points, bowl_points, field_points, total_points} for one record."""
    rules = rules or get_rules()
    bat = batting_points(rec, rules)
    bowl = bowling_points(rec, rules)
    field = fielding_points(rec, rules)
    base = rules.playing_xi if rules.include_playing_xi else 0.0
    return {
        "bat_points": bat,
        "bowl_points": bowl,
        "field_points": field,
        "total_points": bat + bowl + field + base,
    }


def add_fantasy_points(df, fmt: str = "T20"):
    """Append bat/bowl/field/total point columns to a player-match DataFrame."""
    import pandas as pd

    rules = get_rules(fmt)
    scored = df.apply(lambda row: pd.Series(score_record(row, rules)), axis=1)
    return df.join(scored)
