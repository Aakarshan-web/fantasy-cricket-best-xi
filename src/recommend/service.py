"""End-to-end recommendation service: team_a vs team_b -> explained fantasy XI.

This is the single entry point the UI calls. It assembles each player's CURRENT
form from history (career averages, recent form, and record vs the actual
opponent), predicts points, prices, optimizes, and annotates with confidence /
risk / reasons.
"""

from __future__ import annotations

import pandas as pd

from src.config import PROCESSED_DIR
from src.features.squads import latest_squad
from src.models.predict import predict_points
from src.optimizer.credits import assign_credits
from src.optimizer.select_xi import select_xi
from src.recommend.explain import annotate, player_consistency


def _career_snapshot(stats: pd.DataFrame) -> pd.DataFrame:
    return stats.groupby("player").agg(
        career_matches=("total_points", "count"),
        prev_avg_pts=("total_points", "mean"),
        prev_avg_runs=("runs", "mean"),
        prev_avg_wkts=("wickets", "mean"),
    ).reset_index()


def _recent_form(stats: pd.DataFrame) -> pd.DataFrame:
    s = stats.copy()
    s["date"] = pd.to_datetime(s["date"], errors="coerce")
    s = s.sort_values(["player", "date"])
    g = s.groupby("player")["total_points"]
    form3 = g.apply(lambda x: x.tail(3).mean()).rename("form_3")
    form5 = g.apply(lambda x: x.tail(5).mean()).rename("form_5")
    return pd.concat([form3, form5], axis=1).reset_index()


def build_candidate_features(squad_a, squad_b, team_a, team_b, stats) -> pd.DataFrame:
    """One feature row per candidate, with form built from history (no leakage:
    these are an upcoming match, so all history is legitimately 'prior')."""
    snap = _career_snapshot(stats)
    form = _recent_form(stats)
    vs_opp = stats.groupby(["player", "opposition"])["total_points"].mean()

    cands = pd.concat([squad_a.assign(opponent=team_b),
                       squad_b.assign(opponent=team_a)], ignore_index=True)
    cands = cands.merge(snap, on="player", how="left").merge(form, on="player", how="left")

    def opp_avg(r):
        try:
            return vs_opp.loc[(r["player"], r["opponent"])]
        except KeyError:
            return r["prev_avg_pts"]

    cands["opp_avg_pts"] = cands.apply(opp_avg, axis=1)
    cands["venue_avg_pts"] = cands["prev_avg_pts"]      # venue not specified -> neutral
    cands["opposition"] = cands["opponent"]
    cands["form_3"] = cands["form_3"].fillna(cands["prev_avg_pts"])
    cands["form_5"] = cands["form_5"].fillna(cands["prev_avg_pts"])
    cands["career_matches"] = cands["career_matches"].fillna(0)

    # a player with no history at all can't be scored -> drop
    return cands.dropna(subset=["prev_avg_pts"]).reset_index(drop=True)


def recommend(team_a: str, team_b: str, *, squads=None, stats=None,
              model=None, constraints=None) -> dict:
    squads = squads if squads is not None else pd.read_parquet(PROCESSED_DIR / "team_squads.parquet")
    stats = stats if stats is not None else pd.read_parquet(PROCESSED_DIR / "player_match_stats.parquet")

    sa = latest_squad(squads, team_a)[["player", "team", "role"]]
    sb = latest_squad(squads, team_b)[["player", "team", "role"]]
    if sa.empty or sb.empty:
        missing = team_a if sa.empty else team_b
        return {"status": "error", "message": f"No squad found for '{missing}'."}

    cands = build_candidate_features(sa, sb, team_a, team_b, stats)
    cands["pred_points"] = predict_points(cands, model=model)
    cands["credits"] = assign_credits(cands["pred_points"])

    res = select_xi(cands, constraints=constraints)
    if res["status"] != "optimal":
        return res

    consistency = player_consistency(stats)
    res["xi"] = annotate(res["xi"], consistency)
    res["rankings"] = annotate(cands, consistency)
    res["team_a"], res["team_b"] = team_a, team_b
    return res
