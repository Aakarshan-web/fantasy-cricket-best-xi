"""Demo: recommend an explained fantasy XI for one fixture.

Fixture -> predict points -> credits -> optimize XI -> annotate with
confidence, risk and plain-English reasons.

Run:  python -m scripts.recommend_xi [match_id]
"""

import sys
import pandas as pd

from src.config import PROCESSED_DIR
from src.models.predict import predict_points
from src.optimizer.credits import assign_credits
from src.optimizer.select_xi import select_xi
from src.recommend.explain import player_consistency, annotate


def main(argv):
    model_df = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    stats = pd.read_parquet(PROCESSED_DIR / "player_match_stats.parquet")
    consistency = player_consistency(stats)

    match_id = argv[0] if argv else model_df["match_id"].value_counts().idxmax()
    fixture = model_df[model_df["match_id"] == match_id].dropna(subset=["team"]).copy()
    fixture["pred_points"] = predict_points(fixture)
    fixture["credits"] = assign_credits(fixture["pred_points"])

    res = select_xi(fixture)
    if res["status"] != "optimal":
        print("No valid XI could be formed.")
        return

    xi = annotate(res["xi"], consistency)
    teams = fixture["team"].dropna().unique()
    print(f"Fixture {match_id}: {' vs '.join(map(str, teams))}\n")
    print(f"{'#':<2} {'Player':<16}{'Team':<14}{'Role':<13}{'Pts':>4} {'Cr':>5} "
          f"{'Conf':>5} {'Risk':<13} Why")
    print("-" * 100)
    for _, r in xi.iterrows():
        tag = " (C)" if r["player"] == res["captain"] else \
              " (VC)" if r["player"] == res["vice_captain"] else ""
        why = "; ".join(r["reasons"][:2])
        print(f"{r['rank']:<2} {r['player'] + tag:<16}{str(r['team']):<14}{r['role']:<13}"
              f"{r['pred_points']:>4.0f} {r['credits']:>5.1f} {r['confidence']:>4}% "
              f"{r['risk']:<13} {why}")
    print("-" * 100)
    print(f"Captain: {res['captain']}   Vice-Captain: {res['vice_captain']}")
    print(f"Credits: {res['total_credits']}/100   "
          f"Expected pts (incl. C/VC): {res['expected_points']}"
          + ("   [roles relaxed]" if res["roles_relaxed"] else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
