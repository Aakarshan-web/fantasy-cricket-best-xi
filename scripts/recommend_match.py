"""Recommend an XI for a fixture by team names.

Run:  python -m scripts.recommend_match "India" "Australia"
"""

import sys

from src.recommend.service import recommend


def main(argv):
    if len(argv) < 2:
        print('Usage: python -m scripts.recommend_match "Team A" "Team B"')
        return
    team_a, team_b = argv[0], argv[1]
    res = recommend(team_a, team_b)

    if res.get("status") != "optimal":
        print(res.get("message", "Could not build a team."))
        return

    xi = res["xi"]
    print(f"\n{team_a}  vs  {team_b}   —   Recommended Fantasy XI\n")
    print(f"{'#':<2} {'Player':<18}{'Team':<16}{'Role':<13}{'Pts':>4} {'Cr':>5} "
          f"{'Conf':>5} {'Risk':<13} Why")
    print("-" * 104)
    for _, r in xi.iterrows():
        tag = " (C)" if r["player"] == res["captain"] else \
              " (VC)" if r["player"] == res["vice_captain"] else ""
        why = "; ".join(r["reasons"][:2])
        print(f"{r['rank']:<2} {r['player'] + tag:<18}{str(r['team']):<16}{r['role']:<13}"
              f"{r['pred_points']:>4.0f} {r['credits']:>5.1f} {r['confidence']:>4}% "
              f"{r['risk']:<13} {why}")
    print("-" * 104)
    print(f"Captain: {res['captain']}   Vice-Captain: {res['vice_captain']}")
    print(f"Credits: {res['total_credits']}/100   Expected pts (incl. C/VC): "
          f"{res['expected_points']}"
          + ("   [roles relaxed]" if res.get("roles_relaxed") else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
