"""Inspect how (and why) a player was classified.

Usage:
    python -m scripts.check_player "Bumrah"        # substring match
    python -m scripts.check_player "Jadeja" "Pant" # several at once
    python -m scripts.check_player --role AllRounder   # list everyone in a role
"""

import sys
import pandas as pd

from src.config import PROCESSED_DIR

COLS = ["player", "role", "matches", "avg_runs", "avg_balls_faced",
        "bowl_share", "stumpings", "avg_fantasy_points", "low_confidence"]


def main(argv):
    roles = pd.read_parquet(PROCESSED_DIR / "player_roles.parquet")

    if argv and argv[0] == "--role":
        sub = roles[roles["role"] == argv[1]].sort_values("matches", ascending=False)
        print(f"{len(sub)} players classified as {argv[1]} (top 30 by matches):")
        print(sub[COLS].head(30).round(2).to_string(index=False))
        return

    for query in argv:
        hits = roles[roles["player"].str.contains(query, case=False, na=False)]
        if hits.empty:
            print(f"\nNo player matching '{query}'.")
            continue
        print(f"\nMatches for '{query}':")
        print(hits[COLS].round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])