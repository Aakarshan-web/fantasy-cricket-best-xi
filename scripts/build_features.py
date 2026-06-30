"""Build roles + squads from the M1 dataset.  Run: python -m scripts.build_features"""

import pandas as pd

from src.config import PROCESSED_DIR
from src.features.roles import infer_roles
from src.features.squads import build_squads


def main():
    df = pd.read_parquet(PROCESSED_DIR / "player_match_stats.parquet")
    roles = infer_roles(df)
    squads = build_squads(df, roles)

    roles.to_parquet(PROCESSED_DIR / "player_roles.parquet", index=False)
    squads.to_parquet(PROCESSED_DIR / "team_squads.parquet", index=False)

    print("Role distribution:")
    print(roles["role"].value_counts().to_string())
    print(f"\nPlayers: {len(roles):,}  |  low-confidence (<3 matches): "
          f"{int(roles['low_confidence'].sum()):,}")
    print(f"Saved player_roles.parquet and team_squads.parquet to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
