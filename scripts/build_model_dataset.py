"""Build the leakage-free model dataset.  Run: python -m scripts.build_model_dataset"""

import pandas as pd

from src.config import PROCESSED_DIR
from src.features.engineer import build_model_dataset


def main():
    stats = pd.read_parquet(PROCESSED_DIR / "player_match_stats.parquet")
    roles = pd.read_parquet(PROCESSED_DIR / "player_roles.parquet")

    model_df = build_model_dataset(stats, roles)
    out = PROCESSED_DIR / "model_dataset.parquet"
    model_df.to_parquet(out, index=False)

    print(f"Model dataset: {len(model_df):,} rows x {model_df.shape[1]} cols")
    print(f"Date range: {model_df['date'].min().date()} -> {model_df['date'].max().date()}")
    print(f"Target (total_points) mean={model_df['total_points'].mean():.1f}, "
          f"std={model_df['total_points'].std():.1f}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
