"""Build the processed per-player-per-match dataset from raw CricSheet files.

Usage (from the project root):
    python -m scripts.run_etl

Reads every *.yaml / *.json in data/raw/, parses each with parse_match(), and
writes one tidy table (one row per player per match) to data/processed/ as both
Parquet (fast, typed) and CSV (easy to eyeball). This is intentionally a thin
orchestration layer — all the real logic lives in parse_match.py.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.config import RAW_DIR, PROCESSED_DIR
from src.etl.parse_match import parse_match

MATCH_GLOBS = ("*.yaml", "*.yml", "*.json")


def find_match_files(raw_dir: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in MATCH_GLOBS:
        files.extend(raw_dir.glob(pattern))
    return sorted(files)


def build_dataset(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    files = find_match_files(raw_dir)
    if not files:
        raise FileNotFoundError(
            f"No match files found in {raw_dir}. "
            "Download CricSheet IPL data (see README) and unzip it there."
        )

    all_records, skipped = [], 0
    for fp in tqdm(files, desc="Parsing matches"):
        try:
            _meta, records = parse_match(fp)
            all_records.extend(records)
        except Exception as exc:  # one malformed file shouldn't kill the run
            skipped += 1
            tqdm.write(f"  skipped {fp.name}: {exc}")

    df = pd.DataFrame(all_records)

    # Append Dream11 fantasy points (M1). Kept as a separate, config-driven step
    # so the scoring system can change without re-running the (slow) parse stage.
    from src.fantasy.scoring import add_fantasy_points
    df = add_fantasy_points(df, fmt="T20")

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "player_match_stats.parquet", index=False)
    df.to_csv(out_dir / "player_match_stats.csv", index=False)

    print(f"\nParsed {len(files) - skipped} matches ({skipped} skipped).")
    print(f"Rows (player-innings): {len(df):,}  |  Unique players: {df['player'].nunique():,}")
    print(f"Avg fantasy points/row: {df['total_points'].mean():.1f}  "
          f"|  Max: {df['total_points'].max():.0f}")
    print(f"Saved -> {out_dir / 'player_match_stats.parquet'}")
    return df


if __name__ == "__main__":
    build_dataset()
