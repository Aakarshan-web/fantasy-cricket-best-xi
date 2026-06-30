"""Central paths and constants. Import these instead of hard-coding strings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"               # CricSheet match files go here (gitignored)
PROCESSED_DIR = DATA_DIR / "processed"   # ETL outputs

# Wicket kinds credited to the bowler (run-outs / retired etc. are NOT).
BOWLER_WICKET_KINDS = {
    "bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket",
}

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)