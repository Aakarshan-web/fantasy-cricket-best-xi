"""Run the full pipeline end to end, in order.

    python -m scripts.run_pipeline

Assumes raw CricSheet JSON files are in data/raw/. Produces the processed
datasets, roles/squads, the model dataset, and the trained model — everything
the dashboard needs.
"""

import subprocess
import sys

STEPS = [
    ("ETL — parse matches into player_match_stats", "scripts.run_etl"),
    ("Features — infer roles and build squads", "scripts.build_features"),
    ("Model dataset — leakage-free features + target", "scripts.build_model_dataset"),
    ("Train — fit and persist the prediction model", "scripts.train_model"),
]


def main():
    for desc, module in STEPS:
        print(f"\n{'=' * 60}\n{desc}\n{'=' * 60}")
        result = subprocess.run([sys.executable, "-m", module])
        if result.returncode != 0:
            print(f"\nPipeline stopped — step failed: {module}")
            sys.exit(1)
    print("\nPipeline complete. Launch the app with:")
    print("    streamlit run src/app/dashboard.py")


if __name__ == "__main__":
    main()
