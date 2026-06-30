"""Train and persist the fantasy-points prediction model.

Key choices (all defensible in an interview):
  * Temporal split  : train on earlier matches, test on later ones (no future leak).
  * Honest baseline : compare against "predict the player's prior average".
  * Metrics         : MAE (points off) + Spearman rank correlation (ranking quality).
  * Model           : HistGradientBoostingRegressor (handles NaN + categoricals,
                      no extra deps). XGBoost/LightGBM benchmarked later (M10).
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import MODELS_DIR, PROCESSED_DIR

NUMERIC = ["career_matches", "prev_avg_pts", "prev_avg_runs", "prev_avg_wkts",
           "form_3", "form_5", "venue_avg_pts", "opp_avg_pts"]
CATEGORICAL = ["role"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "total_points"

MODEL_PATH = MODELS_DIR / "fantasy_points_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"


def temporal_split(df: pd.DataFrame, test_frac: float = 0.2):
    """Split chronologically: the most recent `test_frac` of matches is the test set."""
    df = df.sort_values("date")
    cutoff = df["date"].quantile(1 - test_frac)
    train = df[df["date"] < cutoff]
    test = df[df["date"] >= cutoff]
    return train, test


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X["role"] = X["role"].fillna("Unknown")
    return X


def build_pipeline() -> Pipeline:
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("role", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_depth=6,
        l2_regularization=1.0, random_state=42,
    )
    return Pipeline([("prep", prep), ("model", model)])


def _rank_corr(actual, pred) -> float:
    return pd.Series(pred).corr(pd.Series(actual.values), method="spearman")


def evaluate(model: Pipeline, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    pred = model.predict(_prepare(test))
    y = test[TARGET]

    # baselines
    global_mean = train[TARGET].mean()
    mae_global = mean_absolute_error(y, [global_mean] * len(y))
    prior = test["prev_avg_pts"].fillna(global_mean)
    mae_prior = mean_absolute_error(y, prior)

    return {
        "n_train": int(len(train)), "n_test": int(len(test)),
        "model_mae": round(float(mean_absolute_error(y, pred)), 2),
        "model_rmse": round(float(mean_squared_error(y, pred) ** 0.5), 2),
        "model_rank_corr": round(float(_rank_corr(y, pred)), 3),
        "baseline_mae_global_mean": round(float(mae_global), 2),
        "baseline_mae_prior_avg": round(float(mae_prior), 2),
    }


def train(model_dataset: pd.DataFrame | None = None, save: bool = True) -> tuple[Pipeline, dict]:
    if model_dataset is None:
        model_dataset = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")

    train_df, test_df = temporal_split(model_dataset)
    pipe = build_pipeline()
    pipe.fit(_prepare(train_df), train_df[TARGET])
    metrics = evaluate(pipe, train_df, test_df)

    if save:
        joblib.dump({"pipeline": pipe, "features": FEATURES}, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return pipe, metrics


if __name__ == "__main__":
    _pipe, metrics = train()
    print("Training complete. Test-set metrics:")
    for k, v in metrics.items():
        print(f"  {k:<28}: {v}")
    improvement = metrics["baseline_mae_prior_avg"] - metrics["model_mae"]
    print(f"\nModel beats the prior-average baseline by {improvement:.2f} MAE points"
          if improvement > 0 else
          f"\n(!) Model does NOT beat the prior-average baseline (diff {improvement:.2f}).")
    print(f"Saved -> {MODEL_PATH}")
