"""Tests for the prediction model: it must learn a real signal and round-trip."""

import numpy as np
import pandas as pd

from src.models.train import train, FEATURES, TARGET
from src.models.predict import predict_points


def _synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    prev = rng.uniform(10, 100, n)
    form3 = prev + rng.normal(0, 5, n)
    df = pd.DataFrame({
        "date": dates,
        "career_matches": rng.integers(1, 50, n),
        "prev_avg_pts": prev,
        "prev_avg_runs": rng.uniform(0, 50, n),
        "prev_avg_wkts": rng.uniform(0, 3, n),
        "form_3": form3,
        "form_5": prev + rng.normal(0, 5, n),
        "venue_avg_pts": prev + rng.normal(0, 10, n),
        "opp_avg_pts": prev + rng.normal(0, 10, n),
        "role": rng.choice(["Batter", "Bowler", "AllRounder", "Wicketkeeper"], n),
    })
    # target is a learnable function of features + noise
    df[TARGET] = 0.8 * df["prev_avg_pts"] + 0.4 * df["form_3"] + rng.normal(0, 8, n)
    return df


def test_model_beats_global_mean_baseline():
    _pipe, m = train(_synthetic(), save=True)   # save=True also exercises persistence
    assert m["model_mae"] < m["baseline_mae_global_mean"]   # learned something real
    assert m["model_rank_corr"] > 0.5                       # ranks players sensibly


def test_predict_roundtrip():
    df = _synthetic(n=100, seed=1)
    preds = predict_points(df)            # loads the saved model
    assert len(preds) == len(df)
    assert np.isfinite(preds).all()
