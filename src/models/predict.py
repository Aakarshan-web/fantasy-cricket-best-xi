"""Load the persisted model and predict expected fantasy points."""

from __future__ import annotations

import joblib
import pandas as pd

from src.models.train import MODEL_PATH, FEATURES


def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"]


def predict_points(features: pd.DataFrame, model=None):
    """Return predicted fantasy points for a feature DataFrame (M3 schema)."""
    model = model or load_model()
    X = features[FEATURES].copy()
    X["role"] = X["role"].fillna("Unknown")
    return model.predict(X)
