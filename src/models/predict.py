"""
predict.py
==========
WHAT: A thin, shared wrapper around "load model -> build features -> predict"
      so the exact same code path is used by the API, the playground, and
      the tests. This is the single source of truth for inference logic.
WHY IT MATTERS: If the API reconstructed features differently than
      training did, you'd get silent "training/serving skew" -- the #1
      cause of "the model works locally but is wrong in prod" bugs.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.features.build_features import FEATURE_COLS, add_calendar_features, add_derived_features

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
PRODUCTION_MODEL_PATH = MODEL_DIR / "production_model.joblib"
BASELINE_MODEL_PATH = MODEL_DIR / "baseline_model.joblib"


def load_model():
    """Prefer the fine-tuned/promoted production model; fall back to the
    baseline if fine-tuning hasn't been run yet (keeps the API usable
    right after step 2 of the quickstart, without requiring step 3)."""
    path = PRODUCTION_MODEL_PATH if PRODUCTION_MODEL_PATH.exists() else BASELINE_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            "No trained model found. Run `python -m src.models.train` first."
        )
    return joblib.load(path), path.name


def features_from_single_day(payload: dict) -> pd.DataFrame:
    """Builds a single-row feature frame from a raw API request payload.

    `rolling_temp_max_7d` normally needs 7 days of history; for a single
    live request we approximate it with today's max temp (documented
    trade-off -- a real production system would look up the last 7 days
    from a feature store instead of asking the caller to supply them).
    """
    row = pd.DataFrame([payload])
    row = add_calendar_features(row)
    row = add_derived_features(row)
    row["rolling_temp_max_7d"] = row["temperature_2m_max"]
    return row[FEATURE_COLS]


def predict_one(payload: dict) -> dict:
    model, model_name = load_model()
    X = features_from_single_day(payload)
    pred = float(model.predict(X)[0])
    return {"predicted_max_temp_tomorrow_c": round(pred, 2), "model_used": model_name}
