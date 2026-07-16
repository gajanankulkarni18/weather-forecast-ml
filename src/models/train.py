"""
train.py
========
WHAT: Trains a baseline RandomForestRegressor to predict tomorrow's max
      temperature, evaluates it on a held-out time-based split, and logs
      everything (params, metrics, the model artifact, feature importances)
      to MLflow.
WHY RANDOM FOREST AS THE BASELINE: It is the "boring, reliable" choice --
      no scaling required, robust to outliers, gives free feature
      importances, and trains in seconds on a laptop CPU. A Staff
      Engineer always ships the simplest model that clears the bar
      *first*, then justifies any added complexity (see fine_tune.py)
      with a measured improvement -- never complexity for its own sake.
WHY A TIME-BASED SPLIT (not random shuffle): This is a forecasting
      problem. Randomly shuffling rows would let the model "see the
      future" during training (leakage) and wildly overstate accuracy.
      We instead train on the first 80% of days and test on the last 20%,
      which mirrors how the model will actually be used in production.
WHY MLFLOW: Every training run becomes a reproducible, comparable
      experiment -- who trained what, with which data, achieving which
      metrics, and where the model artifact lives. This is the backbone
      of the "model registry" pattern used at any serious ML org.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.features.build_features import FEATURE_COLS, TARGET_COL, build_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw_weather.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "baseline_model.joblib"
MLFLOW_TRACKING_URI = f"file:{ROOT / 'mlruns'}"
EXPERIMENT_NAME = "weather-max-temp-forecast"


def time_based_split(df: pd.DataFrame, test_frac: float = 0.2):
    split_idx = int(len(df) * (1 - test_frac))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "mae": mean_absolute_error(y_test, preds),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "r2": r2_score(y_test, preds),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run "
            "`python -m src.data.fetch_data` or "
            "`python -m src.data.generate_synthetic` first."
        )

    raw_df = pd.read_csv(DATA_PATH)
    feat_df = build_features(raw_df)
    train_df, test_df = time_based_split(feat_df)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    params = dict(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="baseline_random_forest") as run:
        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)

        metrics = evaluate(model, X_test, y_test)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_param("n_train_rows", len(X_train))
        mlflow.log_param("n_test_rows", len(X_test))

        importances = pd.Series(model.feature_importances_, index=FEATURE_COLS)
        importances.sort_values(ascending=False).to_csv(ROOT / "models" / "feature_importances.csv")
        mlflow.log_artifact(str(ROOT / "models" / "feature_importances.csv"))

        mlflow.sklearn.log_model(model, artifact_path="model")

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)

        print(f"Run ID: {run.info.run_id}")
        print(f"Metrics: {metrics}")
        print(f"Model saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
