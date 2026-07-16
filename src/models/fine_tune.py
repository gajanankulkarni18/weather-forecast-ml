"""
fine_tune.py
============
WHAT: Runs a Bayesian hyperparameter search (Optuna) over an XGBoost
      regressor, then only "promotes" it (registers as Production in
      MLflow) if it beats the existing baseline RandomForest on held-out
      RMSE. This is the "fine-tuning" step requested in the brief.
WHY OPTUNA: Grid search wastes compute exhaustively trying bad
      combinations. Optuna uses a Bayesian sampler (TPE) that learns from
      previous trials, converging on good hyperparameters in far fewer
      iterations -- important on a laptop CPU with no GPU.
WHY XGBOOST FOR THE CHALLENGER: Gradient-boosted trees typically edge out
      Random Forest on tabular regression by fitting residuals
      iteratively rather than averaging independent trees. It's still a
      tree-based, CPU-friendly, no-GPU-needed model -- consistent with
      "simple open-source models" from the brief.
WHY THE CHAMPION/CHALLENGER GATE: In production ML systems, you never
      let a "newer" model replace the serving model just because it's
      newer -- it must *prove* it's better on the same held-out data
      first. This script encodes that as code, not tribal knowledge.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.features.build_features import FEATURE_COLS, TARGET_COL, build_features  # noqa: E402
from src.models.train import DATA_PATH, MLFLOW_TRACKING_URI, MODEL_DIR, time_based_split  # noqa: E402

CHALLENGER_MODEL_PATH = MODEL_DIR / "challenger_model.joblib"
PRODUCTION_MODEL_PATH = MODEL_DIR / "production_model.joblib"
EXPERIMENT_NAME = "weather-max-temp-forecast"
N_TRIALS = 30


def objective(trial: optuna.Trial, X_train, y_train, X_valid, y_valid) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "random_state": 42,
        "n_jobs": -1,
    }
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    rmse = float(np.sqrt(mean_squared_error(y_valid, preds)))
    return rmse


def get_baseline_rmse(X_test, y_test) -> float:
    """Loads the already-trained baseline (from train.py) and measures its
    RMSE on the same held-out set, so the comparison is apples-to-apples."""
    baseline_path = MODEL_DIR / "baseline_model.joblib"
    if not baseline_path.exists():
        raise FileNotFoundError("Run `python -m src.models.train` before fine-tuning.")
    baseline = joblib.load(baseline_path)
    preds = baseline.predict(X_test)
    return float(np.sqrt(mean_squared_error(y_test, preds)))


def main() -> None:
    raw_df = pd.read_csv(DATA_PATH)
    feat_df = build_features(raw_df)
    train_df, test_df = time_based_split(feat_df)
    # Further split training data into fit/validation for Optuna,
    # keeping test_df fully held out until the final champion/challenger check.
    fit_df, valid_df = time_based_split(train_df, test_frac=0.2)

    X_fit, y_fit = fit_df[FEATURE_COLS], fit_df[TARGET_COL]
    X_valid, y_valid = valid_df[FEATURE_COLS], valid_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    study = optuna.create_study(direction="minimize", study_name="xgb_temp_forecast")
    study.optimize(
        lambda trial: objective(trial, X_fit, y_fit, X_valid, y_valid),
        n_trials=N_TRIALS,
        show_progress_bar=False,
    )

    print(f"Best trial RMSE (validation): {study.best_value:.3f}")
    print(f"Best params: {study.best_params}")

    with mlflow.start_run(run_name="fine_tuned_xgboost_challenger") as run:
        best_model = xgb.XGBRegressor(**study.best_params, random_state=42, n_jobs=-1)
        # Refit on train+valid combined (all data before the test window)
        best_model.fit(pd.concat([X_fit, X_valid]), pd.concat([y_fit, y_valid]))

        challenger_preds = best_model.predict(X_test)
        challenger_metrics = {
            "mae": mean_absolute_error(y_test, challenger_preds),
            "rmse": float(np.sqrt(mean_squared_error(y_test, challenger_preds))),
            "r2": r2_score(y_test, challenger_preds),
        }
        mlflow.log_params(study.best_params)
        mlflow.log_metrics(challenger_metrics)
        mlflow.xgboost.log_model(best_model, artifact_path="model")

        joblib.dump(best_model, CHALLENGER_MODEL_PATH)
        print(f"Challenger metrics (held-out test): {challenger_metrics}")

        baseline_rmse = get_baseline_rmse(X_test, y_test)
        print(f"Baseline RMSE (same held-out test): {baseline_rmse:.3f}")

        if challenger_metrics["rmse"] < baseline_rmse:
            joblib.dump(best_model, PRODUCTION_MODEL_PATH)
            mlflow.set_tag("promoted_to_production", "true")
            print("✅ Challenger BEAT baseline -> promoted to production_model.joblib")
        else:
            joblib.dump(joblib.load(MODEL_DIR / "baseline_model.joblib"), PRODUCTION_MODEL_PATH)
            mlflow.set_tag("promoted_to_production", "false")
            print("❌ Challenger did NOT beat baseline -> baseline remains production model")


if __name__ == "__main__":
    main()
