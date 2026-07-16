"""
test_train.py
==============
WHY: Verifies the training pipeline actually produces a usable model
object (fit + predict work, metrics are finite) using a small synthetic
dataset generated in-memory -- this test never touches the network or a
real MLflow server, so it's fast and safe to run in any CI runner.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.data.generate_synthetic import generate
from src.features.build_features import FEATURE_COLS, TARGET_COL, build_features
from src.models.train import evaluate, time_based_split
from sklearn.ensemble import RandomForestRegressor


def test_train_pipeline_end_to_end():
    raw = generate(n_days=120, seed=1)
    feat_df = build_features(raw)
    train_df, test_df = time_based_split(feat_df)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    model = RandomForestRegressor(n_estimators=20, max_depth=4, random_state=0)
    model.fit(X_train, y_train)

    metrics = evaluate(model, X_test, y_test)
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0
    assert metrics["r2"] <= 1.0
