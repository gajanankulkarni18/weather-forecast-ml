"""
test_api.py
===========
WHY: Confirms the API contract -- correct status codes, correct response
shape, and clean validation errors for bad input -- without needing a
real deployed server (FastAPI's TestClient runs the app in-process).
NOTE: These tests assume a model has already been trained locally
(`python -m src.models.train`). In CI, the workflow trains a model on
synthetic data first (see .github/workflows/ci-cd.yaml) before running
the full test suite.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.serving.app import app

client = TestClient(app)


def test_health_always_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "alive"


def test_predict_rejects_missing_fields():
    resp = client.post("/predict", json={"temperature_2m_max": 30.0})
    assert resp.status_code == 422  # Pydantic validation error, not a 500


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "models" / "baseline_model.joblib").exists(),
    reason="No trained model present locally -- run `python -m src.models.train` first.",
)
def test_predict_returns_prediction_when_model_exists():
    payload = {
        "time": "2026-07-15",
        "temperature_2m_max": 32.0,
        "temperature_2m_min": 22.0,
        "precipitation_sum": 0.0,
        "windspeed_10m_max": 14.0,
        "relative_humidity_2m_mean": 68.0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "predicted_max_temp_tomorrow_c" in body
    assert isinstance(body["predicted_max_temp_tomorrow_c"], float)
