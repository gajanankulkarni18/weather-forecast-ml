"""
app.py (serving)
=================
WHAT: A FastAPI service exposing the trained model for real-time
      inference, plus the operational endpoints Kubernetes needs to run
      it safely in production.
WHY FASTAPI: Async-native, validates requests against a typed schema
      automatically (Pydantic) so malformed input gets a clean 422
      instead of crashing the process, and generates interactive OpenAPI
      docs at /docs for free -- huge for a "playground" style repo where
      strangers will be exploring the API.
WHY /health vs /ready (two separate probes): This is a real Kubernetes
      pattern, not over-engineering:
        - /health (liveness)  -> "is the process alive at all?"
                                   If this fails repeatedly, k8s KILLS
                                   and restarts the pod.
        - /ready  (readiness) -> "is the process ready to serve traffic
                                   right now?" (e.g. has the model been
                                   loaded into memory yet?) If this fails,
                                   k8s stops ROUTING traffic to the pod
                                   but does NOT restart it -- it gives it
                                   time to finish starting up.
WHY /metrics: prometheus-fastapi-instrumentator auto-exposes request
      count, latency histograms, and in-flight requests in the Prometheus
      text format, so this service is scrape-ready for any Prometheus/
      Grafana stack with zero extra code (see docker-compose.yml).
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.models.predict import load_model, predict_one  # noqa: E402

app = FastAPI(
    title="Weather Forecast ML API",
    description="Predicts tomorrow's max temperature (°C) from today's weather.",
    version="1.0.0",
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics")

_model_cache = {"loaded": False}


class WeatherInput(BaseModel):
    time: str = Field(..., examples=["2026-07-15"], description="Today's date, ISO format")
    temperature_2m_max: float = Field(..., examples=[32.4], description="Today's max temp (°C)")
    temperature_2m_min: float = Field(..., examples=[22.1], description="Today's min temp (°C)")
    precipitation_sum: float = Field(..., examples=[0.0], description="Today's total precipitation (mm)")
    windspeed_10m_max: float = Field(..., examples=[14.2], description="Today's max windspeed (km/h)")
    relative_humidity_2m_mean: float = Field(..., examples=[68.0], description="Today's mean humidity (%)")


class PredictionOutput(BaseModel):
    predicted_max_temp_tomorrow_c: float
    model_used: str


@app.on_event("startup")
def warm_up_model() -> None:
    """Loads the model into memory once at startup (not per-request) --
    this is why /ready exists separately from /health: until this runs,
    the process is alive but not yet able to serve real predictions."""
    try:
        load_model()
        _model_cache["loaded"] = True
    except FileNotFoundError:
        # Deliberately don't crash the process -- lets /health stay green
        # while /ready correctly reports "not ready" until a model exists.
        _model_cache["loaded"] = False


@app.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "alive"}


@app.get("/ready", tags=["ops"])
def ready() -> dict:
    if not _model_cache["loaded"]:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionOutput, tags=["inference"])
def predict(payload: WeatherInput) -> PredictionOutput:
    if not _model_cache["loaded"]:
        raise HTTPException(status_code=503, detail="Model not loaded yet, try again shortly")
    try:
        result = predict_one(payload.model_dump())
    except Exception as exc:  # defensive: never leak a raw 500 traceback to callers
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc
    return PredictionOutput(**result)


@app.get("/", tags=["ops"])
def root() -> dict:
    return {
        "service": "weather-forecast-ml",
        "docs": "/docs",
        "health": "/health",
        "ready": "/ready",
        "metrics": "/metrics",
    }
