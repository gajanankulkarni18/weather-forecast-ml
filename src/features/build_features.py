"""
build_features.py
==================
WHAT: Turns raw daily weather rows into a supervised-learning table:
      features = today's weather + calendar signals
      target   = TOMORROW's max temperature (temperature_2m_max shifted by -1)
WHY A SEPARATE MODULE: Feature logic is the #1 source of "training/serving
      skew" bugs in real ML systems -- if training computes a feature one
      way and the API computes it another way, your model silently
      degrades in production. By putting this in one pure-function module
      with NO side effects, both `train.py` and `serving/app.py` import
      the *same* `build_features()` function, guaranteeing consistency.
SIGNIFICANCE: Every function here is a pure function (input DataFrame ->
      output DataFrame), which is what makes `tests/test_features.py`
      possible without any mocking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COL = "target_temp_max_tomorrow"

FEATURE_COLS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "windspeed_10m_max",
    "relative_humidity_2m_mean",
    "day_of_year_sin",
    "day_of_year_cos",
    "temp_range",
    "rolling_temp_max_7d",
]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode seasonality as sin/cos of day-of-year (cyclical encoding).

    WHY sin/cos instead of raw day-of-year (1-365): day 365 and day 1 are
    adjacent in reality (both winter) but numerically far apart. Cyclical
    encoding fixes this discontinuity -- a classic, cheap feature-engineering
    trick that meaningfully helps tree models find seasonal patterns.
    """
    df = df.copy()
    doy = pd.to_datetime(df["time"]).dt.dayofyear
    df["day_of_year_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["day_of_year_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Simple domain-derived features a meteorologist would sanity-check."""
    df = df.copy()
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    df["rolling_temp_max_7d"] = (
        df["temperature_2m_max"].rolling(window=7, min_periods=1).mean()
    )
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Target = next day's max temperature (this is what makes it a
    *forecasting* problem instead of a same-day regression problem)."""
    df = df.copy()
    df[TARGET_COL] = df["temperature_2m_max"].shift(-1)
    return df


def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """End-to-end feature pipeline: raw CSV rows -> model-ready table.

    Returns a DataFrame containing FEATURE_COLS + TARGET_COL, with the
    last row dropped (it has no "tomorrow" to predict) and any rows with
    NaNs dropped (defensive -- keeps training data clean).
    """
    df = raw_df.sort_values("time").reset_index(drop=True)
    df = add_calendar_features(df)
    df = add_derived_features(df)
    df = add_target(df)
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).reset_index(drop=True)
    return df[["time"] + FEATURE_COLS + [TARGET_COL]]
