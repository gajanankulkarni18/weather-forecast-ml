"""
test_features.py
=================
WHY THESE TESTS EXIST: build_features.py is pure functions with no I/O,
so these tests run in milliseconds with no network/model dependency --
exactly the kind of fast, deterministic unit test that should run on
every single commit in CI (see .github/workflows/ci-cd.yaml).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.features.build_features import FEATURE_COLS, TARGET_COL, build_features


def _make_raw_df(n=10) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "time": dates.strftime("%Y-%m-%d"),
            "temperature_2m_max": [25 + i for i in range(n)],
            "temperature_2m_min": [15 + i for i in range(n)],
            "precipitation_sum": [0.0] * n,
            "windspeed_10m_max": [10.0] * n,
            "relative_humidity_2m_mean": [60.0] * n,
        }
    )


def test_build_features_has_expected_columns():
    raw = _make_raw_df()
    out = build_features(raw)
    for col in FEATURE_COLS + [TARGET_COL]:
        assert col in out.columns


def test_build_features_drops_last_row_no_target():
    raw = _make_raw_df(n=5)
    out = build_features(raw)
    # last row has no "tomorrow" -> must be dropped
    assert len(out) == 4


def test_target_is_shifted_temperature():
    raw = _make_raw_df(n=5)
    out = build_features(raw)
    # target for day 0 should equal temperature_2m_max of day 1
    assert out.loc[0, TARGET_COL] == raw.loc[1, "temperature_2m_max"]


def test_cyclical_encoding_bounded():
    raw = _make_raw_df(n=5)
    out = build_features(raw)
    assert out["day_of_year_sin"].between(-1, 1).all()
    assert out["day_of_year_cos"].between(-1, 1).all()
