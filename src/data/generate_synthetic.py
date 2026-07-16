"""
generate_synthetic.py
======================
WHAT: Generates a realistic, seeded synthetic daily-weather dataset with
      the exact same schema as fetch_data.py's real Open-Meteo output.
WHY THIS EXISTS (important design decision): A Staff Engineer never lets
      a pipeline hard-depend on a flaky external network call — especially
      not inside CI, inside a locked-down sandbox, or on a laptop that's
      currently offline. This script is the deterministic fallback so:
        - `make train` always works, everywhere, with zero setup.
        - Unit tests never hit the network (fast + reliable + free).
      In `fetch_data.py`'s docstring we already call this out as the
      designed fallback path: `fetch_data.py || generate_synthetic.py`.
SIGNIFICANCE: Same schema in -> same feature engineering code works on
      both real and synthetic data. This is what "swap the data source
      without touching downstream code" looks like in practice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_PATH = DATA_DIR / "raw_weather.csv"

SEED = 42


def generate(n_days: int = 365 * 3, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")

    day_of_year = dates.dayofyear.values
    # Seasonal signal: a smooth sinusoid peaking in summer, plus noise.
    seasonal = 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365.25)
    base_temp_max = 25 + seasonal + rng.normal(0, 2.5, n_days)
    base_temp_min = base_temp_max - rng.uniform(5, 10, n_days)

    precipitation = np.clip(
        rng.gamma(shape=0.6, scale=4.0, size=n_days) * (seasonal < 5).astype(float) * 1.5
        + rng.gamma(shape=0.3, scale=1.5, size=n_days),
        0,
        None,
    )
    windspeed = np.clip(rng.normal(12, 5, n_days), 0, None)
    humidity = np.clip(60 + 20 * np.sin(2 * np.pi * (day_of_year - 150) / 365.25)
                        + rng.normal(0, 8, n_days), 10, 100)

    df = pd.DataFrame(
        {
            "time": dates.strftime("%Y-%m-%d"),
            "temperature_2m_max": base_temp_max.round(1),
            "temperature_2m_min": base_temp_min.round(1),
            "precipitation_sum": precipitation.round(1),
            "windspeed_10m_max": windspeed.round(1),
            "relative_humidity_2m_mean": humidity.round(1),
            "latitude": 18.5204,
            "longitude": 73.8567,
        }
    )
    return df


def main() -> None:
    df = generate()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    print(f"Saved {len(df)} synthetic rows -> {RAW_PATH}")


if __name__ == "__main__":
    main()
