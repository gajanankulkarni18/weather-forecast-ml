"""
fetch_data.py
=============
WHAT: Pulls real historical daily weather data (temperature, humidity,
      windspeed, precipitation) from the Open-Meteo Archive API.
WHY OPEN-METEO: It is genuinely open source / free, requires NO API key
      (unlike OpenWeatherMap, NOAA-with-token, etc.), and is explicitly
      licensed for reuse — perfect for a public GitHub repo where anyone
      cloning it should be able to run the pipeline with zero setup.
SIGNIFICANCE: This is the "Data Layer" of the platform. It is kept 100%
      separate from feature engineering and training so that:
        1. We can swap the data source without touching downstream code.
        2. We can unit-test everything downstream using a fixed, saved
           CSV instead of depending on network availability in CI.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_PATH = DATA_DIR / "raw_weather.csv"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_city_history(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch daily weather history for one location as a tidy DataFrame.

    Using daily aggregates (not hourly) keeps the dataset small and the
    modeling problem intuitive: one row = one day = one prediction target.
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(
            [
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "windspeed_10m_max",
                "relative_humidity_2m_mean",
            ]
        ),
        "timezone": "auto",
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
    resp.raise_for_status()
    daily = resp.json()["daily"]
    df = pd.DataFrame(daily)
    df["latitude"] = latitude
    df["longitude"] = longitude
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch historical weather data.")
    parser.add_argument("--city", default="Pune", help="City label for the output file")
    parser.add_argument("--lat", type=float, default=18.5204)
    parser.add_argument("--lon", type=float, default=73.8567)
    parser.add_argument("--years", type=int, default=3, help="How many years of history")
    args = parser.parse_args()

    end = date.today() - timedelta(days=2)  # archive API lags by ~2 days
    start = end - timedelta(days=365 * args.years)

    print(f"Fetching {args.years} years of daily weather for {args.city} "
          f"({args.lat}, {args.lon})...")
    df = fetch_city_history(args.lat, args.lon, start.isoformat(), end.isoformat())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    print(f"Saved {len(df)} rows -> {RAW_PATH}")


if __name__ == "__main__":
    main()
