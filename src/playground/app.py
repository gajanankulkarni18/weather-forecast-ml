"""
app.py (playground)
====================
WHAT: A Streamlit app so that anyone who clones this repo -- no Python
      experience required -- can move sliders, click a button, and see
      the model predict tomorrow's temperature, along with a chart of
      what the model thinks matters most (feature importances) and a
      historical view of the training data.
WHY STREAMLIT (not a hand-rolled HTML/JS frontend): It turns a plain
      Python script into a shareable web UI with ~zero frontend code,
      which matches "playground whoever access this repo" from the brief
      -- the whole point is a zero-friction demo, not a polished consumer
      product. For high-concurrency production traffic you'd use the
      FastAPI service directly instead (that's what it's for).
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.models.predict import predict_one  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw_weather.csv"
IMPORTANCE_PATH = ROOT / "models" / "feature_importances.csv"

st.set_page_config(page_title="Weather Forecast ML Playground", page_icon="🌦️", layout="wide")
st.title("🌦️ Weather Forecast ML — Playground")
st.caption(
    "Predicts **tomorrow's max temperature** from today's weather, using an "
    "open-source scikit-learn / XGBoost model trained end-to-end in this repo."
)

col_input, col_output = st.columns([1, 1.4])

with col_input:
    st.subheader("Today's weather")
    input_date = st.date_input("Date", value=date.today())
    temp_max = st.slider("Max temperature (°C)", -10.0, 50.0, 32.0, 0.1)
    temp_min = st.slider("Min temperature (°C)", -20.0, 40.0, 22.0, 0.1)
    precip = st.slider("Precipitation (mm)", 0.0, 100.0, 0.0, 0.5)
    wind = st.slider("Max windspeed (km/h)", 0.0, 100.0, 14.0, 0.5)
    humidity = st.slider("Mean humidity (%)", 0.0, 100.0, 68.0, 1.0)

    predict_clicked = st.button("🔮 Predict tomorrow's max temperature", type="primary")

with col_output:
    st.subheader("Prediction")
    if predict_clicked:
        payload = {
            "time": input_date.isoformat(),
            "temperature_2m_max": temp_max,
            "temperature_2m_min": temp_min,
            "precipitation_sum": precip,
            "windspeed_10m_max": wind,
            "relative_humidity_2m_mean": humidity,
        }
        try:
            result = predict_one(payload)
            st.metric(
                label="Predicted max temp tomorrow",
                value=f"{result['predicted_max_temp_tomorrow_c']} °C",
            )
            st.caption(f"Model used: `{result['model_used']}`")
        except FileNotFoundError as exc:
            st.error(str(exc))
    else:
        st.info("Adjust the sliders and click predict.")

    if IMPORTANCE_PATH.exists():
        st.subheader("What the model thinks matters most")
        importances = pd.read_csv(IMPORTANCE_PATH)
        importances.columns = ["feature", "importance"]
        fig = px.bar(importances.sort_values("importance"), x="importance", y="feature",
                      orientation="h", title="Feature importance (baseline model)")
        st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Historical training data")
if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    fig2 = px.line(df, x="time", y=["temperature_2m_max", "temperature_2m_min"],
                    title="Historical daily temperature range")
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.warning(
        "No training data found yet. Run `python -m src.data.fetch_data` "
        "or `python -m src.data.generate_synthetic`."
    )
