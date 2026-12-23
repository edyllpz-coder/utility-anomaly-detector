from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import build_features

st.set_page_config(page_title="Utility Anomaly Detector", layout="wide")
st.title("Utility Anomaly Detector — Water & Energy")
st.caption("Leak and spike detection using Isolation Forest vs. Z-score baseline.")

DATA_PATH = Path("data/utility_consumption.csv")
MODEL_PATH = Path("models/isolation_forest.pkl")

if not DATA_PATH.exists():
    st.error("data/utility_consumption.csv not found. Please run src/generate_data.py first.")
    st.stop()

df_raw = pd.read_csv(DATA_PATH)
uploaded = st.sidebar.file_uploader("Upload custom CSV (optional)", type=["csv"])
if uploaded is not None:
    df_raw = pd.read_csv(uploaded)

metric_choice = st.sidebar.selectbox(
    "Metric to inspect",
    options=["water_lph", "energy_kwh"],
    format_func=lambda x: "Water (L/h)" if x == "water_lph" else "Energy (kWh)",
)
contamination = st.sidebar.slider("Sensitivity / Contamination", 0.005, 0.10, 0.025, 0.005)
use_saved_model = st.sidebar.checkbox("Use saved model (models/isolation_forest.pkl)", value=True)

feat_df = build_features(df_raw)
feature_cols = [
    "water_lph",
    "energy_kwh",
    "hour",
    "day_of_week",
    "is_weekend",
    "water_lph_roll_mean_24h",
    "water_lph_zscore_24h",
    "water_lph_diff_1h",
    "energy_kwh_roll_mean_24h",
    "energy_kwh_zscore_24h",
    "energy_kwh_diff_1h",
]

missing_cols = [c for c in feature_cols if c not in feat_df.columns]
if missing_cols:
    st.error(f"Missing required columns in CSV: {missing_cols}")
    st.stop()

if use_saved_model and MODEL_PATH.exists() and np.isclose(contamination, 0.025):
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    model_features = bundle.get("features", feature_cols)
    preds = model.predict(feat_df[model_features])
else:
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
    preds = model.fit_predict(feat_df[feature_cols])

feat_df["is_pred_anomaly"] = (preds == -1).astype(int)

anomalies = feat_df[feat_df["is_pred_anomaly"] == 1]
c1, c2, c3 = st.columns(3)
c1.metric("Records analyzed", f"{len(feat_df):,}")
c2.metric("Detected alerts", f"{len(anomalies):,}")
c3.metric("% Anomalies", f"{feat_df['is_pred_anomaly'].mean() * 100:.2f}%")

if metric_choice == "water_lph":
    excess_water = (anomalies["water_lph"] - anomalies["water_lph_roll_mean_24h"]).clip(lower=0).sum()
    st.info(f"Estimated excess over 24h rolling mean: **{excess_water:,.0f} L** across flagged alerts.")
else:
    excess_energy = (anomalies["energy_kwh"] - anomalies["energy_kwh_roll_mean_24h"]).clip(lower=0).sum()
    st.info(f"Estimated excess over 24h rolling mean: **{excess_energy:,.1f} kWh** across flagged alerts.")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=feat_df["timestamp"],
        y=feat_df[metric_choice],
        mode="lines",
        name="Consumption",
        line=dict(color="#1f77b4", width=1.5),
    )
)
fig.add_trace(
    go.Scatter(
        x=anomalies["timestamp"],
        y=anomalies[metric_choice],
        mode="markers",
        name="Detected anomaly",
        marker=dict(color="#d62728", size=7),
    )
)
fig.update_layout(height=450, xaxis_title="Timestamp", yaxis_title=metric_choice, hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Latest detected alerts")
cols_show = ["timestamp", "water_lph", "energy_kwh", "water_lph_zscore_24h", "energy_kwh_zscore_24h"]
if "anomaly_type" in feat_df.columns:
    cols_show.append("anomaly_type")
st.dataframe(anomalies[cols_show].tail(25), use_container_width=True)