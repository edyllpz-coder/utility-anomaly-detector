from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import build_features

st.set_page_config(page_title="Utility Anomaly Detector", layout="wide")
st.title("Utility Anomaly Detector — Agua y Energía")
st.caption("Detección de fugas y picos anómalos con Isolation Forest + comparativa frente a Z-score.")

DATA_PATH = Path("data/utility_consumption.csv")
MODEL_PATH = Path("models/isolation_forest.pkl")

if not DATA_PATH.exists():
    st.error("No se encontró data/utility_consumption.csv. Ejecuta antes src/generate_data.py.")
    st.stop()

df_raw = pd.read_csv(DATA_PATH)
uploaded = st.sidebar.file_uploader("Subir CSV propio (opcional)", type=["csv"])
if uploaded is not None:
    df_raw = pd.read_csv(uploaded)

metric_choice = st.sidebar.selectbox(
    "Variable a inspeccionar",
    options=["water_lph", "energy_kwh"],
    format_func=lambda x: "Agua (L/h)" if x == "water_lph" else "Energía (kWh)",
)
contamination = st.sidebar.slider("Sensibilidad / Contamination", 0.005, 0.10, 0.025, 0.005)
use_saved_model = st.sidebar.checkbox("Usar modelo guardado (models/isolation_forest.pkl)", value=True)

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
    st.error(f"Faltan columnas requeridas en el CSV: {missing_cols}")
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
c1.metric("Registros analizados", f"{len(feat_df):,}")
c2.metric("Alertas detectadas", f"{len(anomalies):,}")
c3.metric("% Anomalías", f"{feat_df['is_pred_anomaly'].mean() * 100:.2f}%")

if metric_choice == "water_lph":
    excess_water = (anomalies["water_lph"] - anomalies["water_lph_roll_mean_24h"]).clip(lower=0).sum()
    st.info(f"Exceso estimado sobre media móvil 24h: **{excess_water:,.0f} L** acumulados en alertas.")
else:
    excess_energy = (anomalies["energy_kwh"] - anomalies["energy_kwh_roll_mean_24h"]).clip(lower=0).sum()
    st.info(f"Exceso estimado sobre media móvil 24h: **{excess_energy:,.1f} kWh** acumulados en alertas.")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=feat_df["timestamp"],
        y=feat_df[metric_choice],
        mode="lines",
        name="Consumo",
        line=dict(color="#1f77b4", width=1.5),
    )
)
fig.add_trace(
    go.Scatter(
        x=anomalies["timestamp"],
        y=anomalies[metric_choice],
        mode="markers",
        name="Anomalía detectada",
        marker=dict(color="#d62728", size=7),
    )
)
fig.update_layout(height=450, xaxis_title="Fecha/Hora", yaxis_title=metric_choice, hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Últimas alertas detectadas")
cols_show = ["timestamp", "water_lph", "energy_kwh", "water_lph_zscore_24h", "energy_kwh_zscore_24h"]
if "anomaly_type" in feat_df.columns:
    cols_show.append("anomaly_type")
st.dataframe(anomalies[cols_show].tail(25), use_container_width=True)