# Utility Anomaly Detector

End-to-end anomaly detector for hourly water (`L/h`) and energy (`kWh`) consumption, built to identify overnight leaks and equipment failure spikes.

**Live Demo:** [utility-anomaly-detector.streamlit.app](https://utility-anomaly-detector.streamlit.app)

## Results (180 days, 4,320 records, 99 labeled anomalies)

| Model | Precision | Recall | F1-score | Alerts |
|---|---:|---:|---:|---:|
| Baseline (Z-score > 3) | 1.000 | 0.354 | 0.522 | 35 |
| Isolation Forest (`contamination=0.025`) | 0.648 | 0.707 | 0.676 | 108 |

*Why Isolation Forest?* In leak detection, missing an active leak (false negative) is usually more costly than checking an extra alert. Moving from the Z-score baseline to Isolation Forest doubled recall (0.354 → 0.707) and improved F1-score (0.522 → 0.676).

## Project Structure

- `src/generate_data.py`: synthetic dataset generator with sustained water leaks, energy spikes, and combined spikes.
- `src/features.py`: time-based features, 24h rolling mean/std, z-scores, and 1h deltas.
- `src/train.py`: baseline vs. Isolation Forest evaluation and model export (`models/isolation_forest.pkl`).
- `app.py`: interactive Streamlit + Plotly dashboard with CSV upload and excess consumption estimates.

## Run Locally

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
streamlit run app.py