# Utility Anomaly Detector

Detector end-to-end de anomalías en consumo horario de agua (L/h) y energía (kWh) orientado a identificar fugas nocturnas y picos por fallo de equipos.

## Resultados (180 días, 4.320 registros, 99 anomalías reales)
| Modelo | Precision | Recall | F1-score | Alertas |
|---|---:|---:|---:|---:|
| Baseline (Z-score > 3) | 1.000 | 0.354 | 0.522 | 35 |
| Isolation Forest (contamination=0.025) | 0.648 | 0.707 | 0.676 | 108 |

## Estructura
- `src/generate_data.py`: generación sintética con fugas sostenidas, picos de energía y picos combinados.
- `src/features.py`: variables temporales, medias/desviaciones móviles 24h, z-score y diferencias horarias.
- `src/train.py`: evaluación comparativa y guardado del modelo en `models/isolation_forest.pkl`.
- `app.py`: dashboard interactivo en Streamlit + Plotly.

## Ejecución en local
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
streamlit run app.py