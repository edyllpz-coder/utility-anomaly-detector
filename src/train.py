from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

from features import build_features


def train_and_evaluate(
    data_path: str = "data/utility_consumption.csv",
    model_path: str = "models/isolation_forest.pkl",
    contamination: float = 0.025,
) -> None:
    df = pd.read_csv(data_path)
    feat_df = build_features(df)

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

    y_true = feat_df["is_anomaly"].astype(int)

    # 1. Baseline estadístico: |z_score_24h| > 3 en agua o energía
    y_baseline = (
        (feat_df["water_lph_zscore_24h"].abs() > 3.0)
        | (feat_df["energy_kwh_zscore_24h"].abs() > 3.0)
    ).astype(int)

    # 2. Modelo ML: Isolation Forest
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    preds_raw = model.fit_predict(feat_df[feature_cols])
    y_iso = (preds_raw == -1).astype(int)

    def metrics(name: str, y_pred: pd.Series) -> dict:
        return {
            "model": name,
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
            "recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
            "f1": round(f1_score(y_true, y_pred, zero_division=0), 3),
            "alerts": int(y_pred.sum()),
        }

    results = pd.DataFrame([
        metrics("Baseline (Z-score > 3)", y_baseline),
        metrics(f"IsolationForest (cont={contamination})", y_iso),
    ])

    print("\n=== Comparativa de modelos ===")
    print(results.to_string(index=False))

    print("\n=== Matriz de confusión (Isolation Forest) ===")
    print(confusion_matrix(y_true, y_iso))

    print("\n=== Reporte detallado (Isolation Forest) ===")
    print(classification_report(y_true, y_iso, digits=3, zero_division=0))

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_cols}, model_path)
    print(f"Modelo guardado en {model_path}")


if __name__ == "__main__":
    train_and_evaluate()