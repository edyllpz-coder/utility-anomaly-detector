import numpy as np
import pandas as pd


def generate_utility_data(days: int = 180, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start="2026-01-01", periods=days * 24, freq="h")

    hour = timestamps.hour.values
    day_of_week = timestamps.dayofweek.values
    is_weekend = (day_of_week >= 5).astype(int)

    # Patrón diario realista para un edificio/hotel (más consumo de 8h a 22h)
    daily_profile = (
        0.35
        + 0.45 * np.exp(-0.5 * ((hour - 10) / 2.5) ** 2)
        + 0.60 * np.exp(-0.5 * ((hour - 20) / 3.0) ** 2)
    )
    weekend_factor = np.where(is_weekend == 1, 1.15, 1.0)

    # Consumo base (agua en litros/h, energía en kWh)
    water_lph = 120 * daily_profile * weekend_factor + rng.normal(0, 8, len(timestamps))
    energy_kwh = 18 * daily_profile * weekend_factor + rng.normal(0, 1.2, len(timestamps))

    water_lph = np.clip(water_lph, 5, None)
    energy_kwh = np.clip(energy_kwh, 1, None)

    is_anomaly = np.zeros(len(timestamps), dtype=int)
    anomaly_type = np.full(len(timestamps), "normal", dtype=object)

    n = len(timestamps)

    # 1. Fugas nocturnas sostenidas de agua (6 bloques de 6 a 14 horas)
    for _ in range(6):
        start = rng.integers(24, n - 48)
        duration = rng.integers(6, 15)
        water_lph[start : start + duration] += rng.uniform(90, 160)
        is_anomaly[start : start + duration] = 1
        anomaly_type[start : start + duration] = "water_leak"

    # 2. Picos bruscos de energía por fallo de equipo (25 eventos puntuales)
    energy_spikes = rng.choice(np.arange(24, n - 24), size=25, replace=False)
    energy_kwh[energy_spikes] += rng.uniform(18, 35, size=25)
    is_anomaly[energy_spikes] = 1
    anomaly_type[energy_spikes] = "energy_spike"

    # 3. Picos simultáneos de agua y energía (10 eventos)
    both_spikes = rng.choice(np.arange(24, n - 24), size=10, replace=False)
    water_lph[both_spikes] += rng.uniform(130, 220, size=10)
    energy_kwh[both_spikes] += rng.uniform(15, 28, size=10)
    is_anomaly[both_spikes] = 1
    anomaly_type[both_spikes] = "combined_spike"

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "water_lph": np.round(water_lph, 2),
            "energy_kwh": np.round(energy_kwh, 2),
            "is_anomaly": is_anomaly,
            "anomaly_type": anomaly_type,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_utility_data()
    output_path = "data/utility_consumption.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset guardado en {output_path} | Filas: {len(df)} | Anomalías: {df['is_anomaly'].sum()} ({df['is_anomaly'].mean()*100:.2f}%)")