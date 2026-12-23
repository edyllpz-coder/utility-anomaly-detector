import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values("timestamp").reset_index(drop=True)

    # Variables temporales
    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    # Ventanas móviles y desviación (z-score) para agua y energía
    for col in ["water_lph", "energy_kwh"]:
        roll_mean = data[col].rolling(window=24, min_periods=1).mean()
        roll_std = data[col].rolling(window=24, min_periods=1).std().replace(0, 1e-6)

        data[f"{col}_roll_mean_24h"] = roll_mean
        data[f"{col}_roll_std_24h"] = roll_std
        data[f"{col}_zscore_24h"] = (data[col] - roll_mean) / roll_std
        data[f"{col}_diff_1h"] = data[col].diff().fillna(0.0)

    return data