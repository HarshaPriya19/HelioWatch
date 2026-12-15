"""Features for the next interval. Nothing from the future is included."""

from __future__ import annotations

import pandas as pd

SENSOR_LAGS = [
    "irradiance",
    "ambient_temperature",
    "module_temperature",
    "module_temperature_2",
    "module_temperature_3",
    "dc_voltage",
    "dc_current",
    "dc_power",
    "inverter_temperature",
    "ac_voltage",
]


def build_supervised(frame: pd.DataFrame) -> pd.DataFrame:
    """One row predicts power at the next timestamp from what is already known."""
    data = frame.sort_values("timestamp").reset_index(drop=True).copy()
    power = data["power_generation"]
    data["power_previous"] = power
    data["power_lag_2"] = power.shift(1)
    data["power_lag_4"] = power.shift(3)
    past = power.shift(1)
    data["power_roll_mean"] = past.rolling(4, min_periods=1).mean()
    data["power_roll_std"] = past.rolling(4, min_periods=2).std()

    for column in SENSOR_LAGS:
        if column in data.columns:
            data[f"{column}_previous"] = data[column]

    # The target is the next interval. Calendar fields of that interval are known ahead of time.
    data["target_power"] = power.shift(-1)
    data["target_timestamp"] = data["timestamp"].shift(-1)
    data["target_hour"] = data["target_timestamp"].dt.hour
    data["target_month"] = data["target_timestamp"].dt.month
    data["target_day_of_week"] = data["target_timestamp"].dt.day_of_week
    data["target_is_night"] = data["is_night"].shift(-1)
    for column in SENSOR_LAGS:
        if column in data.columns:
            data[f"target_{column}"] = data[column].shift(-1)
    return data.dropna(subset=["target_power", "power_previous"]).reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = [
        "target_hour",
        "target_month",
        "target_day_of_week",
        "power_previous",
        "power_lag_2",
        "power_lag_4",
        "power_roll_mean",
        "power_roll_std",
    ]
    for column in SENSOR_LAGS:
        name = f"{column}_previous"
        if name in frame.columns:
            columns.append(name)
    return columns


def fill_features(frame: pd.DataFrame, columns: list[str], medians: dict[str, float]) -> pd.DataFrame:
    filled = frame.copy()
    for column in columns:
        median = medians.get(column, 0.0)
        filled[column] = filled[column].fillna(median)
    return filled
