import pandas as pd

from src.feature_engineering import build_supervised, feature_columns
from src.forecasting import train_models
from src.preprocessing import chronological_split, prepare_frame


def _series():
    timestamps = pd.date_range("2024-06-01", periods=400, freq="15min")
    power = []
    for stamp in timestamps:
        power.append(0.8 if 8 <= stamp.hour <= 16 else 0.0)
    frame = pd.DataFrame({"timestamp": timestamps, "power_generation": power, "irradiance": [p * 1000 for p in power]})
    clean, _ = prepare_frame(frame)
    return build_supervised(clean)


def test_features_use_the_previous_interval_not_the_target():
    supervised = _series()
    assert supervised.loc[10, "power_previous"] == supervised.loc[10, "power_generation"]
    assert supervised.loc[10, "target_power"] == supervised.loc[11, "power_generation"]
    assert "target_irradiance" not in feature_columns(supervised)


def test_selected_model_is_scored_on_a_later_block():
    supervised = _series()
    train, validation, test = chronological_split(supervised)
    columns = feature_columns(supervised)
    for frame in (train, validation, test):
        for column in columns:
            frame[column] = frame[column].fillna(0)
    result = train_models(train, validation, test, columns)
    assert result.validation["mae"] >= 0
    assert train["target_timestamp"].max() < test["target_timestamp"].min()
