import pandas as pd

from src.preprocessing import chronological_split, prepare_frame


def test_duplicates_and_impossible_power_are_removed():
    frame = pd.DataFrame(
        {
            "timestamp": ["2024-06-01 12:00", "2024-06-01 12:00", "2024-06-01 12:15"],
            "power_generation": [0.4, 0.9, 80],
            "irradiance": [800, 800, 850],
        }
    )
    clean, notes = prepare_frame(frame)
    assert notes["duplicate_timestamps_removed"] == 1
    assert clean["power_generation"].isna().sum() == 1
    assert clean["timestamp"].is_monotonic_increasing


def test_split_is_chronological():
    frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=100, freq="15min"), "power_generation": 1})
    clean, _ = prepare_frame(frame)
    train, validation, test = chronological_split(clean)
    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()
