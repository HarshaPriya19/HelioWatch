"""Clean one PV time series. No invented sensors."""

from __future__ import annotations

import pandas as pd

# Values outside these ranges are treated as broken readings, not as weather.
PHYSICAL_LIMITS = {
    "power_generation": (-0.2, 5.0),  # kW, for a ~1 kW array after unit check
    "irradiance": (-15.0, 1600.0),
    "ambient_temperature": (-40.0, 60.0),
    "module_temperature": (-40.0, 95.0),
    "module_temperature_2": (-40.0, 95.0),
    "module_temperature_3": (-40.0, 95.0),
    "inverter_temperature": (-40.0, 100.0),
    "dc_voltage": (-20.0, 800.0),
    "dc_current": (-2.0, 40.0),
    "dc_power": (-0.5, 8.0),
    "ac_voltage": (0.0, 400.0),
}

NIGHT_IRRADIANCE = 20.0  # W/m^2
NIGHT_POWER = 0.03  # kW


def prepare_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Sort, drop duplicate times, reject impossible values, mark night."""
    if "timestamp" not in frame.columns or "power_generation" not in frame.columns:
        raise ValueError("timestamp and power_generation are required.")

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"])
    data = data.sort_values("timestamp")
    before = len(data)
    data = data.drop_duplicates("timestamp", keep="first")
    duplicate_rows = before - len(data)

    notes = {"duplicate_timestamps_removed": int(duplicate_rows), "invalid_readings": {}}
    data = _normalize_power_units(data, notes)
    data = _resample_if_fast(data, notes)

    for column, (low, high) in PHYSICAL_LIMITS.items():
        if column not in data.columns:
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        # Small negative irradiance or power at night is sensor offset, not a fault.
        if column == "irradiance":
            values = values.mask((values < 0) & (values >= -15), 0.0)
        if column == "power_generation":
            values = values.mask((values < 0) & (values >= -0.05), 0.0)
        invalid = (values < low) | (values > high)
        notes["invalid_readings"][column] = int(invalid.fillna(False).sum())
        data[column] = values.mask(invalid)

    numeric_cols = [c for c in data.columns if c != "timestamp" and c != "inverter_status"]
    for column in numeric_cols:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        # Fill only short holes. A long outage stays missing.
        data[column] = data[column].interpolate(limit=2, limit_area="inside")

    if "irradiance" in data.columns:
        night = data["irradiance"].fillna(0) < NIGHT_IRRADIANCE
    else:
        night = data["power_generation"].fillna(0) < NIGHT_POWER
    data["is_night"] = night & (data["power_generation"].fillna(0) < NIGHT_POWER)
    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.day_of_week
    data["month"] = data["timestamp"].dt.month
    return data.reset_index(drop=True), notes


def _resample_if_fast(data: pd.DataFrame, notes: dict) -> pd.DataFrame:
    delta = data["timestamp"].diff().median()
    if pd.isna(delta) or delta >= pd.Timedelta(minutes=5):
        notes["resampled_to"] = None
        return data
    indexed = data.set_index("timestamp").sort_index()
    numeric = indexed.select_dtypes(include="number").resample("15min").mean()
    notes["resampled_to"] = "15min"
    return numeric.dropna(how="all").reset_index()


def _normalize_power_units(data: pd.DataFrame, notes: dict) -> pd.DataFrame:
    power = pd.to_numeric(data["power_generation"], errors="coerce")
    daytime = power[power > 1]
    # A 1 kW array reported in watts sits in the hundreds, not around 1.
    if len(daytime) > 50 and float(daytime.quantile(0.95)) > 50:
        data["power_generation"] = power / 1000.0
        if "dc_power" in data.columns:
            data["dc_power"] = pd.to_numeric(data["dc_power"], errors="coerce") / 1000.0
        notes["power_unit"] = "converted_W_to_kW"
    else:
        data["power_generation"] = power
        notes["power_unit"] = "kW"
    return data


def missing_report(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in frame.columns:
        if column == "timestamp":
            continue
        missing = int(frame[column].isna().sum()) if column in frame else 0
        rows.append(
            {
                "column": column,
                "missing_rows": missing,
                "missing_percent": round(100 * missing / max(len(frame), 1), 2),
            }
        )
    return pd.DataFrame(rows)


def chronological_split(frame: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    """Split by time order. The last block is the test set."""
    n = len(frame)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    train_end = max(train_end, 1)
    val_end = min(max(val_end, train_end + 1), n - 1)
    return frame.iloc[:train_end].copy(), frame.iloc[train_end:val_end].copy(), frame.iloc[val_end:].copy()
