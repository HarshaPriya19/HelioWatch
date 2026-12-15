"""Flag intervals where actual generation falls well below the forecast."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Multiples of the validation residual scale.
SEVERITY_FACTORS = {
    "moderate": 2.0,
    "high": 3.0,
    "critical": 4.5,
}
MIN_ABS_KW = 0.05


def fit_threshold(validation: pd.DataFrame) -> dict:
    """Scale the cutoffs from daytime validation residuals. Not a hand-picked kW gap."""
    daytime = _daytime_mask(validation)
    usable = daytime & (validation["predicted_generation"] > MIN_ABS_KW)
    residual = validation.loc[usable, "residual"].to_numpy()
    if len(residual) < 30:
        residual = validation.loc[daytime, "residual"].to_numpy()
    if len(residual) == 0:
        sigma = 0.05
    else:
        center = float(np.median(residual))
        mad = float(np.median(np.abs(residual - center)))
        sigma = max(1.4826 * mad, 0.02)
    return {
        "sigma_kw": sigma,
        "min_abs_kw": MIN_ABS_KW,
        "factors": SEVERITY_FACTORS,
        "validation_points": int(len(residual)),
    }


def classify(frame: pd.DataFrame, threshold: dict, sensitivity: float = 1.0) -> pd.DataFrame:
    """sensitivity > 1 makes alerts harder to trigger."""
    scored = frame.copy()
    sigma = float(threshold["sigma_kw"]) * float(sensitivity)
    factors = threshold["factors"]
    residual = scored["residual"]
    daytime = _daytime_mask(scored)
    near_zero = scored["predicted_generation"] <= threshold["min_abs_kw"]

    with np.errstate(divide="ignore", invalid="ignore"):
        percent = np.where(
            scored["predicted_generation"] > threshold["min_abs_kw"],
            residual / scored["predicted_generation"] * 100,
            np.nan,
        )
    scored["deviation_percent"] = percent

    severity = np.full(len(scored), "Normal", dtype=object)
    direction = np.full(len(scored), "within forecast", dtype=object)
    under = daytime & ~near_zero & (residual < -factors["moderate"] * sigma) & (residual <= -MIN_ABS_KW)
    high = under & (residual <= -factors["high"] * sigma)
    critical = under & (residual <= -factors["critical"] * sigma)
    over = daytime & ~near_zero & (residual > factors["critical"] * sigma) & (residual >= MIN_ABS_KW)

    severity[under.to_numpy()] = "Moderate deviation"
    severity[high.to_numpy()] = "High deviation"
    severity[critical.to_numpy()] = "Critical deviation"
    severity[over.to_numpy()] = "Moderate deviation"
    direction[under.to_numpy()] = "below forecast"
    direction[over.to_numpy()] = "above forecast"
    # Night and near-zero forecasts stay normal even if the percent math blows up.
    severity[~daytime.to_numpy()] = "Normal"
    direction[~daytime.to_numpy()] = "night or standby"

    scored["severity"] = severity
    scored["direction"] = direction
    scored["is_anomaly"] = scored["severity"].ne("Normal") & scored["direction"].eq("below forecast")
    return scored


def _daytime_mask(frame: pd.DataFrame) -> pd.Series:
    if "target_is_night" in frame.columns:
        night = frame["target_is_night"].fillna(False).astype(bool)
    else:
        night = pd.Series(False, index=frame.index)
    if "target_irradiance" in frame.columns:
        dark = frame["target_irradiance"].fillna(0) < 20
        night = night | dark
    return ~night


def anomaly_counts(frame: pd.DataFrame) -> dict:
    anomalies = frame[frame["is_anomaly"]]
    return {
        "total": int(len(anomalies)),
        "moderate": int((anomalies["severity"] == "Moderate deviation").sum()),
        "high": int((anomalies["severity"] == "High deviation").sum()),
        "critical": int((anomalies["severity"] == "Critical deviation").sum()),
        "above_forecast": int((frame["direction"] == "above forecast").sum()),
    }
