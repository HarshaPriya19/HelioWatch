"""Rule-based hypotheses for why generation missed the forecast.

These are not confirmed faults and not probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SENSOR_AT_EVENT = [
    "target_irradiance",
    "target_ambient_temperature",
    "target_module_temperature",
    "target_module_temperature_2",
    "target_module_temperature_3",
    "target_dc_voltage",
    "target_dc_current",
    "target_dc_power",
    "target_inverter_temperature",
    "target_ac_voltage",
]


def add_baselines(frame: pd.DataFrame) -> pd.DataFrame:
    """Same-hour median from earlier days only."""
    data = frame.sort_values("target_timestamp").copy()
    hour = data["target_hour"]
    for column in SENSOR_AT_EVENT:
        if column not in data.columns:
            continue
        data[f"{column}_baseline"] = data.groupby(hour)[column].transform(
            lambda series: series.shift(1).rolling(14, min_periods=3).median()
        )
    return data


def diagnose_row(row: pd.Series) -> dict:
    causes: list[str] = []
    evidence: list[str] = []
    inspections: list[str] = []

    irradiance_change = _relative("target_irradiance", row)
    current_change = _relative("target_dc_current", row)
    dc_power_change = _relative("target_dc_power", row)

    if _sensor_problem(row, evidence):
        causes.append("Possible sensor malfunction")
        inspections.append("Compare this sensor with a handheld reading before trusting the interval.")

    weather = irradiance_change is not None and irradiance_change <= -0.25
    if weather:
        causes.append("Possible weather-related reduction")
        evidence.append(
            f"Plane-of-array irradiance is {abs(irradiance_change) * 100:.0f}% below the recent same-hour median."
        )
        inspections.append("Check sky conditions and the irradiance sensor for that interval.")

    current_down = current_change is not None and current_change <= -0.25
    irradiance_stable = irradiance_change is None or abs(irradiance_change) <= 0.20
    if current_down and irradiance_stable and not weather:
        causes.append("Possible shading, mismatch, or connection issue")
        evidence.append(
            f"DC current is {abs(current_change) * 100:.0f}% below its recent same-hour median while irradiance is relatively stable."
        )
        inspections.append("Inspect for partial shade, a disconnected string, or a loose connector.")

    module_gap = _module_gap(row)
    if module_gap is not None and module_gap >= 12 and irradiance_stable:
        evidence.append(
            f"Module temperature sensors differ by {module_gap:.0f} C, which can accompany uneven illumination."
        )
        if "Possible shading, mismatch, or connection issue" not in causes:
            causes.append("Possible shading, mismatch, or connection issue")
            inspections.append("Look for shade or a hotter module that is not producing with the others.")

    dc_ok = dc_power_change is not None and dc_power_change > -0.15
    sun_steady = irradiance_change is not None and abs(irradiance_change) <= 0.20
    ac_collapsed = float(row.get("residual", 0) or 0) < 0 and row.get("direction") == "below forecast"
    if dc_ok and ac_collapsed and sun_steady and not weather:
        causes.append("Possible inverter issue")
        evidence.append(
            "Irradiance and DC power are close to their recent same-hour levels, while AC generation is well below the forecast."
        )
        inspections.append("Check inverter status, the AC breaker, and the AC measurement.")

    if row.get("direction") == "above forecast":
        causes.append("Generation above the forecast")
        evidence.append("Actual AC power is higher than the model expected. This is not treated as a loss-of-generation fault.")
        inspections.append("If this repeats, check whether the power sensor drifted high.")

    if not causes:
        causes.append("Unknown anomaly")
        evidence.append("The available sensors do not agree on a weather, electrical, or sensor explanation.")
        inspections.append("Inspect the array. The data does not identify a cause.")

    confidence = _confidence(causes, evidence)
    return {
        "timestamp": str(row.get("target_timestamp")),
        "predicted_generation": _round(row.get("predicted_generation")),
        "actual_generation": _round(row.get("target_power")),
        "deviation_percentage": _round(row.get("deviation_percent")),
        "severity": row.get("severity"),
        "direction": row.get("direction"),
        "suspected_causes": causes,
        "supporting_evidence": evidence,
        "recommended_inspection": " ".join(dict.fromkeys(inspections)),
        "diagnosis_confidence": confidence,
        "confidence_note": "Low, Medium, and High describe how many readings agree. They are not probabilities.",
    }


def diagnose_frame(frame: pd.DataFrame) -> pd.DataFrame:
    data = add_baselines(frame)
    reports = []
    for _, row in data.iterrows():
        if row.get("severity") == "Normal":
            reports.append(None)
        else:
            reports.append(diagnose_row(row))
    data["diagnosis"] = reports
    data["suspected_cause"] = [
        report["suspected_causes"][0] if isinstance(report, dict) else "" for report in reports
    ]
    return data


def _relative(column: str, row: pd.Series) -> float | None:
    if column not in row.index:
        return None
    value = row.get(column)
    baseline = row.get(f"{column}_baseline")
    if pd.isna(value) or pd.isna(baseline) or abs(float(baseline)) < 1e-6:
        return None
    return (float(value) - float(baseline)) / abs(float(baseline))


def _sensor_problem(row: pd.Series, evidence: list[str]) -> bool:
    found = False
    daytime_irradiance = row.get("target_irradiance")
    sunny = pd.notna(daytime_irradiance) and float(daytime_irradiance) > 200
    if sunny and pd.isna(row.get("target_power")):
        evidence.append("AC power is missing while irradiance shows a bright interval.")
        found = True
    if sunny and pd.notna(row.get("target_dc_current")) and float(row["target_dc_current"]) < 0:
        evidence.append("DC current is negative during bright conditions.")
        found = True
    return found


def _module_gap(row: pd.Series) -> float | None:
    temps = []
    for column in (
        "target_module_temperature",
        "target_module_temperature_2",
        "target_module_temperature_3",
    ):
        if column in row.index and pd.notna(row.get(column)):
            temps.append(float(row[column]))
    if len(temps) < 2:
        return None
    return max(temps) - min(temps)


def _confidence(causes: list[str], evidence: list[str]) -> str:
    if causes == ["Unknown anomaly"]:
        return "Low"
    if len(evidence) >= 2:
        return "High"
    if len(evidence) == 1:
        return "Medium"
    return "Low"


def _round(value) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    return round(float(value), 4)
