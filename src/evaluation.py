"""Score the forecast, and score detection only on simulated faults.

The PVDAQ file has no fault labels. Detection precision below is for
injected events on a copy of the test set, not for real outages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.anomaly_detection import anomaly_counts, classify


def forecast_block(validation_scores: dict, test_scores: dict, comparison: dict, model_name: str) -> dict:
    return {
        "selected_model": model_name,
        "validation": validation_scores,
        "test": test_scores,
        "all_models": comparison,
    }


def real_anomaly_summary(test_scored: pd.DataFrame) -> dict:
    counts = anomaly_counts(test_scored)
    causes = (
        test_scored.loc[test_scored["is_anomaly"], "suspected_cause"].value_counts().to_dict()
        if "suspected_cause" in test_scored.columns
        else {}
    )
    return {
        "label": "No fault labels are available in this PVDAQ extract. Counts below are detections, not confirmed faults.",
        "counts": counts,
        "suspected_cause_counts": {str(key): int(value) for key, value in causes.items()},
    }


def simulate_and_score(test_frame: pd.DataFrame, threshold: dict) -> dict:
    """Inject three kinds of fault into a copy. Original predictions stay fixed."""
    base = test_frame.copy()
    daytime = _sunny_index(base)
    if len(daytime) < 30:
        return {"status": "not_enough_daytime_rows"}

    windows = {
        "shading_or_connection": daytime[:4],
        "weather_drop": daytime[20:24] if len(daytime) > 24 else daytime[4:8],
        "inverter_ac_drop": daytime[40:44] if len(daytime) > 44 else daytime[8:12],
    }
    injected = base.copy()
    truth = pd.Series(False, index=injected.index)
    for name, index in windows.items():
        truth.loc[index] = True
        if name == "shading_or_connection":
            injected.loc[index, "target_power"] *= 0.45
            if "target_dc_current" in injected.columns:
                injected.loc[index, "target_dc_current"] *= 0.45
        elif name == "weather_drop":
            injected.loc[index, "target_power"] *= 0.40
            if "target_irradiance" in injected.columns:
                injected.loc[index, "target_irradiance"] *= 0.35
        else:
            injected.loc[index, "target_power"] *= 0.25

    injected["residual"] = injected["target_power"] - injected["predicted_generation"]
    clean = classify(base, threshold, sensitivity=1.0)
    scored = classify(injected, threshold, sensitivity=1.0)
    detected = scored["is_anomaly"].fillna(False)
    new_flags = detected & ~clean["is_anomaly"].fillna(False)
    tp = int((detected & truth).sum())
    fn = int((~detected & truth).sum())
    fp = int((new_flags & ~truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "status": "simulated",
        "note": "Faults were written onto a copy of the test set. They are not events from the plant. Precision ignores intervals the model already flagged on the untouched test set.",
        "injected_windows": {name: int(len(index)) for name, index in windows.items()},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "new_flags_outside_injection": fp,
        "tp": tp,
        "fn": fn,
    }


def _sunny_index(frame: pd.DataFrame) -> pd.Index:
    mask = frame["predicted_generation"] > 0.2
    if "target_irradiance" in frame.columns:
        mask = mask & (frame["target_irradiance"] > 400)
    if "target_is_night" in frame.columns:
        mask = mask & ~frame["target_is_night"].fillna(False)
    return frame.index[mask]
