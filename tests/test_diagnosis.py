import pandas as pd

from src.root_cause_analysis import diagnose_row


def test_stable_irradiance_and_low_current_suggests_shading():
    row = pd.Series(
        {
            "target_timestamp": "2024-06-01 12:00",
            "predicted_generation": 0.8,
            "target_power": 0.3,
            "residual": -0.5,
            "deviation_percent": -62.5,
            "severity": "High deviation",
            "direction": "below forecast",
            "target_irradiance": 800,
            "target_irradiance_baseline": 820,
            "target_dc_current": 1.0,
            "target_dc_current_baseline": 4.0,
        }
    )
    report = diagnose_row(row)
    assert any("shading" in cause.lower() or "connection" in cause.lower() for cause in report["suspected_causes"])
    assert report["diagnosis_confidence"] in {"Low", "Medium", "High"}
    assert "probability" in report["confidence_note"].lower() or "not probabilities" in report["confidence_note"]


def test_missing_evidence_stays_unknown():
    row = pd.Series(
        {
            "target_timestamp": "2024-06-01 12:00",
            "predicted_generation": 0.8,
            "target_power": 0.3,
            "residual": -0.5,
            "deviation_percent": -62.5,
            "severity": "High deviation",
            "direction": "below forecast",
        }
    )
    report = diagnose_row(row)
    assert report["suspected_causes"] == ["Unknown anomaly"]
    assert report["diagnosis_confidence"] == "Low"
