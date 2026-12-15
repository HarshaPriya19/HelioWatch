import pandas as pd

from src.anomaly_detection import classify, fit_threshold


def _frame():
    return pd.DataFrame(
        {
            "predicted_generation": [0.8, 0.8, 0.01, 0.8],
            "target_power": [0.75, 0.2, 0.0, 0.85],
            "residual": [-0.05, -0.6, -0.01, 0.05],
            "target_is_night": [False, False, True, False],
            "target_irradiance": [700, 720, 0, 700],
        }
    )


def test_night_and_small_error_stay_normal():
    threshold = {"sigma_kw": 0.1, "min_abs_kw": 0.05, "factors": {"moderate": 2.0, "high": 3.0, "critical": 4.5}}
    scored = classify(_frame(), threshold, sensitivity=1.0)
    assert scored.loc[0, "severity"] == "Normal"
    assert scored.loc[2, "severity"] == "Normal"
    assert scored.loc[1, "is_anomaly"]


def test_threshold_comes_from_validation_residuals():
    validation = _frame()
    validation["predicted_generation"] = 0.8
    validation["residual"] = [-0.02, -0.03, -0.01, 0.0]
    validation["target_is_night"] = False
    validation["target_irradiance"] = 600
    threshold = fit_threshold(pd.concat([validation] * 10, ignore_index=True))
    assert threshold["sigma_kw"] > 0
    assert threshold["validation_points"] >= 30
