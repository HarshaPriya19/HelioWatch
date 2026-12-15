"""Next-interval generation models. Trees only. No neural net."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None


@dataclass
class ForecastResult:
    name: str
    model: object
    validation: dict
    test: dict


def regression_scores(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2 = float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan")
    denom = float(np.abs(actual).sum())
    wape = float(np.abs(actual - predicted).sum() / denom * 100) if denom > 1e-6 else float("nan")
    daytime = actual > 0.05
    if daytime.sum() > 0:
        mape = float(np.mean(np.abs((actual[daytime] - predicted[daytime]) / actual[daytime])) * 100)
    else:
        mape = float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "wape_percent": wape, "daytime_mape_percent": mape}


def _candidates() -> list[tuple[str, object]]:
    models: list[tuple[str, object]] = [
        (
            "random_forest",
            RandomForestRegressor(
                n_estimators=80,
                max_depth=12,
                min_samples_leaf=4,
                n_jobs=2,
                random_state=7,
            ),
        )
    ]
    if XGBRegressor is not None:
        models.append(
            (
                "xgboost",
                XGBRegressor(
                    n_estimators=120,
                    max_depth=5,
                    learning_rate=0.08,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="reg:squarederror",
                    n_jobs=2,
                    random_state=7,
                ),
            )
        )
    return models


def train_models(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> ForecastResult:
    """Fit persistence, a forest, and XGBoost. Keep the lowest validation MAE."""
    y_train = train["target_power"].to_numpy()
    x_train = train[columns]
    results = []

    persistence_val = validation["power_previous"].to_numpy()
    persistence_test = test["power_previous"].to_numpy()
    results.append(
        (
            "persistence",
            None,
            regression_scores(validation["target_power"], persistence_val),
            regression_scores(test["target_power"], persistence_test),
        )
    )

    for name, model in _candidates():
        model.fit(x_train, y_train)
        val_pred = np.clip(model.predict(validation[columns]), 0, None)
        test_pred = np.clip(model.predict(test[columns]), 0, None)
        results.append(
            (
                name,
                model,
                regression_scores(validation["target_power"], val_pred),
                regression_scores(test["target_power"], test_pred),
            )
        )

    best_name, best_model, best_val, best_test = min(results, key=lambda item: item[2]["mae"])
    comparison = {name: {"validation": val, "test": test_scores} for name, _, val, test_scores in results}
    if best_model is None:
        # Persistence won. Wrap it so predict() still works.
        best_model = _Persistence()
    best_model.comparison_ = comparison  # type: ignore[attr-defined]
    return ForecastResult(best_name, best_model, best_val, best_test)


class _Persistence:
    """Predict the next interval with the latest observed generation."""

    def predict(self, frame):
        return np.clip(np.asarray(frame["power_previous"], dtype=float), 0, None)


def predict_frame(model, frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return np.clip(np.asarray(model.predict(frame[columns]), dtype=float), 0, None)


def recursive_forecast(model, last_row: pd.Series, columns: list[str], steps: int = 8) -> pd.DataFrame:
    """Step past the file. Weather features stay at the last measured values."""
    recent = [
        _num(last_row.get("power_lag_4"), _num(last_row.get("power_previous"), 0.0)),
        _num(last_row.get("power_lag_2"), _num(last_row.get("power_previous"), 0.0)),
        _num(last_row.get("power_previous"), 0.0),
        _num(last_row.get("actual_generation"), 0.0),
    ]
    timestamp = pd.Timestamp(last_row["target_timestamp"])
    rows = []
    for _ in range(steps):
        timestamp = timestamp + pd.Timedelta(minutes=15)
        features = {column: last_row.get(column, 0.0) for column in columns}
        features["target_hour"] = timestamp.hour
        features["target_month"] = timestamp.month
        features["target_day_of_week"] = timestamp.dayofweek
        features["power_previous"] = recent[-1]
        features["power_lag_2"] = recent[-2]
        features["power_lag_4"] = recent[-4]
        window = recent[-4:]
        features["power_roll_mean"] = float(np.mean(window))
        features["power_roll_std"] = float(np.std(window))
        predicted = float(predict_frame(model, pd.DataFrame([features]), columns)[0])
        if timestamp.hour < 6 or timestamp.hour >= 20:
            predicted = min(predicted, 0.02)
        rows.append(
            {
                "timestamp": timestamp,
                "predicted_generation_kw": round(predicted, 4),
                "weather_inputs": "held at the last measured values",
            }
        )
        recent.append(predicted)
    return pd.DataFrame(rows)


def _num(value, fallback: float) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return fallback
    return float(value)
