"""Train the forecast, score the test period, and save artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.anomaly_detection import classify, fit_threshold
from src.data_loader import load_csv, unavailable_fields
from src.evaluation import forecast_block, real_anomaly_summary, simulate_and_score
from src.feature_engineering import build_supervised, feature_columns, fill_features
from src.forecasting import predict_frame, train_models
from src.preprocessing import chronological_split, missing_report, prepare_frame
from src.root_cause_analysis import diagnose_frame

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "raw" / "system_10_2013_15min.csv"
MODEL_PATH = ROOT / "models" / "forecasting_model.pkl"
CONFIG_PATH = ROOT / "models" / "preprocessing_config.pkl"
SCORED_PATH = ROOT / "models" / "scored_frame.pkl"
REPORT_PATH = ROOT / "reports" / "evaluation" / "metrics.json"


def train(csv_path: Path = DEFAULT_CSV) -> dict:
    raw, mapping = load_csv(csv_path)
    clean, notes = prepare_frame(raw)
    supervised = build_supervised(clean)
    columns = feature_columns(supervised)
    train_df, val_df, test_df = chronological_split(supervised)
    medians = {column: float(train_df[column].median()) for column in columns}
    medians = {key: (0.0 if pd.isna(value) else value) for key, value in medians.items()}
    train_df = fill_features(train_df, columns, medians)
    val_df = fill_features(val_df, columns, medians)
    test_df = fill_features(test_df, columns, medians)

    forecast = train_models(train_df, val_df, test_df, columns)
    val_df = _attach_predictions(val_df, forecast.model, columns, "validation")
    test_df = _attach_predictions(test_df, forecast.model, columns, "test")
    threshold = fit_threshold(val_df)
    scored = pd.concat([val_df, test_df], ignore_index=True)
    scored = classify(scored, threshold, sensitivity=1.0)
    scored = diagnose_frame(scored)
    test_scored = scored[scored["split"] == "test"].copy()

    comparison = getattr(forecast.model, "comparison_", {})
    report = {
        "dataset": {
            "source": "NREL PVDAQ system 10, NREL CIS-1, Golden CO, calendar year 2013",
            "url": "https://data.openei.org/submissions/4568",
            "resolution": "15-minute means of the public 1-minute files",
            "rows_clean": int(len(clean)),
            "rows_supervised": int(len(supervised)),
            "start": str(clean["timestamp"].iloc[0]),
            "end": str(clean["timestamp"].iloc[-1]),
            "column_mapping": mapping,
            "unavailable": unavailable_fields(mapping),
            "preprocessing": notes,
            "missing": missing_report(clean).to_dict(orient="records"),
        },
        "forecast": forecast_block(forecast.validation, forecast.test, comparison, forecast.name),
        "threshold": threshold,
        "anomalies_on_real_test": real_anomaly_summary(test_scored),
        "simulated_fault_detection": simulate_and_score(test_df, threshold),
        "splits": {
            "train_end": str(train_df["target_timestamp"].iloc[-1]),
            "validation_end": str(val_df["target_timestamp"].iloc[-1]),
            "test_start": str(test_df["target_timestamp"].iloc[0]),
            "test_end": str(test_df["target_timestamp"].iloc[-1]),
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(forecast.model, MODEL_PATH)
    joblib.dump(
        {
            "feature_columns": columns,
            "medians": medians,
            "threshold": threshold,
            "model_name": forecast.name,
            "mapping": mapping,
            "report": report,
        },
        CONFIG_PATH,
    )
    joblib.dump(scored, SCORED_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"model": forecast.name, "test": forecast.test, "anomalies": report["anomalies_on_real_test"]["counts"]}, indent=2))
    return report


def _attach_predictions(frame: pd.DataFrame, model, columns: list[str], split: str) -> pd.DataFrame:
    scored = frame.copy()
    scored["predicted_generation"] = predict_frame(model, scored, columns)
    scored["actual_generation"] = scored["target_power"]
    scored["residual"] = scored["actual_generation"] - scored["predicted_generation"]
    scored["split"] = split
    return scored


if __name__ == "__main__":
    train()
