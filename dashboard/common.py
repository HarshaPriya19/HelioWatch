"""Shared chart colors and the saved-model loader."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAVY = "#0b1d36"
PANEL = "#12304f"
YELLOW = "#f5c542"
TEXT = "#e7eef8"
MUTED = "#9fb3c8"
RED = "#ff6b6b"
GREEN = "#3dd6c6"


def load_artifacts() -> tuple[dict, pd.DataFrame, object]:
    config = joblib.load(ROOT / "models" / "preprocessing_config.pkl")
    scored = joblib.load(ROOT / "models" / "scored_frame.pkl")
    model = joblib.load(ROOT / "models" / "forecasting_model.pkl")
    scored["target_timestamp"] = pd.to_datetime(scored["target_timestamp"])
    return config, scored, model


def plot_layout(figure, title: str):
    figure.update_layout(
        title={"text": title, "font": {"size": 22, "color": TEXT}},
        paper_bgcolor=NAVY,
        plot_bgcolor="#0e2744",
        font={"color": TEXT, "size": 16},
        legend={"orientation": "h", "y": 1.12, "font": {"size": 15}},
        margin={"l": 50, "r": 20, "t": 70, "b": 50},
        hovermode="x unified",
    )
    figure.update_xaxes(gridcolor="#1e4066", title_font={"size": 16}, tickfont={"size": 14})
    figure.update_yaxes(gridcolor="#1e4066", title_font={"size": 16}, tickfont={"size": 14})
    return figure
