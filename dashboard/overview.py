"""One page: how much power was produced, and how that compares with the forecast."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import GREEN, RED, YELLOW, plot_layout
from src.anomaly_detection import anomaly_counts


def render(scored: pd.DataFrame, config: dict) -> None:
    st.title("Dashboard")
    st.write(
        "Each day has two bars. Yellow is the energy the forecast expected. "
        "Pale is the energy the array actually produced. A red dot means that day had at least one period well below the forecast."
    )
    test = scored[scored["split"] == "test"].copy()
    if test.empty:
        st.info("The saved results have no test period to show.")
        return
    window = _date_window(test)
    if window.empty:
        st.info("No readings fall in those dates.")
        return

    counts = anomaly_counts(window)
    hours = _step_hours(window)
    actual_kwh = float(window["actual_generation"].sum()) * hours
    expected_kwh = float(window["predicted_generation"].sum()) * hours
    average_miss = float((window["actual_generation"] - window["predicted_generation"]).abs().mean())
    status, tone = _status(actual_kwh, expected_kwh, counts)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Actual generation", f"{actual_kwh:.1f} kWh", help="Energy produced in the selected dates.")
    c2.metric("Expected generation", f"{expected_kwh:.1f} kWh", help="Energy the forecast expected over the same dates.")
    c3.metric(
        "Average miss",
        f"{average_miss:.3f} kW",
        help="Average gap between actual and expected power. The array is rated at 1.12 kW.",
    )
    c4.metric(
        "Intervals below forecast",
        f"{counts['total']}",
        help="15-minute periods that fell well below the forecast. Ordinary night-time zeros are not counted.",
    )
    st.markdown(
        f"<div style='background:#12304f;border-left:4px solid {tone};"
        "padding:0.75rem 1rem;border-radius:8px;margin:0.4rem 0 1rem 0;'>"
        f"<b>Status.</b> {status}</div>",
        unsafe_allow_html=True,
    )

    daily = _daily_energy(window, hours)
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=daily["day"],
            y=daily["expected_kwh"],
            name="Expected",
            marker_color=YELLOW,
            hovertemplate="%{x|%d %b %Y}<br>Expected %{y:.2f} kWh<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=daily["day"],
            y=daily["actual_kwh"],
            name="Actual",
            marker_color="#d6e4f0",
            hovertemplate="%{x|%d %b %Y}<br>Actual %{y:.2f} kWh<extra></extra>",
        )
    )
    flagged = daily[daily["alerts"] > 0]
    figure.add_trace(
        go.Scatter(
            x=flagged["day"],
            y=flagged[["actual_kwh", "expected_kwh"]].max(axis=1),
            name="Day with a large miss",
            mode="markers",
            marker={"color": RED, "size": 9, "symbol": "circle"},
            hovertemplate="%{x|%d %b %Y}<br>This day had a large miss<extra></extra>",
        )
    )
    plot_layout(figure, "Energy each day")
    figure.update_layout(barmode="group")
    figure.update_xaxes(title_text="Day")
    figure.update_yaxes(title_text="Energy (kWh)")
    st.plotly_chart(figure, width="stretch")
    start = window["target_timestamp"].min().strftime("%d %b %Y")
    end = window["target_timestamp"].max().strftime("%d %b %Y")
    st.caption(
        f"Showing {start} to {end}. Each bar is that day's energy in kilowatt-hours (kWh). "
        f"The forecast is a saved {config['model_name'].replace('_', ' ')} trained on earlier months of 2013."
    )


def _date_window(frame: pd.DataFrame) -> pd.DataFrame:
    min_day = frame["target_timestamp"].min().date()
    max_day = frame["target_timestamp"].max().date()
    picked = st.date_input(
        "Date range",
        value=(min_day, max_day),
        min_value=min_day,
        max_value=max_day,
    )
    if not isinstance(picked, (tuple, list)) or len(picked) != 2:
        st.info("Choose a start date and an end date.")
        return frame.iloc[0:0]
    start, end = picked
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    mask = (frame["target_timestamp"] >= start_ts) & (frame["target_timestamp"] <= end_ts)
    return frame.loc[mask]


def _daily_energy(frame: pd.DataFrame, hours: float) -> pd.DataFrame:
    data = frame.copy()
    data["day"] = data["target_timestamp"].dt.floor("D")
    daily = (
        data.groupby("day", as_index=False)
        .agg(
            actual_kwh=("actual_generation", "sum"),
            expected_kwh=("predicted_generation", "sum"),
            alerts=("is_anomaly", "sum"),
        )
    )
    daily["actual_kwh"] = daily["actual_kwh"] * hours
    daily["expected_kwh"] = daily["expected_kwh"] * hours
    return daily


def _step_hours(frame: pd.DataFrame) -> float:
    delta = frame["target_timestamp"].sort_values().diff().median()
    if pd.isna(delta) or delta.total_seconds() <= 0:
        return 0.25
    return float(delta.total_seconds() / 3600)


def _status(actual_kwh: float, expected_kwh: float, counts: dict) -> tuple[str, str]:
    if expected_kwh <= 0:
        return "There is not enough daytime generation in these dates to judge the array.", "#9fb3c8"
    gap = (actual_kwh - expected_kwh) / expected_kwh
    if counts["total"] == 0 and abs(gap) <= 0.08:
        return "The array produced about as much electricity as expected.", GREEN
    if gap < -0.08:
        return (
            "The array produced less electricity than expected over these dates. "
            "Open Anomaly Detection & Diagnosis to see the intervals and possible reasons.",
            RED,
        )
    if counts["total"] > 0:
        return (
            "Total energy is close to the forecast, but some 15-minute intervals fell well below it. "
            "Open Anomaly Detection & Diagnosis to read those intervals.",
            "#f5c542",
        )
    return "The array produced about as much electricity as expected.", GREEN
