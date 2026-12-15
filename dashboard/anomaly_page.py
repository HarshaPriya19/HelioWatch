"""Anomaly list and a plain-language report for the selected interval."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.anomaly_detection import anomaly_counts

SENSORS = (
    ("target_irradiance", "Sunlight on the panels", "W/m²"),
    ("target_ambient_temperature", "Outdoor temperature", "°C"),
    ("target_module_temperature", "Panel temperature", "°C"),
    ("target_dc_voltage", "DC voltage", "V"),
    ("target_dc_current", "DC current", "A"),
    ("target_dc_power", "DC power", "kW"),
    ("target_ac_voltage", "AC voltage", "V"),
    ("target_inverter_temperature", "Inverter temperature", "°C"),
)

CAUSE_IN_WORDS = {
    "Possible weather-related reduction": "cloud cover or weaker sunlight",
    "Possible shading, mismatch, or connection issue": "partial shading or an electrical connection problem",
    "Possible inverter issue": "a problem turning panel power into usable AC power",
    "Possible sensor malfunction": "a sensor reading that does not match the other measurements",
    "Unknown anomaly": "something the available sensors cannot explain",
    "Generation above the forecast": "the array producing more than the forecast",
}


def render(scored: pd.DataFrame) -> None:
    st.title("Anomaly detection and diagnosis")
    st.write(
        "An anomaly here means a 15-minute interval where the array produced much less power than the forecast expected. "
        "The reason shown afterwards is a possibility, not a confirmed fault."
    )
    test = scored[scored["split"] == "test"].copy()
    counts = anomaly_counts(test)
    c1, c2, c3 = st.columns(3)
    c1.metric("Below the forecast", counts["total"])
    c2.metric("Far below expected", counts["critical"])
    c3.metric("Higher than expected", counts["above_forecast"])

    include_high = st.checkbox("Also show intervals that were higher than expected", value=False)
    rows = test[test["is_anomaly"] | (include_high & test["direction"].eq("above forecast"))].copy()
    rows = rows.sort_values("target_timestamp").reset_index(drop=True)
    if rows.empty:
        st.info("No intervals in the test period fell far enough below the forecast.")
        return

    table = pd.DataFrame(
        {
            "Time": rows["target_timestamp"],
            "Expected generation": rows["predicted_generation"],
            "Actual generation": rows["actual_generation"],
            "Deviation": rows["deviation_percent"],
            "Status": [_status(row) for _, row in rows.iterrows()],
        }
    )
    state = st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row-required",
        key="anomaly_pick",
        column_config={
            "Time": st.column_config.DatetimeColumn("Time", format="DD MMM YYYY, HH:mm"),
            "Expected generation": st.column_config.NumberColumn("Expected generation", format="%.2f kW"),
            "Actual generation": st.column_config.NumberColumn("Actual generation", format="%.2f kW"),
            "Deviation": st.column_config.NumberColumn("Deviation", format="%+.0f%%", help="Actual compared with expected. Negative means less power than expected."),
        },
    )
    selected = list(getattr(state.selection, "rows", []) or [])
    if not selected:
        st.info("Select a row to read the report.")
        return
    _report(rows.iloc[selected[0]])


def _report(row: pd.Series) -> None:
    report = row["diagnosis"] if isinstance(row["diagnosis"], dict) else {}
    when = pd.Timestamp(row["target_timestamp"]).strftime("%d %b %Y, %H:%M")
    lead, reason, inspection = _sentences(row, report)
    st.subheader(when)
    st.write(lead)
    st.write(reason)
    st.write(f"**Suggested check.** {inspection}")

    readings = _readings(row)
    if not readings.empty:
        st.markdown("**Readings at this time**")
        st.dataframe(readings, width="stretch", hide_index=True)
        st.caption("“Usual for this hour” is the middle value from recent earlier days at the same hour. A blank means that comparison was not available.")


def _sentences(row: pd.Series, report: dict) -> tuple[str, str, str]:
    actual = float(row["actual_generation"])
    expected = float(row["predicted_generation"])
    percent = row["deviation_percent"]
    gap = "" if pd.isna(percent) else f" That is about {abs(float(percent)):.0f}% {'below' if float(percent) < 0 else 'above'} the forecast."
    if row["direction"] == "below forecast":
        lead = (
            f"At this time the array produced {actual:.2f} kW. The forecast expected {expected:.2f} kW.{gap} "
            "Generation was lower than expected."
        )
    else:
        lead = (
            f"At this time the array produced {actual:.2f} kW. The forecast expected {expected:.2f} kW.{gap} "
            "Generation was higher than expected. This is not treated as a fault."
        )
    causes = [CAUSE_IN_WORDS.get(cause, cause) for cause in report.get("suspected_causes", [])]
    if not causes or causes == ["something the available sensors cannot explain"]:
        reason = "The available readings do not point to a specific reason. This is not a confirmed fault."
    else:
        reason = f"This could indicate {_join(causes)}. This is a possible explanation, not a confirmed fault."
    inspection = report.get("recommended_inspection") or "Inspect the panels, wiring, and inverter."
    return lead, reason, inspection


def _readings(row: pd.Series) -> pd.DataFrame:
    records = []
    for column, label, unit in SENSORS:
        if column not in row.index or pd.isna(row.get(column)):
            continue
        usual = row.get(f"{column}_baseline")
        records.append(
            {
                "Sensor": label,
                "At this time": f"{float(row[column]):.2f} {unit}",
                "Usual for this hour": "" if pd.isna(usual) else f"{float(usual):.2f} {unit}",
            }
        )
    return pd.DataFrame(records)


def _status(row: pd.Series) -> str:
    if row["direction"] == "above forecast":
        return "Higher than expected"
    return {
        "Moderate deviation": "Lower than expected",
        "High deviation": "Much lower",
        "Critical deviation": "Far below expected",
    }.get(row["severity"], str(row["severity"]))


def _join(items: list[str]) -> str:
    unique = list(dict.fromkeys(items))
    if len(unique) == 1:
        return unique[0]
    if len(unique) == 2:
        return f"{unique[0]} or {unique[1]}"
    return ", ".join(unique[:-1]) + f", or {unique[-1]}"
