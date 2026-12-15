"""A simple look at the recorded file."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.common import ROOT
from src.data_loader import load_csv
from src.preprocessing import missing_report, prepare_frame

SENSORS = (
    ("power_generation", "AC power", "kW"),
    ("irradiance", "Sunlight on the panels", "W/m²"),
    ("ambient_temperature", "Outdoor temperature", "°C"),
    ("module_temperature", "Panel temperature", "°C"),
    ("module_temperature_2", "Panel temperature, sensor 2", "°C"),
    ("module_temperature_3", "Panel temperature, sensor 3", "°C"),
    ("dc_voltage", "DC voltage", "V"),
    ("dc_current", "DC current", "A"),
    ("dc_power", "DC power", "kW"),
    ("ac_voltage", "AC voltage", "V"),
    ("inverter_temperature", "Inverter temperature", "°C"),
    ("inverter_status", "Inverter status", ""),
)


def render() -> None:
    st.title("Dataset explorer")
    st.write("This page describes the file used by the dashboard.")
    clean, mapping, _notes = _bundled()
    _summary(
        clean,
        mapping,
        name="NREL PVDAQ system 10, NREL CIS-1",
        source="Public data from a 1.12 kW array in Golden, Colorado. https://data.openei.org/submissions/4568",
    )


def _summary(clean: pd.DataFrame, mapping: dict, name: str, source: str) -> None:
    start = pd.Timestamp(clean["timestamp"].min())
    end = pd.Timestamp(clean["timestamp"].max())
    st.subheader(name)
    st.write(source)
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(clean):,}")
    c2.metric("From", start.strftime("%d %b %Y"))
    c3.metric("To", end.strftime("%d %b %Y"))

    available = []
    for key, label, unit in SENSORS:
        present = mapping.get(key) is not None
        available.append(
            {
                "Reading": label,
                "Unit": unit or "—",
                "In this file": "Yes" if present else "No",
            }
        )
    st.markdown("**Sensors**")
    st.dataframe(pd.DataFrame(available), width="stretch", hide_index=True)

    labels = {key: f"{label} ({unit})" if unit else label for key, label, unit in SENSORS}
    missing_rows = []
    report = missing_report(clean)
    for _, item in report.iterrows():
        if item["column"] not in labels:
            continue
        missing_rows.append(
            {
                "Reading": labels[item["column"]],
                "Missing records": int(item["missing_rows"]),
                "Missing share": f"{item['missing_percent']:.1f}%",
            }
        )
    st.markdown("**Missing readings**")
    st.dataframe(pd.DataFrame(missing_rows), width="stretch", hide_index=True)


@st.cache_data
def _bundled():
    path = ROOT / "data" / "raw" / "system_10_2013_15min.csv"
    mapped, mapping = load_csv(path)
    clean, notes = prepare_frame(mapped)
    return clean, mapping, notes
