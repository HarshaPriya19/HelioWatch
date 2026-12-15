"""HelioWatch dashboard. The model is loaded from disk. It is not retrained here."""

from __future__ import annotations

import streamlit as st

from dashboard import anomaly_page, data_explorer, overview
from dashboard.common import load_artifacts
from src.anomaly_detection import classify
from src.root_cause_analysis import diagnose_row

st.set_page_config(page_title="HelioWatch", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background-color: #0b1d36; color: #e8eef6; font-size: 1.2rem; }
    [data-testid="stSidebar"] { background-color: #081628; }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stRadio"] label {
        font-size: 1.15rem;
    }
    [data-testid="stMetric"] {
        background: #12304f;
        padding: 0.85rem 1rem;
        border-radius: 10px;
        border: 1px solid #1e4066;
    }
    [data-testid="stMetricLabel"] { color: #b7c7d9; font-size: 1.05rem; }
    [data-testid="stMetricValue"] { color: #f4f7fb; font-size: 1.9rem; }
    h1 { color: #f4f7fb; font-size: 2.4rem !important; }
    h2, h3 { color: #f4f7fb; font-size: 1.6rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def artifacts():
    return load_artifacts()


config, scored, _model = artifacts()
st.sidebar.markdown(
    """
    <div style="font-size:2.7rem;font-weight:800;color:#f5c542;line-height:1.05;margin:0.2rem 0 0.35rem 0;">
    HelioWatch
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.caption("Recorded data from one solar array in 2013. This is not a live power plant.")
page = st.sidebar.radio(
    "Section",
    ["Dashboard", "Anomaly Detection & Diagnosis", "Dataset Explorer"],
)
with st.sidebar.expander("Settings"):
    sensitivity = st.slider(
        "How large a miss is flagged",
        min_value=0.7,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="1.0 uses the cutoff learned from earlier months. A higher number flags only larger misses.",
    )
    st.caption("Leave this at 1.0 unless you want fewer or more alerts.")

view = classify(scored, config["threshold"], sensitivity=sensitivity)
view["diagnosis"] = None
view["suspected_cause"] = ""
flagged = view.index[view["severity"] != "Normal"]
for index in flagged:
    report = diagnose_row(view.loc[index])
    view.at[index, "diagnosis"] = report
    view.at[index, "suspected_cause"] = report["suspected_causes"][0]

if page == "Dashboard":
    overview.render(view, config)
elif page == "Anomaly Detection & Diagnosis":
    anomaly_page.render(view)
else:
    data_explorer.render()
