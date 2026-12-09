"""Streamlit app.  Run:  streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mpredict import ui_admin, ui_operator  # noqa: E402

st.set_page_config(page_title="Maintenance predictor", layout="wide")
st.title("Maintenance predictor")
st.caption("Failure risk comes from a machine-learning model. The AI only explains it and never "
           "raises or clears an alert.")

page = st.sidebar.radio("View", ["Operator", "Admin setup"])
if page == "Operator":
    ui_operator.render()
else:
    ui_admin.render()
