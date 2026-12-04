"""Streamlit dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mpredict import llm  # noqa: E402
from mpredict.data import DataSpec, load_cmapss_fd001, quality_report, to_canonical  # noqa: E402
from mpredict.pipeline import ARTIFACTS, build_facts, fleet_status, train  # noqa: E402
from mpredict.models import Predictor  # noqa: E402

st.set_page_config(page_title="Maintenance predictor", layout="wide")


@st.cache_resource
def demo_model():
    path = ARTIFACTS / "model_fd001.joblib"
    if not path.exists():
        return None
    return Predictor.load(path)


@st.cache_data
def demo_data():
    _, test = load_cmapss_fd001()
    return test.drop(columns="rul")  # the dashboard must not see true remaining life


@st.cache_resource
def train_upload(csv_bytes: bytes, spec_items: tuple):
    import io

    spec = DataSpec(**dict(spec_items))
    df = to_canonical(pd.read_csv(io.BytesIO(csv_bytes)), spec)
    return train(df, spec), df


st.title("Maintenance predictor")
st.caption("Failure risk comes from a machine-learning model. The AI only explains it and never "
           "raises or clears an alert.")

source = st.sidebar.radio("Data", ["Demo: NASA turbofan test engines", "Upload my CSV"])

pred, df = None, None
if source.startswith("Demo"):
    pred = demo_model()
    if pred is None:
        st.error("No trained model yet. Run `python scripts/evaluate.py` first.")
        st.stop()
    df = demo_data()
else:
    up = st.sidebar.file_uploader("CSV, one row per machine per reading", type="csv")
    if up is None:
        st.info("Upload a CSV. Try `examples/synthetic_pumps.csv` to see the flow.")
        st.stop()
    raw = pd.read_csv(up)
    cols = list(raw.columns)
    machine_col = st.sidebar.selectbox("Machine id column", cols)
    time_col = st.sidebar.selectbox("Time column", cols, index=min(1, len(cols) - 1))
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(raw[c]) and c not in (machine_col, time_col)]
    sensors = st.sidebar.multiselect("Sensor columns", numeric, default=numeric)
    label_mode = st.sidebar.selectbox(
        "Failure information",
        ["None (anomaly detection only)", "A column marks the failure row (1/0)",
         "Every machine ran until it failed", "A remaining-life column"])
    spec_kw = dict(machine_col=machine_col, time_col=time_col, sensor_cols=sensors)
    if label_mode.startswith("A column"):
        spec_kw["failed_col"] = st.sidebar.selectbox("Failure column", [c for c in cols if c not in sensors] or cols)
    elif label_mode.startswith("Every"):
        spec_kw["run_to_failure"] = True
    elif label_mode.startswith("A remaining"):
        spec_kw["rul_col"] = st.sidebar.selectbox("Remaining-life column", [c for c in cols if c not in sensors] or cols)
    if not sensors:
        st.stop()
    try:
        pred, df = train_upload(up.getvalue(), tuple(sorted((k, tuple(v) if isinstance(v, list) else v)
                                                           for k, v in spec_kw.items())))
    except Exception as e:
        st.error(f"Could not train on this file: {e}")
        st.stop()
    with st.expander("Data quality"):
        st.dataframe(quality_report(df, sensors), hide_index=True)
    st.warning("This model was trained and scored on the same upload. Its alerts are not validated; "
               "hold out whole machines with scripts/evaluate.py before trusting it.")

scored = pred.predict(df)
fleet = fleet_status(pred, scored)

c1, c2, c3 = st.columns(3)
c1.metric("Machines", len(fleet))
c2.metric("In alert", int(fleet["alert"].sum()))
c3.metric("Mode", "Failure prediction" if pred.has_labels else "Anomaly only")

st.subheader("Fleet, highest risk first")
show = ["machine_id", "t", "alert", "anomaly_pct"] + (["fail_prob", "rul_pred"] if pred.has_labels else [])
view = fleet[show].rename(columns={"machine_id": "Machine", "t": "Step", "alert": "Alert",
                                   "anomaly_pct": "Anomaly percentile", "fail_prob":
                                   f"P(fail within {pred.horizon})", "rul_pred": "Predicted remaining steps"})
st.dataframe(view.round(2), hide_index=True, use_container_width=True, height=300)

machine = st.selectbox("Machine", fleet["machine_id"].tolist())
m = scored[scored["machine_id"] == machine].sort_values("t")
row = m.iloc[-1]

left, right = st.columns([3, 2])
with left:
    fig = go.Figure()
    if pred.has_labels:
        fig.add_scatter(x=m["t"], y=m["fail_prob"], name=f"P(fail within {pred.horizon})")
        fig.add_hline(y=pred.threshold, line_dash="dash", annotation_text="alert threshold")
        fig.update_yaxes(range=[0, 1], title="probability")
    else:
        fig.add_scatter(x=m["t"], y=m["anomaly_pct"], name="anomaly percentile")
        fig.update_yaxes(range=[0, 101], title="percentile vs healthy")
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="step")
    st.plotly_chart(fig, use_container_width=True)
    drivers = pred.drivers(row)
    st.markdown("**Largest moves from this machine's own baseline** (typical healthy variation = 1)")
    st.dataframe(pd.DataFrame(drivers), hide_index=True)
    sensor = st.selectbox("Sensor trend", pred.sensors, index=pred.sensors.index(drivers[0]["sensor"]))
    tf = go.Figure(go.Scatter(x=m["t"], y=m[f"{sensor}__mean"], name=f"{sensor} (rolling mean)"))
    tf.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="step", yaxis_title=sensor)
    st.plotly_chart(tf, use_container_width=True)

with right:
    st.markdown("**AI explanation**")
    st.caption(f"Provider: `{llm.provider_name()}` (set LLM_PROVIDER in .env)")
    notes = st.text_area("Maintenance notes for this machine (optional)", height=80)
    if st.button("Explain this machine"):
        facts = build_facts(pred, scored, machine, notes or None)
        with st.spinner("Asking the AI..."):
            r = llm.explain(facts)
        if r["error"]:
            st.info(f"AI explanation unavailable: {r['error']}")
        else:
            st.markdown(r["text"])
            if r["unsupported_numbers"]:
                st.error("These numbers are not in the model's output and may be invented: "
                         + ", ".join(r["unsupported_numbers"]))
        with st.expander("Exact facts sent to the AI"):
            st.json(facts)
