"""Operator view: which machine is at risk, how soon, why, what to check, and log what was found."""
from __future__ import annotations

import copy
import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import feedback, llm
from .data import DataSpec, load_cmapss_fd001, to_canonical
from .models import Predictor
from .pipeline import ARTIFACTS, build_facts, fleet_status
from .settings import SiteSettings, site_dir

DEMO = "Demo: NASA turbofan test engines"
SITE = "Site equipment"


def site_model_path():
    return site_dir() / "model.joblib"


@st.cache_resource
def _load_model(path: str, mtime: float) -> Predictor:
    return Predictor.load(path)


@st.cache_data
def _demo_data():
    _, test = load_cmapss_fd001()
    return test.drop(columns="rul")  # the dashboard must not see true remaining life


def _site_readings(site: SiteSettings) -> tuple[pd.DataFrame | None, str]:
    spec_kw = {k: v for k, v in (site.data_spec or {}).items()
               if k not in {"run_to_failure", "rul_col", "failed_col"}}
    spec = DataSpec(**spec_kw)
    up = st.sidebar.file_uploader("Latest readings (CSV, same columns as the training data)", type="csv")
    if up is not None:
        raw, label = pd.read_csv(io.BytesIO(up.getvalue())), f"uploaded file {up.name}"
    else:
        path = site_dir() / "training.csv"
        if not path.exists():
            return None, ""
        raw, label = pd.read_csv(path), "the saved training data (upload latest readings to score current data)"
    try:
        return to_canonical(raw, spec), label
    except Exception as e:
        st.error(f"Could not read the readings: {e}")
        return None, ""


def render() -> None:
    site = SiteSettings.load()
    has_site = site is not None and site.data_spec and site_model_path().exists()
    choices = ([SITE] if has_site else []) + [DEMO]
    source_label = st.sidebar.radio("Equipment", choices)

    if source_label == SITE:
        pred = _load_model(str(site_model_path()), site_model_path().stat().st_mtime)
        df, data_label = _site_readings(site)
        if df is None:
            st.info("No readings yet. Upload the latest readings in the sidebar.")
            return
        source, equipment, unit = "site", site.equipment_type, f"{site.sample_unit} (one row = {site.sample_interval:g} {site.sample_unit})"
        descriptions = site.sensor_descriptions or {}
        st.caption(f"Scoring {data_label}.")
        if pred.horizon != site.horizon_steps:
            st.error(f"The model was trained for a {pred.horizon}-step warning window, but the settings say "
                     f"{site.horizon_steps}. Failure predictions are hidden until an admin retrains. "
                     "Showing anomaly detection only.")
            pred = copy.copy(pred)
            pred.has_labels = False
    else:
        path = ARTIFACTS / "model_fd001.joblib"
        if not path.exists():
            st.error("No demo model yet. Run `python scripts/evaluate.py` first.")
            return
        pred = _load_model(str(path), path.stat().st_mtime)
        df, source, equipment, unit, descriptions = _demo_data(), "demo-cmapss", "turbofan engine (NASA simulation)", "cycles", {}
        if not has_site:
            st.info("No site equipment is set up yet. An admin can do that under Admin setup.")

    if not pred.has_labels and pred.mode_reason:
        st.warning(pred.mode_reason)

    scored = pred.predict(df)
    fleet = fleet_status(pred, scored)

    c1, c2, c3 = st.columns(3)
    c1.metric("Machines", len(fleet))
    c2.metric("In alert", int(fleet["alert"].sum()))
    c3.metric("Mode", "Failure prediction" if pred.has_labels else "Anomaly only")

    st.subheader("Fleet, highest risk first")
    show = ["machine_id", "t", "alert", "anomaly_pct"] + (["fail_prob", "rul_pred"] if pred.has_labels else [])
    view = fleet[show].rename(columns={"machine_id": "Machine", "t": "Step", "alert": "Alert",
                                       "anomaly_pct": "Anomaly percentile",
                                       "fail_prob": f"P(fail within {pred.horizon} steps)",
                                       "rul_pred": "Predicted remaining steps"})
    st.dataframe(view.round(2), hide_index=True, use_container_width=True, height=280)

    machine = st.selectbox("Machine", fleet["machine_id"].tolist())
    m = scored[scored["machine_id"] == machine].sort_values("t")
    row = m.iloc[-1]
    past = feedback.list_feedback(source, machine)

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
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), xaxis_title=f"step ({unit})")
        st.plotly_chart(fig, use_container_width=True)
        drivers = pred.drivers(row)
        st.markdown("**Largest moves from this machine's own baseline** (typical healthy variation = 1)")
        st.dataframe(pd.DataFrame(drivers), hide_index=True)
        sensor = st.selectbox("Sensor trend", pred.sensors, index=pred.sensors.index(drivers[0]["sensor"]))
        tf = go.Figure(go.Scatter(x=m["t"], y=m[f"{sensor}__mean"], name=f"{sensor} (rolling mean)"))
        tf.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="step",
                         yaxis_title=descriptions.get(sensor) or sensor)
        st.plotly_chart(tf, use_container_width=True)

    with right:
        st.markdown("**AI explanation**")
        cfg = llm.current_config()
        st.caption(f"AI: {llm.PROVIDER_LABELS.get(cfg['provider'], cfg['provider'])}"
                   + (f", model `{cfg['model']}`" if cfg["model"] else ""))
        notes = st.text_area("Notes for the AI about this machine (optional)", height=70)
        if st.button("Explain this machine"):
            history = [{"step": int(r.step), "outcome": feedback.OUTCOMES[r.outcome],
                        "found": r.failure_mode or None, "action": r.action_taken or None}
                       for r in past.head(3).itertuples()]
            facts = build_facts(pred, scored, machine, notes or None, descriptions, equipment, unit, history)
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

        st.markdown("**Log what happened**")
        st.caption("This becomes the site's failure record. Confirmed failures are used when the model is retrained.")
        with st.form(f"feedback-{source}-{machine}", clear_on_submit=True):
            outcome = st.radio("Result", list(feedback.OUTCOMES), format_func=feedback.OUTCOMES.get)
            failure_mode = st.text_input("What failed or was found (required unless false alarm)",
                                         placeholder="e.g. worn bearing")
            action = st.text_input("Action taken", placeholder="e.g. bearing replaced")
            inspector = st.text_input("Inspector name")
            fb_notes = st.text_area("Notes", height=60)
            if st.form_submit_button("Save"):
                try:
                    feedback.add_feedback(
                        source=source, machine_id=machine, step=int(row["t"]), outcome=outcome,
                        inspector=inspector, failure_mode=failure_mode, action_taken=action, notes=fb_notes,
                        alert=bool(row["alert"]), fail_prob=row.get("fail_prob"), rul_pred=row.get("rul_pred"),
                        anomaly_pct=row["anomaly_pct"])
                    st.success("Saved.")
                    past = feedback.list_feedback(source, machine)
                except ValueError as e:
                    st.error(str(e))
        if len(past):
            st.dataframe(past[["created_at", "step", "outcome", "failure_mode", "action_taken", "inspector"]],
                         hide_index=True)
