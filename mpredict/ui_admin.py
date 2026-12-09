"""Admin setup: equipment, sensors, sample rate, failure-record gate, warning horizon, AI provider.

Streamlit has no real user accounts. The admin password below keeps operators out of this
page on a shared screen; it is not security against someone with access to the server.
"""
from __future__ import annotations

import hmac
import io
import os
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from . import feedback, llm
from .data import DataSpec, quality_report, to_canonical
from .pipeline import count_failures, train
from .settings import KEY_VARS, SiteSettings, secret_source, set_secret, site_dir

UNITS = ["seconds", "minutes", "hours", "days", "cycles"]
LABEL_MODES = ["None (anomaly detection only)", "A column marks the failure row (1/0)",
               "Every machine ran until it failed", "A remaining-life column"]


def _unlocked() -> bool:
    pw = os.getenv("ADMIN_PASSWORD", "")
    if not pw:
        st.warning("No admin password is set, so anyone with this page can change settings.")
        with st.form("set-admin-pw"):
            new = st.text_input("Set an admin password", type="password")
            if st.form_submit_button("Set password") and new:
                set_secret("ADMIN_PASSWORD", new)
                st.session_state["admin_ok"] = True
                st.success("Password set.")
        return True
    if st.session_state.get("admin_ok"):
        return True
    entered = st.text_input("Admin password", type="password")
    if entered and hmac.compare_digest(entered.encode(), pw.encode()):
        st.session_state["admin_ok"] = True
        return True
    if entered:
        st.error("Wrong password.")
    return False


def _mapping(raw: pd.DataFrame, prev: dict) -> dict:
    cols = list(raw.columns)

    def idx(name, fallback):
        return cols.index(name) if name in cols else fallback

    machine_col = st.selectbox("Machine id column", cols, index=idx(prev.get("machine_col"), 0))
    time_col = st.selectbox("Time column", cols, index=idx(prev.get("time_col"), min(1, len(cols) - 1)))
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(raw[c]) and c not in (machine_col, time_col)]
    default_sensors = [c for c in prev.get("sensor_cols", []) if c in numeric] or numeric
    prev_mode = (1 if prev.get("failed_col") else 2 if prev.get("run_to_failure") else 3 if prev.get("rul_col") else 0)
    mode = st.selectbox("Failure records in this file", LABEL_MODES, index=prev_mode)
    spec = {"machine_col": machine_col, "time_col": time_col, "name": "site"}
    others = [c for c in cols if c not in (machine_col, time_col)]
    if mode == LABEL_MODES[1]:
        spec["failed_col"] = st.selectbox("Failure column", others, index=others.index(prev["failed_col"])
                                          if prev.get("failed_col") in others else 0)
    elif mode == LABEL_MODES[2]:
        spec["run_to_failure"] = True
    elif mode == LABEL_MODES[3]:
        spec["rul_col"] = st.selectbox("Remaining-life column", others, index=others.index(prev["rul_col"])
                                       if prev.get("rul_col") in others else 0)
    label_cols = {spec.get("failed_col"), spec.get("rul_col")}
    spec["sensor_cols"] = st.multiselect("Sensor columns", [c for c in numeric if c not in label_cols],
                                         default=[c for c in default_sensors if c not in label_cols])
    return spec


def _equipment_tab(site: SiteSettings) -> None:
    site.equipment_type = st.text_input("Equipment type", site.equipment_type, placeholder="e.g. centrifugal pump")
    c1, c2 = st.columns(2)
    site.sample_interval = c1.number_input("One row (reading) every", min_value=0.001,
                                           value=float(site.sample_interval))
    site.sample_unit = c2.selectbox("Unit", UNITS, index=UNITS.index(site.sample_unit) if site.sample_unit in UNITS else 4)

    saved = site_dir() / "training.csv"
    up = st.file_uploader("Training data: CSV, one row per machine per reading, with failure records if you have them",
                          type="csv")
    if up is not None:
        raw = pd.read_csv(io.BytesIO(up.getvalue()))
    elif saved.exists():
        raw = pd.read_csv(saved)
        st.caption(f"Using the saved training data ({len(raw):,} rows). Upload a file to replace it.")
    else:
        st.info("Upload training data to continue.")
        return

    spec_kw = _mapping(raw, site.data_spec or {})
    if not spec_kw["sensor_cols"]:
        st.error("Pick at least one sensor column.")
        return
    try:
        spec = DataSpec(**spec_kw)
        df = to_canonical(raw, spec)
    except Exception as e:
        st.error(f"Could not read the data with this mapping: {e}")
        return

    st.markdown("**Sensor descriptions** (optional, shown to the AI so it doesn't guess what a sensor measures)")
    desc = pd.DataFrame({"sensor": spec.sensor_cols,
                         "description": [site.sensor_descriptions.get(s, "") for s in spec.sensor_cols]})
    desc = st.data_editor(desc, hide_index=True, disabled=["sensor"], key="sensor-desc")
    with st.expander("Data quality"):
        st.dataframe(quality_report(df, spec.sensor_cols), hide_index=True)

    st.markdown("**Failure records: go/no-go gate for failure prediction**")
    confirmed = feedback.confirmed_failures("site")
    labelled = feedback.apply_feedback_labels(df, confirmed)
    n_file, n_all = count_failures(df), count_failures(labelled)
    site.min_failures = int(st.number_input("Minimum recorded failures to switch on failure prediction",
                                            min_value=1, value=int(site.min_failures)))
    if site.min_failures < 10:
        st.warning("Below about 10 failures, failure-prediction scores are mostly luck.")
    mode = "failure prediction" if n_all >= site.min_failures else "anomaly detection only"
    st.write(f"Failures in the file: **{n_file}**. Confirmed by operators: **{n_all - n_file}**. "
             f"Result: **{mode}**.")
    st.caption("Faults found and repaired at inspection don't count: the repair hides when the machine "
               "would have failed.")

    st.markdown("**Warning horizon**")
    site.horizon_steps = int(st.number_input("Warn this many rows (steps) before failure", min_value=1,
                                             value=int(site.horizon_steps)))
    st.caption(f"= {site.horizon_steps * site.sample_interval:g} {site.sample_unit}. The model is trained for this "
               "window, so saving a change retrains it.")
    model_path = site_dir() / "model.joblib"

    if st.button("Save settings and retrain", type="primary"):
        with st.spinner("Training..."):
            try:
                pred = train(labelled, spec, horizon=site.horizon_steps, min_failures=site.min_failures)
            except Exception as e:
                st.error(f"Training failed, nothing was saved: {e}")
                return
        site_dir().mkdir(parents=True, exist_ok=True)
        raw.to_csv(saved, index=False)
        pred.save(model_path)
        site.data_spec = spec_kw
        site.sensor_descriptions = {r.sensor: r.description for r in desc.itertuples() if str(r.description).strip()}
        site.save()
        st.success(f"Saved and retrained. {pred.mode_reason}")
        st.caption("The model was trained on all of this data; its accuracy on your equipment is not yet measured. "
                   "Hold out whole machines and adapt scripts/evaluate.py before relying on it.")


def _provider_tab(site: SiteSettings) -> None:
    keys = list(llm.PROVIDER_LABELS)
    provider = st.selectbox("AI provider", keys, index=keys.index(site.llm_provider) if site.llm_provider in keys else 0,
                            format_func=llm.PROVIDER_LABELS.get)
    st.caption("The AI only explains the model's alerts. It never raises or clears an alert, and every number "
               "it writes is checked against the model's output. Machine data in the explanation request is "
               "sent to this provider; a local model keeps it on your network.")
    base_url = ""
    if provider == "openai_compatible":
        presets = list(llm.OPENAI_COMPATIBLE_PRESETS) + ["Other URL"]
        current = next((k for k, v in llm.OPENAI_COMPATIBLE_PRESETS.items() if v == site.llm_base_url),
                       "Other URL" if site.llm_base_url else presets[0])
        preset = st.selectbox("Server", presets, index=presets.index(current))
        default = llm.OPENAI_COMPATIBLE_PRESETS.get(preset, site.llm_base_url)
        base_url = st.text_input("Server URL (base URL)", value=default if preset != "Other URL" else site.llm_base_url)
    model_hint = {"anthropic": "claude-opus-5-5", "gemini": "gemini-flash-latest",
                  "openai": "required: a current model id", "openai_compatible": "required, e.g. llama3.1:8b"}
    model = ""
    if provider != "none":
        model = st.text_input("Model name", value=site.llm_model if provider == site.llm_provider else "",
                              placeholder=model_hint.get(provider, ""))

    key_var = KEY_VARS.get(provider)
    new_key, remove_key = "", False
    if key_var:
        st.write(f"API key ({key_var}): **{secret_source(key_var)}**")
        if provider == "openai_compatible":
            st.caption("Local servers such as Ollama or LM Studio need no key.")
        new_key = st.text_input("New key (leave empty to keep the current one)", type="password")
        remove_key = st.checkbox("Remove the stored key")
        host = urlparse(base_url).hostname or ""
        if base_url.startswith("http://") and host not in {"localhost", "127.0.0.1", "::1"}:
            st.warning("This URL is not encrypted (http). A key sent to it can be read on the network.")

    cfg = {"provider": provider, "model": model.strip(), "base_url": base_url.strip()}
    c1, c2 = st.columns(2)
    if c1.button("Save AI settings", type="primary"):
        try:
            site.llm_provider, site.llm_model, site.llm_base_url = provider, model.strip(), base_url.strip()
            site.save()
            if key_var and new_key:
                set_secret(key_var, new_key)
            elif key_var and remove_key:
                set_secret(key_var, None)
            st.success("AI settings saved. The key is stored in .secrets.env, which git ignores.")
        except ValueError as e:
            st.error(str(e))
    if c2.button("Test the AI"):
        sample = {"machine_id": "TEST-1", "alert": True, "failure_probability_within_horizon": 0.91,
                  "horizon_steps": 30, "predicted_remaining_life_steps": 12,
                  "top_drivers": [{"sensor": "vibration_mm_s", "current_avg": 5.1, "change_vs_baseline": 2.9, "z": 6.4}]}
        if new_key:
            cfg["api_key"] = new_key  # test the key just typed, without saving it
        with st.spinner("Calling the AI..."):
            r = llm.explain(sample, config=cfg)
        if r["error"]:
            st.error(f"Failed: {r['error']}")
        else:
            st.success("The AI answered.")
            st.markdown(r["text"])
            if r["unsupported_numbers"]:
                st.error(f"Invented numbers found: {', '.join(r['unsupported_numbers'])}")
            else:
                st.caption("Number check passed: every number came from the test facts.")


def _feedback_tab() -> None:
    s = feedback.summary("site")
    c = st.columns(5)
    c[0].metric("Records", s["records"])
    c[1].metric("Failures confirmed", s["failures_confirmed"])
    c[2].metric("Faults found at inspection", s["faults_found"])
    c[3].metric("False alarms", s["false_alarms"])
    p = s["alert_precision_from_feedback"]
    c[4].metric("Inspected alerts that were real", "n/a" if p is None else f"{100 * p:.0f}%")
    st.caption("Only inspected alerts count, so the last figure is a rough guide. Only confirmed failures "
               "count towards the failure-record gate on the next retrain.")
    fb = feedback.list_feedback("site")
    st.dataframe(fb, hide_index=True)
    if len(fb):
        st.download_button("Download as CSV", fb.to_csv(index=False), "inspections.csv", "text/csv")


def render() -> None:
    st.header("Admin setup")
    if not _unlocked():
        return
    site = SiteSettings.load() or SiteSettings()
    t1, t2, t3 = st.tabs(["Equipment and model", "AI provider", "Inspection records"])
    with t1:
        _equipment_tab(site)
    with t2:
        _provider_tab(SiteSettings.load() or site)
    with t3:
        _feedback_tab()
