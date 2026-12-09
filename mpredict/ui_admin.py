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

from . import feedback, lifecycle, llm, memory, registry
from .data import DataSpec, quality_report, to_canonical
from .pipeline import count_failures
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
    st.caption("Saving trains a new model version. It goes live only after it passes the automatic checks "
               "and you approve it under Model versions.")
    who = st.text_input("Your name (recorded with the new version)", key="train-by")

    if st.button("Save settings and train a new version", type="primary"):
        if not who.strip():
            st.error("Enter your name first.")
            return
        site_dir().mkdir(parents=True, exist_ok=True)
        raw.to_csv(saved, index=False)
        site.data_spec = spec_kw
        site.sensor_descriptions = {r.sensor: r.description for r in desc.itertuples() if str(r.description).strip()}
        site.save()
        with st.spinner("Training and checking against the frozen test machines..."):
            try:
                version = lifecycle.snapshot_dataset(labelled, spec_kw, by=who)
                mid = lifecycle.train_challenger(version, site, by=who, types=registry.machine_types("site"))
            except Exception as e:
                st.error(f"Training failed, no model version was created: {e}")
                return
        rep = lifecycle.report(mid)
        msg = f"Trained {mid} on dataset {version}. {rep['mode_reason']}"
        (st.success if rep["status"] == "candidate" else st.error)(
            msg + (" It passed the automatic checks: approve it under Model versions." if rep["status"] == "candidate"
                   else " It failed an automatic check and was rejected: see Model versions."))


def _gates_table(rep: dict) -> None:
    st.dataframe(pd.DataFrame(rep["gates"])[["n", "gate", "status", "detail"]], hide_index=True,
                 use_container_width=True)


def _models_tab() -> None:
    stt = lifecycle.state()
    c = st.columns(2)
    c[0].metric("Live model", stt["live"] or "none")
    c[1].metric("In shadow run", stt["shadow"] or "none")
    reasons = lifecycle.retrain_reasons()
    if reasons:
        st.info("Retraining is suggested: " + "; ".join(reasons) + ".")
    models = lifecycle.list_models()
    if not models:
        st.info("No model versions yet. Train one under Equipment and model.")
        return
    st.dataframe(pd.DataFrame([{"model": m["model"], "status": m["status"], "dataset": m["dataset"],
                                "created": m["created_at"], "by": m["by"],
                                "recall": m["challenger_metrics"].get("recall"),
                                "precision": m["challenger_metrics"].get("precision"),
                                "median warning (steps)": m["challenger_metrics"].get("median_lead")}
                               for m in reversed(models)]).round(3), hide_index=True, use_container_width=True)
    mid = st.selectbox("Model version", [m["model"] for m in reversed(models)])
    rep = lifecycle.report(mid)
    st.write(f"**{mid}**: {rep['status']}. {rep['mode_reason']}")
    if rep.get("warning"):
        st.warning(rep["warning"])
    _gates_table(rep)
    who = st.text_input("Your name", key="model-by")
    why = st.text_input("Reason (recorded)", key="model-why")
    b = st.columns(4)
    try:
        if rep["status"] == "candidate" and b[0].button("Approve"):
            st.success(f"{mid} is now {lifecycle.approve(mid, who, why)}.")
        if rep["status"] == "rejected" and stt["live"] is None and b[0].button("Approve anyway (no model is live yet)"):
            st.success(f"{mid} is now {lifecycle.approve(mid, who, why, override_failed_gates=True)}.")
        if rep["status"] in ("candidate", "shadow") and b[1].button("Reject"):
            lifecycle.reject(mid, who, why)
            st.success(f"{mid} rejected.")
        if rep["status"] == "shadow":
            chk = lifecycle.shadow_check(mid)
            st.caption(f"Shadow run until {rep['shadow_until']}. {chk['detail']}.")
            if b[2].button("Promote to live"):
                lifecycle.promote(mid, who, why)
                st.success(f"{mid} is live.")
            if b[3].button("End shadow early and promote"):
                lifecycle.promote(mid, who, why, override_shadow=True)
                st.success(f"{mid} is live.")
        if stt["live"] and st.button("Roll back to the previous live model"):
            st.success(f"{lifecycle.rollback(who, why)} is live again.")
    except ValueError as e:
        st.error(str(e))
    with st.expander("History"):
        st.dataframe(pd.DataFrame(stt["history"]), hide_index=True)


def _machines_tab() -> None:
    st.markdown("**Machine types.** A machine whose type was not in the training data runs in shadow: "
                "its alerts are logged but not shown until a model trained with that type is approved.")
    with st.form("register-machine", clear_on_submit=True):
        c = st.columns(2)
        mid = c[0].text_input("Machine id")
        mtype = c[1].text_input("Machine type", placeholder="e.g. pump-model-A")
        if st.form_submit_button("Save machine type"):
            try:
                registry.register_machine("site", mid.strip(), mtype)
                st.success("Saved.")
            except ValueError as e:
                st.error(str(e))
    types = registry.machine_types("site")
    if types:
        st.dataframe(pd.DataFrame(types.items(), columns=["machine", "type"]), hide_index=True)
    st.markdown("**Logged changes** (sensor swaps, recalibrations, firmware updates). A logged change is "
                f"re-baselined over {registry.REBASELINE_STEPS} rows instead of raising a drift alarm. "
                "Operators log changes from the operator view.")
    ev = registry.change_events("site")
    st.dataframe(ev, hide_index=True)


def _memory_tab(site: SiteSettings) -> None:
    st.markdown("**AI memory.** Confirmed findings logged by operators become cases. The AI is shown the most "
                "similar past cases and may cite them by id; an id it invents makes the app show a fixed-template "
                "explanation instead.")
    up = st.file_uploader("Import past work orders (CSV: wo_id, machine_id, failure_mode; optional action, "
                          "symptoms like 's7:+;s12:-')", type="csv", key="wo-upload")
    if up is not None and st.button("Import work orders"):
        try:
            n = memory.import_work_orders(pd.read_csv(io.BytesIO(up.getvalue())), "site",
                                          registry.machine_types("site"))
            st.success(f"Imported {n} work orders.")
        except ValueError as e:
            st.error(str(e))
    st.dataframe(memory.list_cases("site"), hide_index=True)
    st.markdown("**Prompt version.** Compare versions with `python scripts/prompt_eval.py` before switching.")
    versions = llm.prompt_versions()
    v = st.selectbox("Prompt used for explanations", versions,
                     index=versions.index(site.prompt_version) if site.prompt_version in versions else 0)
    with st.expander("Show prompt"):
        st.code(llm.load_prompt(v), language=None)
    if st.button("Save prompt version"):
        site.prompt_version = v
        site.save()
        st.success(f"Explanations now use prompt {v}.")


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
            if r["fallback_used"]:
                st.error("The AI's text failed the check (invented: "
                         + ", ".join(r["unsupported_numbers"] + r["unsupported_case_ids"])
                         + "). Operators would see the fixed-template text instead. The AI wrote:")
                st.text(r["llm_text_rejected"])
            else:
                st.markdown(r["text"])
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
    t1, t2, t3, t4, t5, t6 = st.tabs(["Equipment and model", "Model versions", "Machines and changes",
                                      "AI provider", "AI memory and prompts", "Inspection records"])
    with t1:
        _equipment_tab(site)
    with t2:
        _models_tab()
    with t3:
        _machines_tab()
    with t4:
        _provider_tab(SiteSettings.load() or site)
    with t5:
        _memory_tab(SiteSettings.load() or site)
    with t6:
        _feedback_tab()
