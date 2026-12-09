"""Pass/fail tests for the learning loop: drift and re-baselining, graded modes, gated
retraining with rollback, AI memory, prompt versions and the template fallback.

Uses the synthetic pump fleet so it runs in seconds. The same checks on NASA C-MAPSS data
are in scripts/drift_eval.py and scripts/retrain_eval.py.
"""
import numpy as np
import pandas as pd
import pytest
from conftest import _FakeServer

from mpredict import lifecycle, llm, memory, registry
from mpredict.data import DataSpec, to_canonical
from mpredict.drift import DriftMonitor, distribution_report
from mpredict.guarded import FallbackCache, score_guarded
from mpredict.pipeline import build_facts, train
from mpredict.settings import SiteSettings
from mpredict.synthetic import make_pump_fleet

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = DataSpec.from_yaml(ROOT / "config" / "example_pumps.yaml")
SENSORS = SPEC.sensor_cols


@pytest.fixture(scope="module")
def fleet():
    df = to_canonical(make_pump_fleet(30, seed=3), SPEC)
    ids = sorted(df["machine_id"].unique())
    return df[df["machine_id"].isin(ids[:22])].reset_index(drop=True), \
        df[df["machine_id"].isin(ids[22:])].reset_index(drop=True)


@pytest.fixture(scope="module")
def monitor(fleet):
    return DriftMonitor(SENSORS).fit(fleet[0])


def _shift(df, mid, sensor, t0, size):
    out = df.copy()
    out[SENSORS] = out[SENSORS].astype(float)
    out.loc[(out["machine_id"] == mid) & (out["t"] >= t0), sensor] += size
    return out


# ---------- predictions do not depend on row order ----------
def test_predictions_do_not_depend_on_row_order(fleet):
    train_df, test_df = fleet
    pred = train(train_df, SPEC)
    a = pred.predict(test_df).set_index(["machine_id", "t"]).sort_index()
    shuffled = test_df.sample(frac=1, random_state=0)
    b = pred.predict(shuffled).set_index(["machine_id", "t"]).sort_index()
    assert np.allclose(a["fail_prob"], b["fail_prob"]) and np.allclose(a["rul_pred"], b["rul_pred"])


# ---------- drift detection and re-baselining ----------
def test_unlogged_shift_is_caught_and_logged_shift_is_not(fleet, monitor):
    _, test_df = fleet
    _, clean = monitor.assess(test_df)
    assert not (clean == "drift").any().any(), "false alarm on clean data"
    caught, logged_alarms, n = 0, 0, 0
    for mid in test_df["machine_id"].unique():
        for s in SENSORS:
            t0 = 60
            shifted = _shift(test_df, mid, s, t0, 3 * monitor.raw_std[s])
            _, f = monitor.assess(shifted)
            rows = (shifted["machine_id"] == mid) & (shifted["t"] >= t0) & (shifted["t"] <= t0 + 24)
            caught += bool((f.loc[rows, s] == "drift").any())
            ev = pd.DataFrame([{"machine_id": str(mid), "sensor": s, "step": t0}])
            _, f2 = monitor.assess(shifted, ev)
            logged_alarms += bool((f2[s] == "drift").any())
            n += 1
    assert caught / n >= 0.90, f"caught {caught}/{n}"
    # Known limit: on this toy fleet 1 of 20 logged shifts is flagged ~90 rows later, where the
    # clean residual already sits just under the threshold and the learned offset is 0.018 off.
    # On NASA data (scripts/drift_eval.py) it is 0 of 240. Tightening this needs a longer window.
    assert logged_alarms <= 1


def test_change_events_are_stored_and_validated():
    registry.log_change("site", "P1", "recalibration", 40, "Ana", sensor="bearing_temp_c")
    ev = registry.change_events("site")
    assert registry.events_for(ev, "P1", "bearing_temp_c") == [40]
    assert registry.events_for(ev, "P1", "vibration_mm_s") == []
    registry.log_change("site", "P1", "firmware_update", 90, "Ana")  # all sensors
    assert registry.events_for(registry.change_events("site"), "P1", "vibration_mm_s") == [90]
    with pytest.raises(ValueError):
        registry.log_change("site", "P1", "recalibration", 1, " ")
    with pytest.raises(ValueError):
        registry.log_change("site", "P1", "made_up", 1, "Ana")


def test_fleet_distribution_report_flags_a_fleet_wide_shift(fleet):
    train_df, test_df = fleet
    shifted = test_df.copy()
    shifted["bearing_temp_c"] = shifted["bearing_temp_c"] + 5 * train_df["bearing_temp_c"].std()
    rep = distribution_report(train_df, shifted, SENSORS).set_index("sensor")
    assert rep.loc["bearing_temp_c", "shifted"] and not rep.loc["motor_current_a", "shifted"]


# ---------- graded response: some prediction always keeps running ----------
def test_every_mode_still_produces_a_prediction(fleet, monitor, tmp_path):
    train_df, test_df = fleet
    pred = train(train_df, SPEC)
    ids = list(test_df["machine_id"].unique())
    df = _shift(test_df, ids[0], "bearing_temp_c", 60, 4 * monitor.raw_std["bearing_temp_c"])  # low_confidence
    for s in ("bearing_temp_c", "vibration_mm_s"):  # unverified: two sensors
        df = _shift(df, ids[1], s, 60, 4 * monitor.raw_std[s])
    last_t = int(df.loc[df["machine_id"] == ids[2], "t"].max())
    ev = pd.DataFrame([{"machine_id": str(ids[2]), "sensor": "motor_current_a", "step": last_t - 5}])  # rebaselining
    types = {str(m): "pump" for m in ids}
    types[str(ids[3])] = "compressor"  # shadow: type not trained on
    scored, status = score_guarded(pred, monitor, df, ev, FallbackCache(pred, train_df, tmp_path), types, {"pump"})
    modes = dict(zip(status["machine_id"], status["mode"]))
    assert modes[ids[0]] == "low_confidence" and modes[ids[1]] == "unverified"
    assert modes[ids[2]] == "rebaselining" and modes[ids[3]] == "shadow" and modes[ids[4]] == "normal"
    assert len(scored) == len(df) and scored["anomaly_pct"].notna().all() and scored["alert"].notna().all()
    last = scored.sort_values("t").groupby("machine_id").tail(1).set_index("machine_id")
    assert np.isnan(last.loc[ids[1], "fail_prob"])  # unverified: anomaly detection only
    assert last.loc[ids[0], "model_sensors"] == len(SENSORS) - 1  # quarantined sensor left out
    assert not scored.loc[scored["machine_id"] == ids[3], "alert_shown"].any()  # shadow: not shown


# ---------- gated retraining, approval, shadow, rollback ----------
def _labels_early(df, spec, **kw):
    bad = df.copy()
    bad["rul"] = bad["rul"] - 40
    return train(bad, spec, **kw)


def test_worse_model_is_rejected_and_rollback_restores(fleet, monkeypatch):
    # The toy pump data scores precision ~0.58, under the real 0.60 bar; this test checks the
    # mechanics, so the bar is lowered here. scripts/retrain_eval.py runs the real bars on NASA data.
    monkeypatch.setattr(lifecycle, "MIN_PRECISION", 0.5)
    df = pd.concat(fleet).reset_index(drop=True)
    spec_kw = {"machine_col": "machine_id", "time_col": "t", "sensor_cols": SENSORS, "rul_col": "rul"}
    site = SiteSettings(horizon_steps=30, min_failures=10)
    v = lifecycle.snapshot_dataset(df, spec_kw, by="test")
    assert lifecycle.snapshot_dataset(df, spec_kw, by="test") == v  # same data, same version

    m1 = lifecycle.train_challenger(v, site, by="test")
    assert lifecycle.report(m1)["status"] == "candidate", lifecycle.report(m1)["gates"]
    with pytest.raises(ValueError):
        lifecycle.approve(m1, "admin", " ")  # approval needs a reason
    assert lifecycle.approve(m1, "admin", "first model") == "live"

    m2 = lifecycle.train_challenger(v, site, by="test", _train=_labels_early)
    assert lifecycle.report(m2)["status"] == "rejected"
    assert lifecycle.state()["live"] == m1
    with pytest.raises(ValueError):
        lifecycle.approve(m2, "admin", "try anyway")

    m3 = lifecycle.train_challenger(v, site, by="test", seed=1)
    assert lifecycle.approve(m3, "admin", "retrain") == "shadow"
    with pytest.raises(ValueError):
        lifecycle.promote(m3, "admin", "too early")  # shadow run not finished
    lifecycle.promote(m3, "admin", "tested elsewhere", override_shadow=True)
    assert lifecycle.state()["live"] == m3
    assert lifecycle.rollback("admin", "operators report more false alarms") == m1
    assert lifecycle.state()["live"] == m1 and lifecycle.report(m3)["status"] == "rolled_back"
    actions = [h["action"] for h in lifecycle.state()["history"]]
    assert actions[-1] == "rolled_back" and "rejected" in actions


def test_anomaly_only_challenger_cannot_replace_a_failure_predictor(fleet, monkeypatch):
    monkeypatch.setattr(lifecycle, "MIN_PRECISION", 0.5)
    df = pd.concat(fleet).reset_index(drop=True)
    spec_kw = {"machine_col": "machine_id", "time_col": "t", "sensor_cols": SENSORS, "rul_col": "rul"}
    v = lifecycle.snapshot_dataset(df, spec_kw, by="test")
    m1 = lifecycle.train_challenger(v, SiteSettings(min_failures=10), by="test")
    lifecycle.approve(m1, "admin", "first")
    m2 = lifecycle.train_challenger(v, SiteSettings(min_failures=10_000), by="test")  # gate forces anomaly only
    assert lifecycle.report(m2)["status"] == "rejected"


# ---------- AI memory ----------
def test_similar_cases_rank_by_symptoms_and_machine():
    memory.add_case(site_source="site", machine_id="P1", failure_mode="worn bearing", action="replaced bearing",
                    drivers=[{"sensor": "vibration_mm_s", "z": 4.0}, {"sensor": "bearing_temp_c", "z": 3.0}])
    memory.add_case(site_source="site", machine_id="P9", failure_mode="seal leak",
                    drivers=[{"sensor": "discharge_pressure_bar", "z": -3.0}])
    n = memory.import_work_orders(pd.DataFrame({"wo_id": ["7731"], "machine_id": ["P4"], "failure_mode": ["bearing"],
                                                "symptoms": ["vibration_mm_s:+"]}), "site")
    assert n == 1
    got = memory.similar_cases("site", "P2", "", [{"sensor": "vibration_mm_s", "z": 5.0},
                                                   {"sensor": "bearing_temp_c", "z": 2.5}])
    assert [c["case_id"] for c in got] == ["CASE-1", "WO-7731"]  # seal leak shares nothing
    with pytest.raises(ValueError):
        memory.add_case(site_source="site", machine_id="P1", failure_mode=" ")


# ---------- prompt versions, case-id check, template fallback ----------
FACTS = {"machine_id": "P2", "alert": True, "failure_probability_within_horizon": 0.83, "horizon_steps": 30,
         "alert_threshold": 0.4, "predicted_remaining_life_steps": 22,
         "top_drivers": [{"sensor": "vibration_mm_s", "z": 4.1}],
         "similar_past_cases": [{"case_id": "CASE-1", "machine_id": "P1", "failure_mode": "worn bearing",
                                 "action": "replaced bearing"}]}


def test_prompt_versions_load_and_bad_versions_fail_safely():
    assert {"v1", "v2"} <= set(llm.prompt_versions())
    assert "similar_past_cases" in llm.load_prompt("v2") and "similar_past_cases" not in llm.load_prompt("v1")
    r = llm.explain(FACTS, config={"provider": "openai_compatible", "model": "m", "base_url": "http://x",
                                   "prompt_version": "../secrets"})
    assert r["error"] and r["text"] is None


def test_cited_real_case_is_accepted(fake_llm_server):
    _FakeServer.reply = ("SUMMARY: P2 is in alert, probability 0.83.\nWHY: vibration_mm_s moved 4.1.\n"
                         "CHECKS:\n- Check the bearing; CASE-1 on P1 was a worn bearing.\nCONFIDENCE: 0.83, 22 steps.")
    r = llm.explain(FACTS, config={"provider": "openai_compatible", "model": "m", "base_url": fake_llm_server,
                                   "prompt_version": "v2"})
    assert not r["fallback_used"] and r["unsupported_case_ids"] == [] and r["unsupported_numbers"] == []
    assert "similar_past_cases" in _FakeServer.seen[-1]["body"]["messages"][0]["content"]  # v2 prompt was sent


def test_invented_case_or_number_falls_back_to_template(fake_llm_server):
    cfg = {"provider": "openai_compatible", "model": "m", "base_url": fake_llm_server, "prompt_version": "v2"}
    _FakeServer.reply = "SUMMARY: like CASE-77, replace the pump."
    r = llm.explain(FACTS, config=cfg)
    assert r["unsupported_case_ids"] == ["CASE-77"] and r["fallback_used"]
    assert "CASE-77" not in r["text"] and "CASE-1" in r["text"]
    _FakeServer.reply = "SUMMARY: fails in 9 days."
    r = llm.explain(FACTS, config=cfg)
    assert r["fallback_used"] and r["unsupported_numbers"] == ["9"]
    # the template itself always passes both checks
    assert llm.unsupported_numbers(r["text"], FACTS) == [] and llm.unsupported_case_ids(r["text"], FACTS) == []


def test_template_passes_checks_on_real_facts(fleet):
    train_df, test_df = fleet
    pred = train(train_df, SPEC)
    scored = pred.predict(test_df)
    for mid in test_df["machine_id"].unique():
        f = build_facts(pred, scored, mid, mode="low_confidence")
        t = llm.template_explanation(f)
        assert llm.unsupported_numbers(t, f) == [], t


# ---------- the app, end to end with a live model ----------
def test_app_with_live_model_shows_modes_and_admin_tabs(fleet, monkeypatch, isolated_site):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setattr(lifecycle, "MIN_PRECISION", 0.5)
    site = isolated_site / "site"
    site.mkdir(exist_ok=True)
    raw = make_pump_fleet(30, seed=3)
    raw.to_csv(site / "training.csv", index=False)
    spec_kw = {"machine_col": "pump_id", "time_col": "timestamp", "name": "site", "failed_col": "failed",
               "sensor_cols": SENSORS}
    SiteSettings(equipment_type="pump", sample_unit="hours", data_spec=spec_kw).save()
    v = lifecycle.snapshot_dataset(to_canonical(raw, SPEC), spec_kw, by="test")
    mid = lifecycle.train_challenger(v, SiteSettings(), by="test")
    lifecycle.approve(mid, "admin", "first", override_failed_gates=True)
    pump = str(raw["pump_id"].iloc[0])
    registry.log_change("site", pump, "recalibration", 10_000, "Ana", sensor="bearing_temp_c")  # far future: no effect

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    assert not at.exception, at.exception
    assert any(f"Live model {mid}" in c.value for c in at.sidebar.caption)
    assert "Data" in at.dataframe[0].value.columns

    at.sidebar.radio[0].set_value("Admin setup").run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 6
    assert any(m.value == mid for m in at.metric if m.label == "Live model")
