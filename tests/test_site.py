"""Tests for admin settings, key storage, failure gate, horizon, feedback and the OpenAI-compatible adapter."""
import json
import stat
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest

from mpredict import feedback, llm
from mpredict.data import DataSpec, to_canonical
from mpredict.pipeline import count_failures, train
from mpredict.settings import SiteSettings, secret_source, set_secret
from mpredict.synthetic import make_pump_fleet

ROOT = Path(__file__).resolve().parent.parent
PUMP_SPEC = DataSpec.from_yaml(ROOT / "config" / "example_pumps.yaml")


@pytest.fixture(autouse=True)
def isolated_site(tmp_path, monkeypatch):
    monkeypatch.setenv("MP_SITE_DIR", str(tmp_path / "site"))
    monkeypatch.setenv("MP_SETTINGS_FILE", str(tmp_path / "site.yaml"))
    monkeypatch.setenv("MP_SECRETS_FILE", str(tmp_path / ".secrets.env"))
    for v in ["LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY", "ADMIN_PASSWORD"]:
        monkeypatch.delenv(v, raising=False)
    return tmp_path


# ---------- settings and keys ----------
def test_settings_roundtrip_and_no_keys_in_yaml(isolated_site):
    s = SiteSettings(equipment_type="pump", horizon_steps=20, llm_provider="openai_compatible",
                     llm_model="llama3.1:8b", llm_base_url="http://localhost:11434/v1")
    s.save()
    set_secret("LLM_API_KEY", "secret-value-123")
    assert SiteSettings.load() == s
    assert "secret-value-123" not in (isolated_site / "site.yaml").read_text()
    with pytest.raises(ValueError):
        SiteSettings(llm_base_url="https://x.example/v1?api_key=abc").save()


def test_secret_file_is_private_and_values_never_returned(isolated_site):
    set_secret("OPENAI_API_KEY", "sk-test-abc")
    p = isolated_site / ".secrets.env"
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert secret_source("OPENAI_API_KEY") == "secrets file"
    set_secret("OPENAI_API_KEY", None)
    assert secret_source("OPENAI_API_KEY") == "not set"
    with pytest.raises(ValueError):
        set_secret("SOMETHING_ELSE", "x")


def test_site_files_are_git_ignored():
    paths = [".secrets.env", ".env", "config/site.yaml", "data/site/feedback.db", "data/site/training.csv"]
    out = subprocess.run(["git", "check-ignore", *paths], cwd=ROOT, capture_output=True, text=True).stdout
    assert sorted(out.split()) == sorted(paths)


def test_site_settings_choose_the_provider(isolated_site, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert llm.current_config()["provider"] == "gemini"
    SiteSettings(llm_provider="openai_compatible", llm_model="m", llm_base_url="http://h/v1").save()
    assert llm.current_config() == {"provider": "openai_compatible", "model": "m", "base_url": "http://h/v1"}


# ---------- OpenAI-compatible adapter against a fake server ----------
class _FakeServer(BaseHTTPRequestHandler):
    reply = ""
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeServer.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": _FakeServer.reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_llm_server(monkeypatch):
    for v in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    srv = HTTPServer(("127.0.0.1", 0), _FakeServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _FakeServer.seen = []
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compatible_adapter_and_number_check(fake_llm_server):
    _FakeServer.reply = "SUMMARY: high risk, probability 0.91, about 12 steps left. Bearing at 88 C."
    cfg = {"provider": "openai_compatible", "model": "llama3.1:8b", "base_url": fake_llm_server}
    facts = {"failure_probability_within_horizon": 0.91, "predicted_remaining_life_steps": 12}
    r = llm.explain(facts, config=cfg)
    assert r["error"] is None and r["text"].startswith("SUMMARY")
    assert r["unsupported_numbers"] == ["88"]  # the check runs on every provider
    req = _FakeServer.seen[-1]
    assert req["path"] == "/v1/chat/completions" and req["body"]["model"] == "llama3.1:8b"
    assert req["body"]["messages"][0]["role"] == "system"
    assert req["auth"] == "Bearer not-needed"  # local servers need no key


def test_openai_compatible_sends_key_and_validates_config(fake_llm_server):
    _FakeServer.reply = "ok"
    cfg = {"provider": "openai_compatible", "model": "m", "base_url": fake_llm_server, "api_key": "k-123"}
    assert llm.explain({"x": 1}, config=cfg)["error"] is None
    assert _FakeServer.seen[-1]["auth"] == "Bearer k-123"
    assert "URL" in llm.explain({}, config={"provider": "openai_compatible", "model": "m"})["error"]
    assert "model" in llm.explain({}, config={"provider": "openai_compatible", "base_url": "http://x"})["error"]


def test_unreachable_server_does_not_raise():
    r = llm.explain({}, config={"provider": "openai_compatible", "model": "m", "base_url": "http://127.0.0.1:9/v1"})
    assert r["text"] is None and r["error"]


# ---------- failure gate and horizon ----------
def test_failure_gate_switches_modes():
    df = to_canonical(make_pump_fleet(12, seed=2), PUMP_SPEC)
    assert count_failures(df) == 12
    assert train(df, PUMP_SPEC, min_failures=10).has_labels
    gated = train(df, PUMP_SPEC, min_failures=13)
    assert not gated.has_labels and "anomaly detection only" in gated.mode_reason


def test_horizon_is_trained_into_the_model():
    df = to_canonical(make_pump_fleet(15, seed=4), PUMP_SPEC)
    p = train(df, PUMP_SPEC, horizon=12, min_failures=5)
    assert p.horizon == 12
    s = p.predict(df)
    assert s.loc[df["rul"] <= 5, "fail_prob"].mean() > 0.5 > s.loc[df["rul"] >= 40, "fail_prob"].mean()


# ---------- operator feedback ----------
def test_feedback_store_and_labels():
    with pytest.raises(ValueError):
        feedback.add_feedback(source="site", machine_id="P-1", step=5, outcome="failure_confirmed", inspector="Ana")
    with pytest.raises(ValueError):
        feedback.add_feedback(source="site", machine_id="P-1", step=5, outcome="false_alarm", inspector=" ")
    with pytest.raises(ValueError):
        feedback.add_feedback(source="site", machine_id="P-1", step=5, outcome="broken", inspector="Ana")
    feedback.add_feedback(source="site", machine_id="P-1", step=50, outcome="failure_confirmed", inspector="Ana",
                          failure_mode="seized bearing", alert=True, fail_prob=0.9)
    feedback.add_feedback(source="site", machine_id="P-1", step=40, outcome="failure_confirmed", inspector="Ana",
                          failure_mode="seized bearing", alert=True)
    feedback.add_feedback(source="site", machine_id="P-4", step=35, outcome="fault_found", inspector="Ana",
                          failure_mode="worn bearing", action_taken="replaced", alert=True)
    feedback.add_feedback(source="site", machine_id="P-2", step=30, outcome="false_alarm", inspector="Bo", alert=True)
    feedback.add_feedback(source="demo-cmapss", machine_id="7", step=1, outcome="false_alarm", inspector="Bo")
    s = feedback.summary("site")
    # The three outcome types are stored and counted separately.
    assert (s["records"], s["failures_confirmed"], s["faults_found"], s["false_alarms"]) == (4, 2, 1, 1)
    assert s["alert_precision_from_feedback"] == pytest.approx(3 / 4, abs=1e-3)
    conf = feedback.confirmed_failures("site")
    assert conf.to_dict("records") == [{"machine_id": "P-1", "step": 40}]  # P-4's repaired fault is not a failure

    df = pd.DataFrame({"machine_id": ["P-1"] * 60 + ["P-3"] * 3 + ["P-4"] * 50,
                       "t": list(range(1, 61)) + [1, 2, 3] + list(range(1, 51)),
                       "rul": [float("nan")] * 60 + [2.0, 1.0, 0.0] + [float("nan")] * 50})
    out = feedback.apply_feedback_labels(df, conf)
    p1 = out[out.machine_id == "P-1"].set_index("t")["rul"]
    assert p1[1] == 39 and p1[40] == 0 and p1[41:].isna().all()
    assert out[out.machine_id == "P-3"]["rul"].tolist() == [2.0, 1.0, 0.0]  # existing labels untouched
    assert out[out.machine_id == "P-4"]["rul"].isna().all()  # repaired: censored, not a failure
    assert count_failures(out) == 2


def test_only_confirmed_failures_open_the_gate():
    raw = make_pump_fleet(12, seed=5, censored_frac=1.0)  # no machine has a recorded failure
    df = to_canonical(raw, PUMP_SPEC)
    assert count_failures(df) == 0
    for mid, g in df.groupby("machine_id"):
        feedback.add_feedback(source="site", machine_id=mid, step=int(g["t"].max()), outcome="fault_found",
                              inspector="Ana", failure_mode="seal leak")
    labelled = feedback.apply_feedback_labels(df, feedback.confirmed_failures("site"))
    assert count_failures(labelled) == 0 and not train(labelled, PUMP_SPEC, min_failures=10).has_labels
    for mid, g in df.groupby("machine_id"):
        feedback.add_feedback(source="site", machine_id=mid, step=int(g["t"].max()), outcome="failure_confirmed",
                              inspector="Ana", failure_mode="seal failure")
    labelled = feedback.apply_feedback_labels(df, feedback.confirmed_failures("site"))
    assert count_failures(labelled) == 12
    assert train(labelled, PUMP_SPEC, min_failures=10).has_labels


def test_old_feedback_table_is_migrated(isolated_site):
    import sqlite3

    p = feedback.db_path()
    p.parent.mkdir(parents=True)
    c = sqlite3.connect(p)
    c.execute(feedback._SCHEMA.replace("'failure_confirmed', ", ""))
    c.execute("INSERT INTO feedback (created_at, source, machine_id, step, outcome, inspector) "
              "VALUES ('t', 'site', 'P-1', 3, 'false_alarm', 'Bo')")
    c.commit()
    c.close()
    feedback.add_feedback(source="site", machine_id="P-1", step=9, outcome="failure_confirmed", inspector="Ana",
                          failure_mode="seized")
    assert feedback.summary("site")["records"] == 2


# ---------- the app ----------
def test_admin_page_renders_and_asks_for_password(isolated_site, monkeypatch):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value("Admin setup").run()
    assert not at.exception
    assert any("No admin password" in w.value for w in at.warning)

    monkeypatch.setenv("ADMIN_PASSWORD", "pw")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value("Admin setup").run()
    assert not at.tabs  # locked
    at.text_input[0].set_value("pw").run()
    assert not at.exception and len(at.tabs) == 3


@pytest.mark.skipif(not (ROOT / "artifacts" / "model_fd001.joblib").exists(), reason="run scripts/evaluate.py first")
def test_operator_can_log_an_inspection(isolated_site, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LLM_PROVIDER", "none")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception
    inputs = {t.label: t for t in at.text_input}
    next(r for r in at.radio if r.label == "Result").set_value("failure_confirmed")
    inputs["What failed or was found (required unless false alarm)"].set_value("HPC degradation")
    inputs["Inspector name"].set_value("Ana")
    at.button[-1].click().run()  # the form's submit button is last
    assert not at.exception
    assert any("Saved" in s.value for s in at.success)
    assert feedback.summary("demo-cmapss")["failures_confirmed"] == 1


def test_admin_save_and_retrain_then_operator_sees_site(isolated_site, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LLM_PROVIDER", "none")
    site = isolated_site / "site"
    site.mkdir()
    make_pump_fleet(14, seed=6).to_csv(site / "training.csv", index=False)
    SiteSettings(equipment_type="pump", sample_unit="hours",
                 data_spec={"machine_col": "pump_id", "time_col": "timestamp", "name": "site",
                            "failed_col": "failed", "sensor_cols": PUMP_SPEC.sensor_cols}).save()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    at.sidebar.radio[0].set_value("Admin setup").run()
    horizon = next(n for n in at.number_input if n.label.startswith("Warn this many"))
    horizon.set_value(24).run()
    next(b for b in at.button if b.label == "Save settings and retrain").click().run()
    assert not at.exception
    assert any("failure prediction on" in s.value for s in at.success)
    saved = SiteSettings.load()
    assert saved.horizon_steps == 24 and (site / "model.joblib").exists()

    # Settings changed by hand without retraining: operators get a clear error, not wrong alerts.
    saved.horizon_steps = 30
    saved.save()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception
    assert any("trained for a 24-step warning window" in e.value for e in at.error)
