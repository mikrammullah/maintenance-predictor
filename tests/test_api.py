"""Contract tests for the REST API (/v1, Bearer keys, error envelope). The console's 25 scenarios are
in test_console_scenarios.py."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mpredict import api, lifecycle
from mpredict.synthetic import make_pump_fleet

ROOT = Path(__file__).resolve().parent.parent
KEY = "test-admin-key-123"
OP_KEY = "test-operator-key-456"
H = {"Authorization": f"Bearer {KEY}"}
OP = {"Authorization": f"Bearer {OP_KEY}"}
SENSORS = ["vibration_mm_s", "bearing_temp_c", "discharge_pressure_bar", "motor_current_a"]
SPEC = {"machine_col": "pump_id", "time_col": "timestamp", "failed_col": "failed", "sensor_cols": SENSORS,
        "name": "site"}

# The console contract (docs/api_contract.md) plus the endpoints it was amended to include.
CONTRACT = [("get", "/v1/health"), ("post", "/v1/upload"), ("post", "/v1/upload/package"), ("get", "/v1/machines"),
            ("get", "/v1/machines/{machine_id}"), ("post", "/v1/machines/{machine_id}/log"), ("get", "/v1/alerts"),
            ("post", "/v1/alerts/{alert_id}/log"), ("post", "/v1/alerts/{alert_id}/explain"), ("get", "/v1/config"),
            ("put", "/v1/config"), ("post", "/v1/registry/events"), ("get", "/v1/registry/events"),
            ("put", "/v1/registry/machines/{machine_id}"), ("get", "/v1/models"), ("post", "/v1/models/train"),
            ("get", "/v1/jobs/{job_id}"), ("post", "/v1/models/{model_id}/promote"),
            ("post", "/v1/models/{model_id}/reject"), ("post", "/v1/models/rollback")]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PREDICTOR_ADMIN_KEY", KEY)
    monkeypatch.setenv("PREDICTOR_OPERATOR_KEY", OP_KEY)
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("PREDICTOR_DEMO", raising=False)
    monkeypatch.setattr(lifecycle, "MIN_PRECISION", 0.5)  # toy data; the real bar is tested on NASA data
    api._cache.clear()
    api._jobs.clear()
    return TestClient(api.app)


def _csv(df) -> bytes:
    return df.to_csv(index=False).encode()


def _err(r, status: int, code: str) -> dict:
    assert r.status_code == status, (r.status_code, r.text)
    body = r.json()
    assert set(body) == {"error"} and body["error"]["code"] == code, body
    assert isinstance(body["error"]["message"], str) and isinstance(body["error"]["details"], list)
    return body["error"]


def test_contract_paths_exist_in_openapi():
    spec = api.app.openapi()
    assert {(m, p) for p, ms in spec["paths"].items() for m in ms} == set(CONTRACT)
    assert "HTTPBearer" in str(spec["components"]["securitySchemes"])


def test_auth_fails_closed_with_the_envelope(client, monkeypatch):
    assert client.get("/v1/health").status_code == 200  # health needs no key
    _err(client.get("/v1/machines"), 401, "unauthorized")
    _err(client.get("/v1/machines", headers={"Authorization": "Bearer wrong"}), 401, "unauthorized")
    _err(client.get("/v1/machines", headers={"X-API-Key": KEY}), 401, "unauthorized")  # old header: gone
    _err(client.get("/v1/nope", headers=H), 404, "not_found")
    _err(client.get("/machines", headers=H), 404, "not_found")  # no unversioned paths
    monkeypatch.setenv("PREDICTOR_OPERATOR_KEY", KEY)  # same key for both roles is refused
    _err(client.get("/v1/machines", headers=H), 503, "unavailable")
    monkeypatch.delenv("PREDICTOR_ADMIN_KEY")
    _err(client.get("/v1/machines", headers=H), 503, "unavailable")
    assert client.get("/v1/health").json()["status"] == "degraded"


ADMIN_ONLY = {("post", "/v1/upload"), ("post", "/v1/upload/package"), ("get", "/v1/config"), ("put", "/v1/config"),
              ("put", "/v1/registry/machines/{machine_id}"), ("get", "/v1/models"),
              ("post", "/v1/models/{model_id}/promote"), ("post", "/v1/models/{model_id}/reject"),
              ("post", "/v1/models/rollback"), ("post", "/v1/models/train"), ("get", "/v1/jobs/{job_id}")}


def test_operator_key_is_refused_on_every_admin_endpoint(client):
    paths = api.app.openapi()["paths"]
    found = set()
    for path, methods in paths.items():
        for method in methods:
            url = path.replace("{machine_id}", "M1").replace("{model_id}", "m0001").replace(
                "{job_id}", "j").replace("{alert_id}", "A-1")
            r = client.request(method.upper(), url, headers=OP, json={})
            if (method, path) in ADMIN_ONLY:
                _err(r, 403, "forbidden")
                found.add((method, path))
            elif path != "/v1/health":
                assert r.status_code not in (401, 403), (method, path, r.status_code)
    assert found == ADMIN_ONLY
    _err(client.get("/v1/alerts", headers=H), 409, "not_set_up")  # admin key works on operator endpoints too


def test_not_set_up_is_a_clear_409(client):
    h = client.get("/v1/health").json()
    assert h["source"] == "not_set_up" and h["status"] == "degraded" and h["time"].endswith("Z")
    e = _err(client.get("/v1/machines", headers=H), 409, "not_set_up")
    assert "PUT /v1/config" in e["message"]
    _err(client.post("/v1/upload", headers=H, files={"file": ("a.csv", b"x\n1")}), 409, "not_set_up")


def test_validation_errors_use_issues(client):
    e = _err(client.put("/v1/config", headers=H, json={"warning_window_hours": 0}), 422, "validation_failed")
    assert e["details"][0]["column"] == "warning_window_hours" and e["details"][0]["code"] == "invalid_value"
    e = _err(client.put("/v1/config", headers=H, json={"ai_provider": {"name": "made-up"}}), 422, "validation_failed")
    assert e["details"][0]["column"] == "ai_provider.name"


def test_full_flow_through_every_endpoint(client):
    # --- admin config; keys are write-only ---
    r = client.put("/v1/config", headers=H, json={
        "equipment_type": "pump", "sample_unit": "hours", "data_spec": SPEC, "warning_window_steps": 30,
        "ai_provider": {"name": "openai", "model": "gpt-x", "api_key": "sk-secret-999"}})
    assert r.status_code == 200, r.text
    c = r.json()
    assert "sk-secret-999" not in r.text and c["ai_provider"]["api_key_set"] and c["warning_window_hours"] == 30
    assert c["ai_provider"]["api_key_source"] == "secrets file" and c["ai_provider"]["api_key_updated_at"]
    assert "sk-secret-999" not in client.get("/v1/config", headers=H).text
    c = client.put("/v1/config", headers=H, json={"ai_provider": {"api_key": None}}).json()
    assert not c["ai_provider"]["api_key_set"] and c["ai_provider"]["api_key_updated_at"] is None
    _err(client.put("/v1/config", headers=H, json={"ai_provider": {"name": "none", "api_key": "x"}}),
         422, "validation_failed")
    client.put("/v1/config", headers=H, json={"ai_provider": {"name": "none"}})

    # --- upload validation ---
    fleet = make_pump_fleet(30, seed=3)
    e = _err(client.post("/v1/upload?purpose=training", headers=H,
                         files={"file": ("t.csv", _csv(fleet.drop(columns="bearing_temp_c")))}), 422, "validation_failed")
    assert e["details"] == [{"row": None, "column": "bearing_temp_c", "code": "missing_column",
                             "message": "Required column 'bearing_temp_c' is missing.", "value": None, "file": None}]
    r = client.post("/v1/upload?purpose=training", headers=H, files={"file": ("t.csv", _csv(fleet))})
    assert r.status_code == 200 and r.json()["failures_in_file"] == 30 and r.json()["job_id"].startswith("up-")

    # --- background training, then promote the first model ---
    r = client.post("/v1/models/train", headers=H, json={"by": "Ana"})
    assert r.status_code == 202 and r.json()["job_id"].startswith("tr-")
    job = client.get(f"/v1/jobs/{r.json()['job_id']}", headers=H).json()
    assert job["status"] == "done", job
    m1 = job["model"]
    models = client.get("/v1/models", headers=H).json()
    assert models["production"] is None and models["models"][0]["id"] == m1 and models["models"][0]["promotable"]
    assert [g["key"] for g in models["models"][0]["gates"]] == list(api.GATE_KEYS.values())
    _err(client.post(f"/v1/models/{m1}/promote", headers=H, json={"by": "Ana"}), 422, "validation_failed")
    r = client.post(f"/v1/models/{m1}/promote", headers=H, json={"by": "Ana", "reason": "first model"})
    assert r.status_code == 200 and r.json()["production"] == m1 and r.json()["model"]["status"] == "production"
    assert client.get("/v1/health").json() | {"time": None} == {"status": "ok", "version": api.API_VERSION,
                                                                "model_version": m1, "time": None, "source": "site"}

    # --- operator endpoints ---
    readings = fleet.groupby("pump_id").head(120)  # machines part-way through life
    assert client.post("/v1/upload", headers=H, files={"file": ("r.csv", _csv(readings))}).status_code == 200
    ms = client.get("/v1/machines", headers=OP).json()
    assert ms["model_version"] == m1 and len(ms["machines"]) == 30 and ms["warning_window_hours"] == 30
    first = ms["machines"][0]
    assert set(first) >= {"id", "name", "risk", "risk_trend", "rul_hours", "drift", "open_alerts", "last_reading_at"}
    mid = first["id"]
    d = client.get(f"/v1/machines/{mid}", headers=OP).json()
    assert {s["key"] for s in d["sensors"]} == set(SENSORS) and len(d["sensors"][0]["points"]) == 72
    assert d["risk_history"] and d["drivers"] and d["last_reading_at"].endswith("Z")
    _err(client.get("/v1/machines/NOPE", headers=OP), 404, "not_found")
    assert isinstance(client.get("/v1/alerts", headers=OP).json()["alerts"], list)

    # a failure on a machine with no open alert is logged as a missed alert
    quiet = next(m["id"] for m in ms["machines"] if m["open_alerts"] == 0)
    _err(client.post(f"/v1/machines/{quiet}/log", headers=OP,
                     json={"outcome": "fault_found", "operator": "Ana", "note": "x"}), 422, "validation_failed")
    a = client.post(f"/v1/machines/{quiet}/log", headers=OP, json={
        "outcome": "fault_found", "operator": "Ana", "note": "found on rounds", "failure_mode": "worn bearing",
        "action_taken": "replaced"}).json()
    assert a["missed_by_model"] and a["status"] == "fault_found" and a["log"]["operator"] == "Ana"
    _err(client.post(f"/v1/alerts/{a['id']}/log", headers=OP,
                     json={"outcome": "false_alarm", "operator": "B", "note": "y"}), 409, "already_logged")
    _err(client.post("/v1/alerts/A-999/log", headers=OP, json={"outcome": "false_alarm", "operator": "B",
                                                               "note": "y"}), 404, "not_found")
    e = client.post(f"/v1/alerts/{a['id']}/explain", headers=OP, json={}).json()
    assert e["provider"] == "none" and e["fallback_used"] and e["text"].startswith("SUMMARY")
    assert e["facts"]["similar_past_cases"][0]["case_id"] == "CASE-1"
    assert client.get(f"/v1/machines/{quiet}", headers=OP).json()["inspection_log"][0]["failure_mode"] == "worn bearing"

    # --- registry ---
    r = client.post("/v1/registry/events", headers=OP, json={"kind": "recalibration", "machine_id": mid, "step": 100,
                                                             "actor": "Ana", "sensor": "bearing_temp_c"})
    assert r.status_code == 201 and r.json()["id"].startswith("ev-") and "re-baselined" in r.json()["effect"]
    r = client.post("/v1/registry/events", headers=OP, json={"kind": "maintenance", "machine_id": None,
                                                             "occurred_at": "2026-01-03T00:00:00Z", "actor": "Ana"})
    assert r.json()["effect"].startswith("recorded only") and r.json()["machine_id"] is None
    _err(client.post("/v1/registry/events", headers=OP, json={"kind": "nope", "step": 1, "actor": "A"}),
         422, "validation_failed")
    _err(client.post("/v1/registry/events", headers=OP, json={"kind": "other", "actor": "A"}), 422, "validation_failed")
    ev = client.get("/v1/registry/events", headers=OP).json()["events"]
    assert [x["kind"] for x in ev] == ["maintenance", "recalibration"]  # newest first
    assert client.put(f"/v1/registry/machines/{mid}", headers=H, json={"machine_type": "pump-A"}).status_code == 200
    assert client.get(f"/v1/machines/{mid}", headers=OP).json()["change_events"][0]["sensor"] == "bearing_temp_c"

    # --- second version: shadow, promote early, then roll back ---
    m2 = client.get(f"/v1/jobs/{client.post('/v1/models/train', headers=H, json={'by': 'Ana'}).json()['job_id']}",
                    headers=H).json()["model"]
    r = client.post(f"/v1/models/{m2}/promote", headers=H, json={"by": "Ana", "reason": "retrain"}).json()
    assert r["shadow"] == m2 and r["model"]["status"] == "shadow" and not r["model"]["promotable"]
    _err(client.post(f"/v1/models/{m2}/promote", headers=H, json={"by": "Ana", "reason": "x"}), 409, "shadow_running")
    r = client.post(f"/v1/models/{m2}/promote", headers=H,
                    json={"by": "Ana", "reason": "checked", "end_shadow_early": True}).json()
    assert r["production"] == m2 and r["previous"] == m1
    assert client.post("/v1/models/rollback", headers=H, json={"by": "Ana", "reason": "test"}).json() == {
        "production": m1, "previous": None}
    _err(client.post("/v1/models/rollback", headers=H, json={"by": "Ana", "reason": "again"}), 409, "no_previous")
    assert client.get("/v1/machines", headers=OP).json()["model_version"] == m1
    _err(client.post("/v1/models/m9999/promote", headers=H, json={"by": "A", "reason": "r"}), 404, "not_found")

    # --- changing the window without retraining: no risk, and the API says why ---
    c = client.put("/v1/config", headers=H, json={"warning_window_hours": 12}).json()
    assert c["retrain_needed"] and c["warning_window_steps"] == 12
    ms = client.get("/v1/machines", headers=OP).json()
    assert ms["prediction_mode"] == "anomaly only" and all(m["risk"] is None for m in ms["machines"])


def test_cycles_have_no_hours(client):
    client.put("/v1/config", headers=H, json={"sample_unit": "cycles"})
    e = _err(client.put("/v1/config", headers=H, json={"warning_window_hours": 48}), 422, "validation_failed")
    assert "warning_window_steps" in e["message"]
    c = client.put("/v1/config", headers=H, json={"warning_window_steps": 25}).json()
    assert c["warning_window_hours"] is None and c["warning_window_steps"] == 25


@pytest.mark.skipif(not (ROOT / "artifacts" / "model_fd001.joblib").exists(), reason="run scripts/evaluate.py first")
def test_demo_mode_is_labelled(client, monkeypatch):
    monkeypatch.setenv("PREDICTOR_DEMO", "1")
    assert client.get("/v1/health").json()["source"] == "demo-cmapss"
    ms = client.get("/v1/machines", headers=H).json()
    assert ms["source"] == "demo-cmapss" and len(ms["machines"]) == 100 and ms["model_version"] == "demo-fd001"
    assert ms["warning_window_hours"] is None and all(m["rul_hours"] is None for m in ms["machines"])
    assert all(m["last_reading_at"] is None for m in ms["machines"])


def test_committed_openapi_file_is_current():
    import json
    committed = json.loads((ROOT / "docs" / "openapi.json").read_text())
    assert committed == api.app.openapi(), "run python scripts/export_openapi.py"


# ---------- whole-package upload (format v1, docs/upload_format.md) ----------
SAMPLE = ROOT / "examples" / "sample_fleet_v1"


def _zip(files: dict[str, bytes], folder: str = "") -> bytes:
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(folder + name, data)
    return buf.getvalue()


def _sample_files() -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in SAMPLE.iterdir() if p.is_file()}


def test_upload_package_sets_up_everything_from_the_sample(client):
    from mpredict import memory, registry
    from mpredict.settings import SiteSettings

    files = _sample_files()
    r = client.post("/v1/upload/package", headers=H, files={"file": ("p.zip", _zip(files, "sample_fleet_v1/"))})
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out["machines_updated"]) == 25 and out["rows_accepted"] == 219025 and out["failures_in_file"] == 23
    assert out["sensors"] == ["voltage", "rotation", "pressure", "vibration"]
    assert out["machine_types_registered"] == 25 and out["sensor_descriptions_set"] == 4
    assert out["past_cases_imported"] == 193 and out["data_origin"] == "simulated"
    assert set(out["not_used"]) == {"maintenance.csv", "errors.csv"}
    assert any("FIRST failure" in w["message"] for w in out["warnings"])
    site = SiteSettings.load()
    assert site.data_spec["failed_col"] == "failed" and "unit: unknown" in site.sensor_descriptions["voltage"]
    assert {s["key"] for s in site.equipment[0]["sensors"]} == set(out["sensors"])
    assert registry.machine_types("site")["AZ-010"] == "azure_pdm_model3"
    assert any(c.startswith("WO-AZ-010-") for c in memory.list_cases("site")["case_id"])
    # same package again: cases are replaced, not duplicated
    client.post("/v1/upload/package", headers=H, files={"file": ("p.zip", _zip(files))})
    assert len(memory.list_cases("site")) == 193

    # readings package must match the training sensors
    tel = files["telemetry.csv"].decode().splitlines()
    head = ",".join(c for c in tel[0].split(",") if c != "vibration")
    bad = "\n".join([head] + [",".join(v for i, v in enumerate(line.split(",")) if i != 5) for line in tel[1:200]])
    e = _err(client.post("/v1/upload/package?purpose=readings", headers=H,
                         files={"file": ("p.zip", _zip({"telemetry.csv": bad.encode()}))}), 422, "validation_failed")
    assert "do not match" in e["details"][0]["message"]


def test_upload_package_rejects_invalid_packages_and_saves_nothing(client, isolated_site):
    _err(client.post("/v1/upload/package", headers=H, files={"file": ("p.zip", b"not a zip")}), 422, "validation_failed")
    e = _err(client.post("/v1/upload/package", headers=H, files={"file": ("p.zip", _zip({"machines.csv": b"x"}))}),
             422, "validation_failed")
    assert any(d["code"] == "missing_column" and "telemetry.csv is required" in d["message"] for d in e["details"])
    files = _sample_files()
    tel = files["telemetry.csv"].decode().split("\n")
    tel[5] = tel[5].replace("Z,", ",", 1)  # a timestamp without Z
    files["telemetry.csv"] = "\n".join(tel).encode()
    e = _err(client.post("/v1/upload/package", headers=H, files={"file": ("p.zip", _zip(files))}),
             422, "validation_failed")
    d = e["details"][0]
    assert d["file"] == "telemetry.csv" and d["row"] == 5 and d["column"] == "timestamp" and d["code"] == "bad_timestamp"
    assert not (isolated_site / "site" / "training.csv").exists()
    assert not (isolated_site / "site.yaml").exists()
