"""Contract tests for the REST API: every endpoint in the agreed list, auth, and write-only keys."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mpredict import api, lifecycle
from mpredict.synthetic import make_pump_fleet

ROOT = Path(__file__).resolve().parent.parent
KEY = "test-admin-key-123"
OP_KEY = "test-operator-key-456"
H = {"X-API-Key": KEY}
OP = {"X-API-Key": OP_KEY}
SENSORS = ["vibration_mm_s", "bearing_temp_c", "discharge_pressure_bar", "motor_current_a"]
SPEC = {"machine_col": "pump_id", "time_col": "timestamp", "failed_col": "failed", "sensor_cols": SENSORS,
        "name": "site"}

# The endpoint list agreed for the Floot UI. Changing any of these breaks the UI.
CONTRACT = [("get", "/health"), ("post", "/upload"), ("post", "/upload/package"), ("get", "/machines"), ("get", "/machines/{machine_id}"),
            ("get", "/alerts"), ("post", "/alerts/{alert_id}/log"), ("post", "/alerts/{alert_id}/explain"),
            ("get", "/config"), ("put", "/config"), ("post", "/registry/events"), ("get", "/models"),
            ("post", "/models/{model_id}/promote"), ("post", "/models/rollback")]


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


def test_contract_paths_exist_in_openapi():
    spec = api.app.openapi()
    for method, path in CONTRACT:
        assert method in spec["paths"].get(path, {}), f"{method.upper()} {path} missing"
    assert "X-API-Key" in str(spec["components"]["securitySchemes"])


def test_auth_fails_closed(client, monkeypatch):
    assert client.get("/health").status_code == 200  # health needs no key
    assert client.get("/machines").status_code == 401
    assert client.get("/machines", headers={"X-API-Key": "wrong"}).status_code == 401
    monkeypatch.setenv("PREDICTOR_OPERATOR_KEY", KEY)  # same key for both roles is refused
    assert client.get("/machines", headers=H).status_code == 503
    monkeypatch.delenv("PREDICTOR_ADMIN_KEY")
    assert client.get("/machines", headers=H).status_code == 503


ADMIN_ONLY = {("post", "/upload"), ("post", "/upload/package"), ("get", "/config"), ("put", "/config"),
              ("put", "/registry/machines/{machine_id}"), ("get", "/models"), ("post", "/models/{model_id}/promote"),
              ("post", "/models/{model_id}/reject"), ("post", "/models/rollback"), ("post", "/models/train"),
              ("get", "/jobs/{job_id}")}


def test_operator_key_is_refused_on_every_admin_endpoint(client):
    paths = api.app.openapi()["paths"]
    found = set()
    for path, methods in paths.items():
        for method in methods:
            url = path.replace("{machine_id}", "M1").replace("{model_id}", "m0001").replace(
                "{job_id}", "j").replace("{alert_id}", "M1")
            r = client.request(method.upper(), url, headers=OP, json={})
            if (method, path) in ADMIN_ONLY:
                assert r.status_code == 403, (method, path, r.status_code)
                found.add((method, path))
            elif path != "/health":
                assert r.status_code not in (401, 403), (method, path, r.status_code)
    assert found == ADMIN_ONLY
    # the admin key works on operator endpoints too
    assert client.get("/alerts", headers=H).status_code == 409  # not set up, but authorised


def test_not_set_up_is_a_clear_409(client):
    assert client.get("/health").json()["source"] == "not_set_up"
    r = client.get("/machines", headers=H)
    assert r.status_code == 409 and "PUT /config" in r.json()["detail"]
    assert client.post("/upload", headers=H, files={"file": ("a.csv", b"x\n1")}).status_code == 409


def test_full_flow_through_every_endpoint(client, isolated_site):
    # --- admin config; keys are write-only ---
    r = client.put("/config", headers=H, json={"equipment_type": "pump", "sample_unit": "hours", "data_spec": SPEC,
                                               "horizon_steps": 30, "llm_provider": "none",
                                               "api_keys": {"OPENAI_API_KEY": "sk-secret-999"}})
    assert r.status_code == 200, r.text
    assert "sk-secret-999" not in r.text and r.json()["api_keys"]["OPENAI_API_KEY"] == "secrets file"
    assert "sk-secret-999" not in client.get("/config", headers=H).text
    assert client.put("/config", headers=H, json={"api_keys": {"NOT_A_KEY": "x"}}).status_code == 422
    assert client.put("/config", headers=H, json={"llm_provider": "made-up"}).status_code == 422
    assert client.put("/config", headers=H, json={"api_keys": {"OPENAI_API_KEY": None}}).json()[
        "api_keys"]["OPENAI_API_KEY"] == "not set"

    # --- upload validation ---
    fleet = make_pump_fleet(30, seed=3)
    r = client.post("/upload?purpose=training", headers=H,
                    files={"file": ("t.csv", _csv(fleet.drop(columns="bearing_temp_c")))})
    assert r.status_code == 422 and "bearing_temp_c" in str(r.json()["detail"]["errors"])
    r = client.post("/upload?purpose=training", headers=H, files={"file": ("t.csv", _csv(fleet))})
    assert r.status_code == 200 and r.json()["failures_in_file"] == 30

    # --- background training, then promote the first model ---
    r = client.post("/models/train", headers=H, json={"by": "Ana"})
    assert r.status_code == 202
    job = client.get(f"/jobs/{r.json()['job_id']}", headers=H).json()
    assert job["status"] == "done", job
    m1 = job["model"]
    models = client.get("/models", headers=H).json()
    assert models["live"] is None and models["models"][0]["model"] == m1 and models["models"][0]["promotable"]
    assert len(models["models"][0]["gates"]) == 7
    assert client.post(f"/models/{m1}/promote", headers=H, json={"by": "Ana"}).status_code == 422  # reason needed
    r = client.post(f"/models/{m1}/promote", headers=H, json={"by": "Ana", "reason": "first model"})
    assert r.status_code == 200 and r.json()["status"] == "live"
    assert client.get("/health").json()["source"] == "site"

    # --- operator endpoints ---
    readings = fleet.groupby("pump_id").head(120)  # machines part-way through life
    assert client.post("/upload", headers=H, files={"file": ("r.csv", _csv(readings))}).status_code == 200
    ms = client.get("/machines", headers=H).json()
    assert ms["source"] == "site" and ms["live_model"] == m1 and len(ms["machines"]) == 30
    first = ms["machines"][0]
    assert set(first) >= {"machine_id", "alert", "failure_probability", "mode", "mode_label"}
    mid = first["machine_id"]
    d = client.get(f"/machines/{mid}", headers=H).json()
    assert d["sensor_trends"].keys() == set(SENSORS) and d["risk_history"] and d["drivers"]
    assert client.get("/machines/NOPE", headers=H).status_code == 404
    assert isinstance(client.get("/alerts", headers=H).json(), list)

    r = client.post(f"/alerts/{mid}/log", headers=H, json={"outcome": "fault_found", "inspector": "Ana"})
    assert r.status_code == 400  # failure_mode required
    r = client.post(f"/alerts/{mid}/log", headers=H, json={"outcome": "fault_found", "inspector": "Ana",
                                                           "failure_mode": "worn bearing", "action_taken": "replaced"})
    assert r.status_code == 200 and r.json()["case_id"] == "CASE-1"
    assert client.post(f"/alerts/{mid}/log", headers=H, json={"outcome": "bogus", "inspector": "A"}).status_code == 422
    e = client.post(f"/alerts/{mid}/explain", headers=H, json={}).json()
    assert e["provider"] == "none" and e["fallback_used"] and e["text"].startswith("SUMMARY")
    assert e["facts"]["machine_id"] == mid and e["facts"]["similar_past_cases"][0]["case_id"] == "CASE-1"
    assert client.get(f"/machines/{mid}", headers=H).json()["inspection_log"][0]["failure_mode"] == "worn bearing"

    # --- registry ---
    r = client.post("/registry/events", headers=H, json={"machine_id": mid, "event_type": "recalibration",
                                                          "step": 100, "logged_by": "Ana", "sensor": "bearing_temp_c"})
    assert r.status_code == 201
    assert client.post("/registry/events", headers=H, json={"machine_id": mid, "event_type": "nope", "step": 1,
                                                             "logged_by": "A"}).status_code == 422
    assert len(client.get("/registry/events", headers=H).json()) == 1
    assert client.put(f"/registry/machines/{mid}", headers=H, json={"machine_type": "pump-A"}).status_code == 200
    assert client.get(f"/machines/{mid}", headers=H).json()["change_events"][0]["sensor"] == "bearing_temp_c"

    # --- second version: shadow, promote early, then roll back ---
    m2 = client.get(f"/jobs/{client.post('/models/train', headers=H, json={'by': 'Ana'}).json()['job_id']}",
                    headers=H).json()["model"]
    r = client.post(f"/models/{m2}/promote", headers=H, json={"by": "Ana", "reason": "retrain"})
    assert r.json()["status"] == "shadow" and not r.json()["promotable"]
    assert client.post(f"/models/{m2}/promote", headers=H, json={"by": "Ana", "reason": "x"}).status_code == 409
    r = client.post(f"/models/{m2}/promote", headers=H, json={"by": "Ana", "reason": "checked", "end_shadow_early": True})
    assert r.json()["status"] == "live"
    assert client.post("/models/rollback", headers=H, json={"by": "Ana", "reason": "test"}).json()["live"] == m1
    assert client.get("/machines", headers=H).json()["live_model"] == m1
    assert client.post("/models/m9999/promote", headers=H, json={"by": "A", "reason": "r"}).status_code == 404

    # --- changing the horizon without retraining: no probabilities, and the API says why ---
    c = client.put("/config", headers=H, json={"horizon_steps": 12}).json()
    assert c["retrain_needed"]
    ms = client.get("/machines", headers=H).json()
    assert ms["prediction_mode"] == "anomaly only" and all(m["failure_probability"] is None for m in ms["machines"])


@pytest.mark.skipif(not (ROOT / "artifacts" / "model_fd001.joblib").exists(), reason="run scripts/evaluate.py first")
def test_demo_mode_is_labelled(client, monkeypatch):
    monkeypatch.setenv("PREDICTOR_DEMO", "1")
    assert client.get("/health").json()["source"] == "demo-cmapss"
    ms = client.get("/machines", headers=H).json()
    assert ms["source"] == "demo-cmapss" and len(ms["machines"]) == 100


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
    r = client.post("/upload/package", headers=H, files={"file": ("p.zip", _zip(files, "sample_fleet_v1/"))})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["machines"] == 25 and out["rows"] == 219025 and out["failures_in_file"] == 23
    assert out["sensors"] == ["voltage", "rotation", "pressure", "vibration"]
    assert out["machine_types_registered"] == 25 and out["sensor_descriptions_set"] == 4
    assert out["past_cases_imported"] == 193 and out["data_origin"] == "simulated"
    assert set(out["not_used"]) == {"maintenance.csv", "errors.csv"}
    assert any("FIRST failure" in w for w in out["warnings"])
    site = SiteSettings.load()
    assert site.data_spec["failed_col"] == "failed" and "unit: unknown" in site.sensor_descriptions["voltage"]
    assert registry.machine_types("site")["AZ-010"] == "azure_pdm_model3"
    assert any(c.startswith("WO-AZ-010-") for c in memory.list_cases("site")["case_id"])
    # same package again: cases are replaced, not duplicated
    client.post("/upload/package", headers=H, files={"file": ("p.zip", _zip(files))})
    assert len(memory.list_cases("site")) == 193

    # readings package must match the training sensors
    tel = files["telemetry.csv"].decode().splitlines()
    head = ",".join(c for c in tel[0].split(",") if c != "vibration")
    bad = "\n".join([head] + [",".join(v for i, v in enumerate(line.split(",")) if i != 5) for line in tel[1:200]])
    r = client.post("/upload/package?purpose=readings", headers=H,
                    files={"file": ("p.zip", _zip({"telemetry.csv": bad.encode()}))})
    assert r.status_code == 422 and "do not match" in str(r.json()["detail"]["errors"])


def test_upload_package_rejects_invalid_packages_and_saves_nothing(client, isolated_site):
    assert client.post("/upload/package", headers=H, files={"file": ("p.zip", b"not a zip")}).status_code == 422
    r = client.post("/upload/package", headers=H, files={"file": ("p.zip", _zip({"machines.csv": b"x"}))})
    assert r.status_code == 422 and "telemetry.csv is required" in str(r.json()["detail"]["errors"])
    files = _sample_files()
    tel = files["telemetry.csv"].decode().split("\n")
    tel[5] = tel[5].replace("Z,", ",", 1)  # a timestamp without Z
    files["telemetry.csv"] = "\n".join(tel).encode()
    r = client.post("/upload/package", headers=H, files={"file": ("p.zip", _zip(files))})
    assert r.status_code == 422 and r.json()["detail"]["errors"]
    assert not (isolated_site / "site" / "training.csv").exists()
    assert not (isolated_site / "site.yaml").exists()
