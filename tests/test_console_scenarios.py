"""The PdM Console's 25 scenarios (docs/api_contract.md, section 4), run against the real API.

One synthetic pump site (hourly readings) is set up through the API, then every scenario is checked.
Scenarios are recorded one by one and the test fails listing every scenario that did not pass, so
one failure does not hide the others. Run with -s to print the table.

Amended by the contract (see docs/api_contract.md, "Changes from the console's draft"):
- 2: rul_p10_hours / rul_p90_hours are null (the model has no interval yet).
- 9: AI provider down returns 200 with the template text, fallback_used=true and `error`, not 503.
- 21: a second model goes through a shadow run first: promote, then promote with end_shadow_early.
- 24, 25: what the console shows is console-side; here only the 401 and the response time are checked.
"""
import io
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mpredict import api, lifecycle
from mpredict.guarded import wait_for_fallbacks
from mpredict.synthetic import make_pump_fleet

from conftest import _FakeServer

ADMIN, OPER = "scn-admin-key-1", "scn-operator-key-2"
H = {"Authorization": f"Bearer {ADMIN}"}
OP = {"Authorization": f"Bearer {OPER}"}
SENSORS = ["vibration_mm_s", "bearing_temp_c", "discharge_pressure_bar", "motor_current_a"]
SPEC = {"machine_col": "pump_id", "time_col": "timestamp", "failed_col": "failed", "sensor_cols": SENSORS,
        "name": "pumps"}
EQUIPMENT = [{"type": "centrifugal_pump", "sensors": [
    {"key": "vibration_mm_s", "label": "Vibration", "unit": "mm/s", "limit_high": 7.1},
    {"key": "bearing_temp_c", "label": "Bearing temperature", "unit": "°C", "limit_high": 90},
    {"key": "discharge_pressure_bar", "label": "Discharge pressure", "unit": "bar", "limit_low": 4.5},
    {"key": "motor_current_a", "label": "Motor current", "unit": "A", "limit_high": 16}]}]

HEALTHY, ACT_NOW, QUARANTINED, SWAPPED, SHADOW, SHORT = "P-001", "P-002", "P-003", "P-004", "P-005", "P-006"


def _csv(df) -> bytes:
    return df.to_csv(index=False).encode()


def _readings() -> pd.DataFrame:
    """Latest readings: most pumps early in life, plus one machine per scenario."""
    fleet = make_pump_fleet(30, seed=11)
    parts = []
    for mid, g in fleet.groupby("pump_id"):
        g = g.reset_index(drop=True)
        if mid == ACT_NOW:
            g = g.iloc[: len(g) - 8]  # 8 hours before failure
        elif mid in ("P-007", "P-008"):
            g = g.iloc[: len(g) - 12]  # two more machines in alert, for the logging scenarios
        elif mid == SHORT:
            g = g.head(8)  # new machine: not enough readings for remaining life
        elif mid == QUARANTINED:
            g = g.head(150).copy()
            g.loc[110:, "bearing_temp_c"] += 12.0  # sensor fault: a jump the other sensors don't explain
        elif mid == SWAPPED:
            g = g.head(150)
        else:
            g = g.head(int(0.45 * len(g)))  # before wear starts (it starts at 50-80% of life)
        parts.append(g)
    return pd.concat(parts, ignore_index=True).drop(columns="failed")


class Scenarios:
    def __init__(self):
        self.results: dict[int, tuple[bool, str]] = {}

    def check(self, n: int, ok: bool, detail: str = ""):
        if n in self.results and (not self.results[n][0] or ok):
            return  # keep the first failure, or the first detail of a pass
        self.results[n] = (bool(ok), detail)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PREDICTOR_ADMIN_KEY", ADMIN)
    monkeypatch.setenv("PREDICTOR_OPERATOR_KEY", OPER)
    monkeypatch.delenv("PREDICTOR_DEMO", raising=False)
    monkeypatch.setattr(lifecycle, "MIN_PRECISION", 0.5)  # toy data; the real bar is tested on NASA data
    api._cache.clear()
    api._jobs.clear()
    return TestClient(api.app)


def _train(client) -> str:
    job = client.post("/v1/models/train", headers=H, json={"by": "Ana"}).json()
    job = client.get(f"/v1/jobs/{job['job_id']}", headers=H).json()
    assert job["status"] == "done", job
    return job["model"]


def _code(r) -> str | None:
    try:
        return r.json()["error"]["code"]
    except Exception:
        return None


def test_console_scenarios(client, fake_llm_server, monkeypatch, capsys):
    s = Scenarios()
    timings = {}

    def timed(name, fn):
        t0 = time.perf_counter()
        r = fn()
        timings[name] = max(timings.get(name, 0), time.perf_counter() - t0)
        return r

    # ---------- set up a site through the API ----------
    r = client.put("/v1/config", headers=H, json={
        "site_name": "Plant A", "equipment_type": "centrifugal_pump", "sample_interval": 1, "sample_unit": "hours",
        "data_spec": SPEC, "warning_window_hours": 30, "equipment": EQUIPMENT,
        "ai_provider": {"name": "openai_compatible", "model": "llama3.1:8b", "base_url": fake_llm_server}})
    assert r.status_code == 200, r.text
    training = make_pump_fleet(30, seed=3)
    for mid in training["pump_id"].unique():
        client.put(f"/v1/registry/machines/{mid}", headers=H, json={"machine_type": "centrifugal_pump"})
    assert client.post("/v1/upload?purpose=training", headers=H, files={"file": ("t.csv", _csv(training))}).status_code == 200
    v1 = _train(client)
    assert client.post(f"/v1/models/{v1}/promote", headers=H, json={"by": "Ana", "reason": "first"}).status_code == 200
    readings = _readings()

    # 13. valid CSV
    r = client.post("/v1/upload", headers=H, files={"file": ("r.csv", _csv(readings))})
    b = r.json()
    s.check(13, r.status_code == 200 and b["rows_accepted"] == len(readings) == b["rows_received"]
            and len(b["machines_updated"]) == 30 and b["job_id"].startswith("up-"), r.text[:200])
    client.put(f"/v1/registry/machines/{SHADOW}", headers=H, json={"machine_type": "screw_compressor"})
    swap_at = readings[readings["pump_id"] == SWAPPED]["timestamp"].iloc[-10]

    # 20. registry event: sensor replaced, then the machine shows unverified
    r = client.post("/v1/registry/events", headers=OP, json={
        "kind": "sensor_replaced", "machine_id": SWAPPED, "sensor": "vibration_mm_s",
        "occurred_at": pd.Timestamp(swap_at).strftime("%Y-%m-%dT%H:%M:%SZ"), "note": "new sensor", "actor": "Ben"})
    ev = client.get("/v1/registry/events", headers=OP).json()["events"]
    s.check(20, r.status_code == 201 and r.json()["id"].startswith("ev-") and ev[0]["id"] == r.json()["id"]
            and ev[0]["kind"] == "sensor_replaced", r.text[:200])

    ms = timed("GET /machines (first, scores the fleet)", lambda: client.get("/v1/machines", headers=OP))
    assert ms.status_code == 200, ms.text
    first = {m["id"]: m for m in ms.json()["machines"]}
    # Models without the quarantined / swapped sensor are built in the background; until then the
    # machine's failure risk is withheld (never scored with the bad sensor) and it raises no alert.
    pending = first[QUARANTINED]
    pending_ok = pending["risk"] is None and "withheld" in pending["drift"]["note"] and pending["open_alerts"] == 0
    t0 = time.perf_counter()
    wait_for_fallbacks(120)
    timings["fallback models built in the background"] = time.perf_counter() - t0
    timed("GET /machines (after the fallback models)", lambda: client.get("/v1/machines", headers=OP))
    ms = {m["id"]: m for m in client.get("/v1/machines", headers=OP).json()["machines"]}
    timed("GET /machines (cached)", lambda: client.get("/v1/machines", headers=OP))

    # 1. healthy machine
    m = ms[HEALTHY]
    s.check(1, m["risk"] is not None and m["risk"] < 0.3 and m["drift"]["state"] == "normal",
            f"risk {m['risk']}, drift {m['drift']['state']}")

    # 2. bearing wear, act now
    d = timed("GET /machines/{id}", lambda: client.get(f"/v1/machines/{ACT_NOW}", headers=OP)).json()
    s.check(2, d["risk"] >= 0.8 and d["rul_hours"] is not None and d["rul_hours"] < 30 and d["risk_trend"] == "up"
            and d["open_alerts"] == 1 and d["rul_p10_hours"] is None and d["rul_p90_hours"] is None,
            f"risk {d['risk']}, rul {d['rul_hours']} h, trend {d['risk_trend']}, open {d['open_alerts']}; P10/P90 null")

    # 3. quarantined sensor
    d = client.get(f"/v1/machines/{QUARANTINED}", headers=OP).json()
    q = {x["key"]: x["quarantined"] for x in d["sensors"]}
    s.check(3, pending_ok and d["drift"]["state"] == "quarantined_sensor" and d["drift"]["sensors"] == ["bearing_temp_c"]
            and q["bearing_temp_c"] and not q["vibration_mm_s"] and d["drift"]["since"] is not None
            and d["risk"] is not None and "withheld" not in d["drift"]["note"],
            f"before fallback: risk {pending['risk']}; after: risk {d['risk']}, drift {d['drift']}")

    # 4 and 20. unverified after the sensor swap
    d = client.get(f"/v1/machines/{SWAPPED}", headers=OP).json()
    ok4 = d["drift"]["state"] == "unverified" and d["drift"]["sensors"] == ["vibration_mm_s"] \
        and "no baseline" in d["drift"]["note"]
    s.check(4, ok4, f"drift {d['drift']}")
    s.check(20, ok4, "machine did not show unverified")

    # 5. shadow
    d = client.get(f"/v1/machines/{SHADOW}", headers=OP).json()
    s.check(5, d["drift"]["state"] == "shadow" and "not used for alerting" in d["drift"]["note"]
            and d["open_alerts"] == 0, f"drift {d['drift']}")

    # 6. RUL unknown
    d = client.get(f"/v1/machines/{SHORT}", headers=OP).json()
    s.check(6, d["rul_hours"] is None and d["rul_steps"] is None, f"rul {d['rul_hours']}")

    # 7. unknown machine
    r = client.get("/v1/machines/M-9999", headers=OP)
    s.check(7, r.status_code == 404 and _code(r) == "not_found", r.text[:200])

    # ---------- alerts ----------
    open_ = client.get("/v1/alerts?status=open", headers=OP).json()["alerts"]
    by_machine = {a["machine_id"]: a for a in open_}
    assert ACT_NOW in by_machine, [a["machine_id"] for a in open_]
    a_main = by_machine[ACT_NOW]
    others = [a for a in open_ if a["machine_id"] != ACT_NOW]
    assert len(others) >= 2, "need three open alerts for scenarios 9-12"

    # 8. explain
    _FakeServer.reply = "SUMMARY: the bearing is wearing. Vibration and bearing temperature are rising together."
    r = timed("POST /alerts/{id}/explain (local fake AI)",
              lambda: client.post(f"/v1/alerts/{a_main['id']}/explain", headers=OP, json={}))
    b = r.json()
    s.check(8, r.status_code == 200 and b["text"] == _FakeServer.reply and not b["fallback_used"]
            and b["provider"] == "openai_compatible" and b["model"] == "llama3.1:8b" and b["latency_ms"] >= 0
            and b["generated_at"].endswith("Z"), r.text[:200])

    # 9. AI provider down (amended: 200 with the template)
    client.put("/v1/config", headers=H, json={"ai_provider": {"base_url": "http://127.0.0.1:9/v1"}})
    r = client.post(f"/v1/alerts/{others[0]['id']}/explain", headers=OP, json={})
    b = r.json()
    s.check(9, r.status_code == 200 and b["fallback_used"] and b["error"] and b["text"].startswith("SUMMARY"),
            r.text[:200])
    client.put("/v1/config", headers=H, json={"ai_provider": {"base_url": fake_llm_server}})

    # 10. log fault found
    r = client.post(f"/v1/alerts/{a_main['id']}/log", headers=OP, json={
        "outcome": "fault_found", "note": "outer race spalling", "operator": "Ben", "failure_mode": "bearing wear",
        "action_taken": "bearing replaced"})
    b = r.json()
    s.check(10, r.status_code == 200 and b["status"] == "fault_found" and b["log"]["operator"] == "Ben"
            and b["log"]["note"] == "outer race spalling", r.text[:200])

    # 11. log false alarm
    r = client.post(f"/v1/alerts/{others[0]['id']}/log", headers=OP,
                    json={"outcome": "false_alarm", "note": "nothing found", "operator": "Ben"})
    s.check(11, r.status_code == 200 and r.json()["status"] == "false_alarm", r.text[:200])

    # 12. log twice
    r = client.post(f"/v1/alerts/{a_main['id']}/log", headers=OP,
                    json={"outcome": "false_alarm", "note": "again", "operator": "Cleo"})
    s.check(12, r.status_code == 409 and _code(r) == "already_logged" and "Ben" in r.json()["error"]["message"]
            and client.get(f"/v1/machines/{ACT_NOW}", headers=OP).json()["alerts"][0]["log"]["operator"] == "Ben",
            r.text[:200])

    # ---------- upload problems: nothing is ingested ----------
    before = client.get(f"/v1/machines/{HEALTHY}", headers=OP).json()["last_step"]
    small = readings[readings["pump_id"] == HEALTHY].tail(5)
    # 14. missing column
    r = client.post("/v1/upload", headers=H, files={"file": ("r.csv", _csv(small.drop(columns="timestamp")))})
    det = r.json().get("error", {}).get("details", [])
    s.check(14, r.status_code == 422 and _code(r) == "validation_failed" and det[0]["row"] is None
            and det[0]["code"] == "missing_column" and det[0]["column"] == "timestamp", r.text[:200])
    # 15. bad rows
    bad = small.copy().astype(str)
    bad.iloc[0, bad.columns.get_loc("vibration_mm_s")] = "n/a"
    bad.iloc[1, bad.columns.get_loc("pump_id")] = "P-999"
    bad.iloc[2, bad.columns.get_loc("timestamp")] = "yesterday"
    r = client.post("/v1/upload", headers=H, files={"file": ("r.csv", _csv(bad))})
    det = r.json().get("error", {}).get("details", [])
    found = {(x["row"], x["column"], x["code"], x["value"]) for x in det}
    s.check(15, r.status_code == 422 and {(1, "vibration_mm_s", "not_numeric", "n/a"),
                                          (2, "pump_id", "unknown_machine", "P-999"),
                                          (3, "timestamp", "bad_timestamp", "yesterday")} <= found, str(det)[:300])
    # 16. file too large
    big = io.BytesIO(b"pump_id,timestamp\n" + b"P-001,2026-01-01T00:00:00Z\n" * 800_000)
    r = client.post("/v1/upload", headers=H, files={"file": ("big.csv", big.getvalue())})
    s.check(16, r.status_code == 413 and _code(r) == "file_too_large", f"{len(big.getvalue()) / 1e6:.1f} MB -> {r.status_code}")
    after = client.get(f"/v1/machines/{HEALTHY}", headers=OP).json()["last_step"]
    for n in (14, 15, 16):
        s.check(n, after == before, "a rejected file changed the readings")

    # ---------- config ----------
    # 18. update config with a key (first, so 17 has a key to not show)
    r = client.put("/v1/config", headers=H, json={"warning_window_hours": 48,
                                                  "ai_provider": {"api_key": "sk-test-SECRET-0042"}})
    b = r.json()
    t1 = b["ai_provider"]["api_key_updated_at"]
    s.check(18, r.status_code == 200 and b["warning_window_hours"] == 48 and b["ai_provider"]["api_key_set"]
            and t1 and "SECRET" not in r.text, r.text[:200])
    # 17. read config
    r = client.get("/v1/config", headers=H)
    b = r.json()
    s.check(17, r.status_code == 200 and b["ai_provider"]["api_key_set"] and "SECRET" not in r.text
            and "api_key" not in b["ai_provider"] and b["ai_provider"]["api_key_updated_at"] == t1
            and b["equipment"][0]["sensors"][0]["limit_high"] == 7.1, r.text[:200])
    # 19. invalid config
    r = client.put("/v1/config", headers=H, json={"warning_window_hours": 0})
    det = r.json().get("error", {}).get("details", [{}])
    s.check(19, r.status_code == 422 and _code(r) == "validation_failed" and det[0].get("code") == "invalid_value"
            and det[0].get("column") == "warning_window_hours", r.text[:200])
    client.put("/v1/config", headers=H, json={"warning_window_hours": 30})

    # ---------- models ----------
    # 21. promote a passing model (amended: shadow run first)
    v2 = _train(client)
    r1 = client.post(f"/v1/models/{v2}/promote", headers=H, json={"by": "Ana", "reason": "retrained"})
    r2 = client.post(f"/v1/models/{v2}/promote", headers=H,
                     json={"by": "Ana", "reason": "shadow reviewed", "end_shadow_early": True})
    s.check(21, r1.status_code == 200 and r1.json()["shadow"] == v2 and r2.status_code == 200
            and r2.json()["production"] == v2 and r2.json()["previous"] == v1,
            f"{r1.status_code} {r1.text[:120]} / {r2.status_code} {r2.text[:120]}")
    # 22. promote blocked: a model that failed a gate, forced from outside the console
    monkeypatch.setattr(lifecycle, "MIN_RECALL", 1.01)  # impossible bar, so the recall gate fails
    v3 = _train(client)
    monkeypatch.setattr(lifecycle, "MIN_RECALL", 0.85)
    m3 = next(m for m in client.get("/v1/models", headers=H).json()["models"] if m["id"] == v3)
    r = client.post(f"/v1/models/{v3}/promote", headers=H,
                    json={"by": "Ana", "reason": "force", "override_failed_gates": True})
    s.check(22, m3["status"] == "failed" and not m3["promotable"] and r.status_code == 409
            and _code(r) == "gates_failed" and any(g["key"] == "recall" for g in r.json()["error"]["details"])
            and client.get("/v1/models", headers=H).json()["production"] == v2, r.text[:200])
    # 23. roll back
    r = client.post("/v1/models/rollback", headers=H, json={"by": "Ana", "reason": "worse in the field"})
    s.check(23, r.status_code == 200 and r.json() == {"production": v1, "previous": None}, r.text[:200])

    # 24. bad key (connection refused and timeouts are console-side)
    r = client.get("/v1/machines", headers={"Authorization": "Bearer not-the-key"})
    s.check(24, r.status_code == 401 and _code(r) == "unauthorized", r.text[:200])
    # 25. slow: the console's behaviour; here, the slowest call measured above must finish inside 15 s
    slowest = max(v for k, v in timings.items() if k.startswith(("GET", "POST")))
    s.check(25, slowest < 15, f"slowest call {slowest:.1f} s")

    with capsys.disabled():
        print("\nscenario  result  detail")
        for n in range(1, 26):
            ok, detail = s.results.get(n, (False, "not run"))
            print(f"{n:>8}  {'pass' if ok else 'FAIL'}    {detail}")
        print("timings: " + "; ".join(f"{k} {v:.2f} s" for k, v in timings.items()))
    failed = [n for n in range(1, 26) if not s.results.get(n, (False,))[0]]
    assert not failed, f"scenarios failed: {failed}: " + "; ".join(f"{n}: {s.results.get(n, (0, 'not run'))[1]}"
                                                                     for n in failed)
