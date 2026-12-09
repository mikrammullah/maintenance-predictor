"""REST API over the predictor, for a separate web UI (for example one built in Floot).

Run:  uvicorn mpredict.api:app --host 0.0.0.0 --port 8000

Auth: every endpoint except GET /health needs the header `X-API-Key`. Two keys, two roles:
- PREDICTOR_OPERATOR_KEY: machines, alerts (log, explain) and change events.
- PREDICTOR_ADMIN_KEY: everything, including upload, config, models, jobs and machine types.
An operator key on an admin endpoint gets 403. If PREDICTOR_ADMIN_KEY is not set, every call is
refused (fails closed). Call the API from the UI's server side only: a key in browser code can be
read by anyone who opens the page.

AI provider keys are write-only: PUT /config can set or remove them, and nothing returns them.

Data source: the site's own data once an admin has set it up (PUT /config, POST /upload,
POST /models/train, then promote). Until then, if PREDICTOR_DEMO=1, the NASA turbofan demo
is served, and every response says so in `source`.
"""
from __future__ import annotations

import copy
import hmac
import io
import os
import importlib.util
import json
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path
from datetime import datetime, timezone
from typing import Literal

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Query, Security, UploadFile
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from . import feedback, lifecycle, llm, memory, registry
from .data import DataSpec, load_cmapss_fd001, to_canonical
from .guarded import MODE_LABELS, FallbackCache, score_guarded
from .models import Predictor
from .pipeline import ARTIFACTS, build_facts, count_failures
from .settings import KEY_VARS, SiteSettings, secret_source, set_secret, settings_path, site_dir

API_VERSION = "1.0.0"
TREND_ROWS = 200  # rows of history returned per machine
DEMO_SOURCE = "demo-cmapss"

app = FastAPI(
    title="Maintenance Predictor API",
    version=API_VERSION,
    description="Failure prediction, drift checks, gated retraining and AI explanations. "
                "Predictions come from the ML model; the AI only explains them. "
                "Send `X-API-Key` on every call except /health, from your server, never from a browser. Operator key: "
                "machines, alerts, change events. Admin key: everything.",
)
_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _role_of(key: str | None) -> str | None:
    admin = os.getenv("PREDICTOR_ADMIN_KEY", "")
    operator = os.getenv("PREDICTOR_OPERATOR_KEY", "")
    if not admin:
        raise HTTPException(503, "PREDICTOR_ADMIN_KEY is not set on the server, so every call is refused.")
    if operator and hmac.compare_digest(operator.encode(), admin.encode()):
        raise HTTPException(503, "PREDICTOR_OPERATOR_KEY must differ from PREDICTOR_ADMIN_KEY.")
    if not key:
        return None
    if hmac.compare_digest(key.encode(), admin.encode()):
        return "admin"
    if operator and hmac.compare_digest(key.encode(), operator.encode()):
        return "operator"
    return None


def require_operator(key: str | None = Security(_key_header)) -> str:
    """Operator endpoints accept the operator key or the admin key."""
    role = _role_of(key)
    if role is None:
        raise HTTPException(401, "Missing or wrong X-API-Key.")
    return role


def require_admin(key: str | None = Security(_key_header)) -> str:
    role = _role_of(key)
    if role is None:
        raise HTTPException(401, "Missing or wrong X-API-Key.")
    if role != "admin":
        raise HTTPException(403, "This endpoint needs the admin key.")
    return role


operator_auth = [Depends(require_operator)]
admin_auth = [Depends(require_admin)]


# ---------------- schemas ----------------
Mode = Literal["normal", "rebaselining", "low_confidence", "unverified", "shadow"]
Outcome = Literal["failure_confirmed", "fault_found", "false_alarm"]


class Health(BaseModel):
    status: str
    version: str
    source: Literal["site", "demo-cmapss", "not_set_up"]
    live_model: str | None
    llm_provider: str


class UploadResult(BaseModel):
    purpose: Literal["readings", "training"]
    rows: int
    machines: int
    sensors: list[str]
    failures_in_file: int | None = None
    next_step: str


class PackageResult(BaseModel):
    purpose: Literal["readings", "training"]
    rows: int
    machines: int
    sensors: list[str]
    failures_in_file: int | None = None
    machine_types_registered: int
    sensor_descriptions_set: int
    past_cases_imported: int = Field(description="failures.csv rows saved to AI memory as WO-... cases")
    data_origin: str | None = Field(description="From manifest.json: real or simulated")
    warnings: list[str]
    not_used: list[str] = Field(description="Files in the package the app does not read yet")
    next_step: str


class MachineSummary(BaseModel):
    machine_id: str
    machine_type: str | None
    step: int
    alert: bool = Field(description="An alert operators should see (false in shadow mode).")
    failure_probability: float | None = Field(description="Within horizon_steps; null in anomaly-only modes.")
    predicted_remaining_steps: float | None
    anomaly_percentile: float
    mode: Mode
    mode_label: str


class Driver(BaseModel):
    sensor: str
    current_avg: float | None = None
    change_vs_baseline: float | None = None
    z: float


class Point(BaseModel):
    t: int
    value: float | None


class MachineDetail(MachineSummary):
    horizon_steps: int
    alert_threshold: float | None
    drivers: list[Driver]
    risk_history: list[Point] = Field(description="failure probability, or anomaly percentile in anomaly-only mode")
    sensor_trends: dict[str, list[Point]] = Field(description="rolling mean per sensor, last 200 rows")
    inspection_log: list[dict]
    change_events: list[dict]


class Machines(BaseModel):
    source: str
    live_model: str | None
    prediction_mode: Literal["failure prediction", "anomaly only"]
    mode_reason: str | None
    horizon_steps: int
    machines: list[MachineSummary]


class Alert(BaseModel):
    id: str = Field(description="The machine id: one open alert per machine.")
    machine_id: str
    step: int
    failure_probability: float | None
    predicted_remaining_steps: float | None
    anomaly_percentile: float
    mode: Mode
    mode_label: str
    top_drivers: list[Driver]
    last_log: dict | None


class LogIn(BaseModel):
    outcome: Outcome
    failure_mode: str = Field("", description="What failed or was found. Required unless false_alarm.")
    action_taken: str = ""
    inspector: str = Field(..., min_length=1)
    notes: str = ""


class LogOut(BaseModel):
    id: int
    case_id: str | None = Field(description="AI memory case created from this log (not for false alarms).")


class ExplainIn(BaseModel):
    notes: str | None = None


class ExplainOut(BaseModel):
    text: str | None = Field(description="What to show. A fixed-template text if the AI's failed a check.")
    provider: str
    prompt_version: str | None
    fallback_used: bool
    unsupported_numbers: list[str]
    unsupported_case_ids: list[str]
    error: str | None
    facts: dict


class ConfigIn(BaseModel):
    equipment_type: str | None = None
    sample_interval: float | None = Field(None, gt=0)
    sample_unit: Literal["seconds", "minutes", "hours", "days", "cycles"] | None = None
    horizon_steps: int | None = Field(None, ge=1)
    min_failures: int | None = Field(None, ge=1)
    sensor_descriptions: dict[str, str] | None = None
    data_spec: dict | None = Field(None, description="machine_col, time_col, sensor_cols, and at most one of "
                                                     "failed_col / run_to_failure / rul_col")
    llm_provider: Literal["anthropic", "openai", "gemini", "openai_compatible", "none"] | None = None
    llm_model: str | None = None
    llm_base_url: str | None = None
    prompt_version: str | None = None
    api_keys: dict[str, str | None] | None = Field(
        None, description="Write-only. Variable name -> new key, or null to remove. Never returned.")


class ConfigOut(BaseModel):
    settings: dict
    api_keys: dict[str, str] = Field(description="Variable name -> 'secrets file', 'environment' or 'not set'.")
    prompt_versions: list[str]
    retrain_needed: bool
    retrain_reason: str | None


class EventIn(BaseModel):
    machine_id: str
    event_type: Literal["sensor_swap", "recalibration", "firmware_update", "new_machine"]
    step: int = Field(..., ge=0)
    logged_by: str = Field(..., min_length=1)
    sensor: str = Field("*", description="Sensor name, or * for all sensors")
    note: str = ""


class MachineTypeIn(BaseModel):
    machine_type: str = Field(..., min_length=1)


class ModelInfo(BaseModel):
    model: str
    status: str
    dataset: str
    created_at: str
    by: str
    mode_reason: str | None
    metrics: dict
    champion_metrics: dict | None
    gates: list[dict]
    warning: str | None
    promotable: bool = Field(description="True when /models/{id}/promote would succeed now.")
    next_step: str


class Models(BaseModel):
    live: str | None
    shadow: str | None
    retrain_suggested: list[str]
    models: list[ModelInfo]
    history: list[dict]


class ActionIn(BaseModel):
    by: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)


class PromoteIn(ActionIn):
    end_shadow_early: bool = False
    override_failed_gates: bool = Field(False, description="Only allowed when no model is live yet.")


class TrainIn(BaseModel):
    by: str = Field(..., min_length=1)


class Job(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    started_at: str
    finished_at: str | None = None
    model: str | None = None
    result: str | None = None
    error: str | None = None


# ---------------- scoring, cached ----------------
_cache: dict = {}
_cache_lock = threading.Lock()


def _readings_path():
    return site_dir() / "readings.csv"


def _mtime(p) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def _site_spec(site: SiteSettings, for_scoring: bool) -> DataSpec:
    kw = dict(site.data_spec or {})
    if for_scoring:
        kw = {k: v for k, v in kw.items() if k not in {"run_to_failure", "rul_col", "failed_col"}}
    return DataSpec(**kw)


def _source() -> str:
    site = SiteSettings.load()
    if site and site.data_spec and (lifecycle.state()["live"] or (site_dir() / "model.joblib").exists()):
        return "site"
    if os.getenv("PREDICTOR_DEMO") == "1" and (ARTIFACTS / "model_fd001.joblib").exists():
        return DEMO_SOURCE
    return "not_set_up"


def _score() -> dict:
    """Score the latest readings. Cached until the readings, settings, model or registry change."""
    src = _source()
    if src == "not_set_up":
        raise HTTPException(409, "Not set up: PUT /config, POST /upload?purpose=training, POST /models/train, "
                                 "then promote a model.")
    st = lifecycle.state()
    ev = registry.change_events("site") if src == "site" else pd.DataFrame()
    types = registry.machine_types("site") if src == "site" else {}
    key = (src, st["live"], st["shadow"], _mtime(_readings_path()), _mtime(site_dir() / "training.csv"),
           _mtime(site_dir() / "model.joblib"), len(ev), tuple(sorted(types.items())), _mtime(settings_path()))
    with _cache_lock:
        if _cache.get("key") == key:
            return _cache["value"]
        value = _score_uncached(src, st, ev, types)
        _cache.clear()
        _cache.update(key=key, value=value)
        return value


def _score_uncached(src: str, st: dict, ev: pd.DataFrame, types: dict) -> dict:
    if src == DEMO_SOURCE:
        pred = Predictor.load(ARTIFACTS / "model_fd001.joblib")
        _, test = load_cmapss_fd001()
        df = test.drop(columns="rul")
        df["machine_id"] = df["machine_id"].astype(str)
        scored = pred.predict(df)
        scored["mode"], scored["alert_shown"] = "normal", scored["alert"]
        return {"source": src, "pred": pred, "scored": scored, "df": df, "live": None, "horizon": pred.horizon,
                "equipment": "turbofan engine (NASA simulation)", "unit": "cycles", "descriptions": {}}
    site = SiteSettings.load()
    path = _readings_path() if _readings_path().exists() else site_dir() / "training.csv"
    if not path.exists():
        raise HTTPException(409, "No readings yet: POST /upload with the latest readings.")
    try:
        df = to_canonical(pd.read_csv(path), _site_spec(site, for_scoring=True))
    except Exception as e:
        raise HTTPException(422, f"Stored readings no longer match the column mapping: {e}") from e
    live = lifecycle.live_model()
    monitor = fallbacks = trained = None
    if live:
        pred, monitor, rep = live
        fallbacks = FallbackCache(pred, None, lifecycle.root() / "models" / rep["model"] / "fallbacks")
        trained = set(rep.get("trained_types") or []) or None
    else:
        pred = Predictor.load(site_dir() / "model.joblib")
    if pred.horizon != site.horizon_steps:  # never show probabilities for a window the model wasn't trained for
        pred = copy.copy(pred)
        pred.has_labels = False
        pred.mode_reason = (f"Model trained for a {pred.horizon}-step window but settings say {site.horizon_steps}: "
                            "anomaly detection only until a new version is trained.")
    if fallbacks is not None:
        fallbacks.base, fallbacks.train_df = pred, lifecycle.train_rows(st["live"])
    scored, _ = score_guarded(pred, monitor, df, ev, fallbacks, types, trained)
    sh = lifecycle.shadow_model()
    if sh is not None:
        lifecycle.log_shadow_alerts(sh[0], sh[1].predict(df))
    if st["live"]:
        lifecycle.log_shadow_alerts(st["live"], scored)
    unit = f"{site.sample_unit} (one row = {site.sample_interval:g} {site.sample_unit})"
    return {"source": src, "pred": pred, "scored": scored, "df": df, "live": st["live"], "horizon": site.horizon_steps,
            "equipment": site.equipment_type, "unit": unit, "descriptions": site.sensor_descriptions or {}}


def _f(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def _summary(row, pred: Predictor, types: dict) -> dict:
    mode = row.get("mode", "normal")
    return {"machine_id": str(row["machine_id"]), "machine_type": types.get(str(row["machine_id"])),
            "step": int(row["t"]), "alert": bool(row["alert_shown"]),
            "failure_probability": _f(row.get("fail_prob")) if pred.has_labels else None,
            "predicted_remaining_steps": _f(row.get("rul_pred")) if pred.has_labels else None,
            "anomaly_percentile": round(float(min(row["anomaly_pct"], 100.0)), 1),
            "mode": mode, "mode_label": MODE_LABELS[mode]}


def _latest(s: dict) -> pd.DataFrame:
    return s["scored"].sort_values("t").groupby("machine_id").tail(1)


def _machine_rows(s: dict, machine_id: str) -> pd.DataFrame:
    m = s["scored"][s["scored"]["machine_id"].astype(str) == machine_id].sort_values("t")
    if m.empty:
        raise HTTPException(404, f"No machine {machine_id!r} in the latest readings.")
    return m


def _drivers(pred: Predictor, row) -> list[dict]:
    return [{k: (float(v) if isinstance(v, (int, float)) and k != "sensor" else v) for k, v in d.items()}
            for d in pred.drivers(row)]


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v) for k, v in r.items()}
            for r in df.to_dict("records")]


# ---------------- endpoints ----------------
@app.get("/health", response_model=Health, tags=["status"])
def health():
    return {"status": "ok", "version": API_VERSION, "source": _source(), "live_model": lifecycle.state()["live"],
            "llm_provider": llm.current_config()["provider"]}


@app.post("/upload", response_model=UploadResult, dependencies=admin_auth, tags=["data"])
async def upload(file: UploadFile = File(..., description="CSV, one row per machine per reading"),
                 purpose: Literal["readings", "training"] = Query("readings")):
    site = SiteSettings.load()
    if not site or not site.data_spec:
        raise HTTPException(409, "Set data_spec (the column mapping) with PUT /config first.")
    raw_bytes = await file.read()
    try:
        raw = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as e:
        raise HTTPException(422, {"errors": [f"Not a readable CSV: {e}"]}) from e
    spec = _site_spec(site, for_scoring=purpose == "readings")
    missing = [c for c in [spec.machine_col, spec.time_col, *spec.sensor_cols, spec.failed_col, spec.rul_col]
               if c and c not in raw.columns]
    if missing:
        raise HTTPException(422, {"errors": [f"Missing column: {c}" for c in missing]})
    try:
        df = to_canonical(raw, spec)
    except Exception as e:
        raise HTTPException(422, {"errors": [str(e)]}) from e
    site_dir().mkdir(parents=True, exist_ok=True)
    target = _readings_path() if purpose == "readings" else site_dir() / "training.csv"
    target.write_bytes(raw_bytes)
    out = {"purpose": purpose, "rows": len(df), "machines": int(df["machine_id"].nunique()),
           "sensors": spec.sensor_cols,
           "next_step": "GET /machines" if purpose == "readings" else "POST /models/train"}
    if purpose == "training":
        out["failures_in_file"] = count_failures(df)
    return out


PACKAGE_FILES = {"telemetry.csv", "machines.csv", "sensors.csv", "failures.csv", "maintenance.csv", "errors.csv",
                 "manifest.json"}
MAX_PACKAGE_BYTES = 500 * 1024 * 1024  # uncompressed
_VALIDATOR = Path(__file__).resolve().parent.parent / "scripts" / "validate_upload.py"


def _validate_package(folder: Path) -> tuple[list[str], list[str]]:
    spec = importlib.util.spec_from_file_location("validate_upload", _VALIDATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.validate_package(folder, with_warnings=True)


def _unzip_package(data: bytes, dest: Path) -> list[str]:
    """Extract only the known v1 file names, flat, from the zip root or one top folder.
    Never trusts paths inside the zip, and refuses zip bombs."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise HTTPException(422, {"errors": [f"Not a zip file: {e}"], "warnings": []}) from e
    infos = [i for i in zf.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/")]
    if sum(i.file_size for i in infos) > MAX_PACKAGE_BYTES:
        raise HTTPException(413, "Package is larger than 500 MB uncompressed.")
    found, extra = {}, []
    for i in infos:
        parts = i.filename.replace("\\", "/").split("/")
        name = parts[-1]
        if name in PACKAGE_FILES and len(parts) <= 2:
            if name in found:
                raise HTTPException(422, {"errors": [f"{name} appears twice in the zip"], "warnings": []})
            found[name] = i
        else:
            extra.append(i.filename)
    for name, i in found.items():
        (dest / name).write_bytes(zf.read(i))
    return extra


@app.post("/upload/package", response_model=PackageResult, dependencies=admin_auth, tags=["data"])
async def upload_package(file: UploadFile = File(..., description="Zip of an upload-format v1 package"),
                         purpose: Literal["readings", "training"] = Query("training")):
    """Upload a whole v1 package (docs/upload_format.md) in one call. It is validated first; any
    error rejects the whole package (422) and nothing is saved.

    - telemetry.csv becomes the training data (or the latest readings). For training, the column
      mapping is set from the package; for readings, the sensors must match the current mapping.
    - machines.csv sets machine types; sensors.csv sets sensor descriptions (with units).
    - failures.csv rows become past cases the AI can cite (WO-...). Failure labels come from the
      `failed` column in telemetry.csv, which the validator checks against failures.csv.
    - maintenance.csv and errors.csv are not used yet."""
    data = await file.read()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        extra = _unzip_package(data, folder)
        try:
            errors, warnings = _validate_package(folder)
        except Exception as e:  # a validator crash must still reject the package, not save it
            errors, warnings = [f"The package could not be validated ({type(e).__name__}: {e})"], []
        if errors:
            raise HTTPException(422, {"errors": errors, "warnings": warnings})
        telemetry = pd.read_csv(folder / "telemetry.csv", dtype={"machine_id": str})
        sensors = [c for c in telemetry.columns if c not in ("machine_id", "timestamp", "failed")]
        site = SiteSettings.load() or SiteSettings()
        if purpose == "training":
            site.data_spec = {"machine_col": "machine_id", "time_col": "timestamp", "sensor_cols": sensors,
                              "name": "upload v1", **({"failed_col": "failed"} if "failed" in telemetry else {})}
        elif not site.data_spec or set(site.data_spec.get("sensor_cols", [])) != set(sensors):
            raise HTTPException(422, {"errors": ["These readings' sensors do not match the training data's: "
                                                 f"{sorted(sensors)} vs {sorted((site.data_spec or {}).get('sensor_cols', []))}"],
                                      "warnings": warnings})
        try:
            df = to_canonical(telemetry, _site_spec(site, for_scoring=purpose == "readings"))
        except Exception as e:
            raise HTTPException(422, {"errors": [str(e)], "warnings": warnings}) from e

        # Everything checked: now save.
        site_dir().mkdir(parents=True, exist_ok=True)
        target = _readings_path() if purpose == "readings" else site_dir() / "training.csv"
        target.write_bytes((folder / "telemetry.csv").read_bytes())
        n_types = n_desc = n_cases = 0
        if (folder / "machines.csv").exists():
            for r in pd.read_csv(folder / "machines.csv", dtype=str).itertuples():
                registry.register_machine("site", r.machine_id, r.machine_type)
                n_types += 1
        if (folder / "sensors.csv").exists():
            sd = pd.read_csv(folder / "sensors.csv", dtype=str).fillna("")
            desc = {r.sensor: ", ".join(x for x in [getattr(r, "description", ""),
                                                    f"unit: {r.unit}" if r.unit else ""] if x)
                    for r in sd.itertuples()}
            site.sensor_descriptions = {**(site.sensor_descriptions or {}), **desc}
            n_desc = len(desc)
        site.save()
        if (folder / "failures.csv").exists():
            types = registry.machine_types("site")
            for r in pd.read_csv(folder / "failures.csv", dtype=str).fillna("").itertuples():
                stamp = r.timestamp.replace(":", "").replace("-", "")[:13]
                comp = getattr(r, "component", "") or "unspecified component"
                memory.add_case(site_source="site", machine_id=r.machine_id, failure_mode=f"{comp} failure",
                                source="work_order", case_id=f"WO-{r.machine_id}-{stamp}-{comp}".replace(" ", "_"),
                                machine_type=types.get(r.machine_id, ""), outcome="failure_confirmed", symptoms=[])
                n_cases += 1
        not_used = sorted(n for n in ("maintenance.csv", "errors.csv") if (folder / n).exists())
        origin = None
        if (folder / "manifest.json").exists():
            man = json.loads((folder / "manifest.json").read_text())
            origin = man.get("data_origin")
            (site_dir() / "manifest.json").write_text(json.dumps(man, indent=2))
    return {"purpose": purpose, "rows": len(df), "machines": int(df["machine_id"].nunique()), "sensors": sensors,
            "failures_in_file": count_failures(df) if purpose == "training" else None,
            "machine_types_registered": n_types, "sensor_descriptions_set": n_desc, "past_cases_imported": n_cases,
            "data_origin": origin, "warnings": warnings, "not_used": not_used + [f"{x} (not a v1 file name)" for x in extra],
            "next_step": "POST /models/train" if purpose == "training" else "GET /machines"}


@app.get("/machines", response_model=Machines, dependencies=operator_auth, tags=["operator"])
def machines():
    s = _score()
    pred, types = s["pred"], registry.machine_types("site") if s["source"] == "site" else {}
    rows = [_summary(r, pred, types) for _, r in _latest(s).iterrows()]
    key = (lambda r: -(r["failure_probability"] or 0)) if pred.has_labels else (lambda r: -r["anomaly_percentile"])
    return {"source": s["source"], "live_model": s["live"],
            "prediction_mode": "failure prediction" if pred.has_labels else "anomaly only",
            "mode_reason": pred.mode_reason or None, "horizon_steps": s["horizon"], "machines": sorted(rows, key=key)}


@app.get("/machines/{machine_id}", response_model=MachineDetail, dependencies=operator_auth, tags=["operator"])
def machine(machine_id: str):
    s = _score()
    pred, src = s["pred"], s["source"]
    m = _machine_rows(s, machine_id)
    row = m.iloc[-1]
    types = registry.machine_types("site") if src == "site" else {}
    tail = m.tail(TREND_ROWS)
    risk_col = "fail_prob" if pred.has_labels else "anomaly_pct"
    return {**_summary(row, pred, types), "horizon_steps": s["horizon"],
            "alert_threshold": round(pred.threshold, 4) if pred.has_labels else None,
            "drivers": _drivers(pred, row),
            "risk_history": [{"t": int(t), "value": _f(v)} for t, v in zip(tail["t"], tail[risk_col])],
            "sensor_trends": {c: [{"t": int(t), "value": _f(v)} for t, v in zip(tail["t"], tail[f"{c}__mean"])]
                              for c in pred.sensors},
            "inspection_log": _records(feedback.list_feedback(src, machine_id)),
            "change_events": _records(registry.change_events("site", machine_id)) if src == "site" else []}


@app.get("/alerts", response_model=list[Alert], dependencies=operator_auth, tags=["operator"])
def alerts():
    s = _score()
    pred, src = s["pred"], s["source"]
    out = []
    for _, r in _latest(s).iterrows():
        if not r["alert_shown"]:
            continue
        mid = str(r["machine_id"])
        log = feedback.list_feedback(src, mid)
        summ = _summary(r, pred, {})
        out.append({"id": mid, "machine_id": mid, "step": summ["step"],
                    "failure_probability": summ["failure_probability"],
                    "predicted_remaining_steps": summ["predicted_remaining_steps"],
                    "anomaly_percentile": summ["anomaly_percentile"], "mode": summ["mode"],
                    "mode_label": summ["mode_label"], "top_drivers": _drivers(pred, r)[:3],
                    "last_log": _records(log.head(1))[0] if len(log) else None})
    return sorted(out, key=lambda a: -(a["failure_probability"] or a["anomaly_percentile"] / 100))


@app.post("/alerts/{alert_id}/log", response_model=LogOut, dependencies=operator_auth, tags=["operator"])
def log_alert(alert_id: str, body: LogIn):
    """Log what was found. Works for any machine, not only one in alert: a failure the model
    missed is the most important record."""
    s = _score()
    m = _machine_rows(s, alert_id)
    row = m.iloc[-1]
    try:
        fid = feedback.add_feedback(
            source=s["source"], machine_id=alert_id, step=int(row["t"]), outcome=body.outcome,
            inspector=body.inspector, failure_mode=body.failure_mode, action_taken=body.action_taken,
            notes=body.notes, alert=bool(row["alert_shown"]), fail_prob=_f(row.get("fail_prob")),
            rul_pred=_f(row.get("rul_pred")), anomaly_pct=float(row["anomaly_pct"]))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    case_id = None
    if body.outcome != "false_alarm":
        case_id = memory.add_case(site_source=s["source"], machine_id=alert_id, failure_mode=body.failure_mode,
                                  machine_type=registry.machine_types("site").get(alert_id, ""),
                                  step=int(row["t"]), outcome=body.outcome, action=body.action_taken,
                                  drivers=s["pred"].drivers(row))
    return {"id": int(fid) if fid is not None else 0, "case_id": case_id}


@app.post("/alerts/{alert_id}/explain", response_model=ExplainOut, dependencies=operator_auth, tags=["operator"])
def explain(alert_id: str, body: ExplainIn | None = None):
    s = _score()
    pred, src = s["pred"], s["source"]
    m = _machine_rows(s, alert_id)
    row = m.iloc[-1]
    past = feedback.list_feedback(src, alert_id)
    history = [{"step": int(r.step), "outcome": feedback.OUTCOMES[r.outcome], "found": r.failure_mode or None,
                "action": r.action_taken or None} for r in past.head(3).itertuples()]
    cases = memory.similar_cases(src, alert_id, registry.machine_types("site").get(alert_id, ""), pred.drivers(row))
    facts = build_facts(pred, s["scored"], m["machine_id"].iloc[0], (body.notes if body else None) or None,
                        s["descriptions"], s["equipment"], s["unit"], history, past_cases=cases, mode=row.get("mode"))
    r = llm.explain(facts)
    if r["error"] and r["text"] is None:
        r["text"], r["fallback_used"] = llm.template_explanation(facts), True
    return {**{k: r.get(k) for k in ("text", "provider", "prompt_version", "fallback_used", "unsupported_numbers",
                                     "unsupported_case_ids", "error")}, "facts": facts}


def _config_out(site: SiteSettings) -> dict:
    live = lifecycle.live_model()
    reason = None
    if live and live[0].horizon != site.horizon_steps:
        reason = f"live model uses a {live[0].horizon}-step horizon, settings say {site.horizon_steps}"
    elif live and site.data_spec and set(live[0].sensors) - set(site.data_spec.get("sensor_cols", [])):
        reason = "the live model uses sensors that are no longer in the column mapping"
    return {"settings": site.__dict__.copy(), "api_keys": {v: secret_source(v) for v in KEY_VARS.values()},
            "prompt_versions": llm.prompt_versions(), "retrain_needed": reason is not None, "retrain_reason": reason}


@app.get("/config", response_model=ConfigOut, dependencies=admin_auth, tags=["admin"])
def get_config():
    return _config_out(SiteSettings.load() or SiteSettings())


@app.put("/config", response_model=ConfigOut, dependencies=admin_auth, tags=["admin"])
def put_config(body: ConfigIn):
    site = SiteSettings.load() or SiteSettings()
    changes = body.model_dump(exclude_unset=True, exclude={"api_keys"})
    if "data_spec" in changes and changes["data_spec"] is not None:
        try:
            DataSpec(**changes["data_spec"])
        except TypeError as e:
            raise HTTPException(422, f"Bad data_spec: {e}") from e
    if changes.get("prompt_version") and changes["prompt_version"] not in llm.prompt_versions():
        raise HTTPException(422, f"Unknown prompt_version; have {llm.prompt_versions()}")
    for k, v in changes.items():
        setattr(site, k, v)
    try:
        for var, value in (body.api_keys or {}).items():
            if var not in KEY_VARS.values():
                raise ValueError(f"Unknown key name {var}; use one of {sorted(KEY_VARS.values())}")
            set_secret(var, value or None)
        site.save()
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return _config_out(site)


@app.post("/registry/events", dependencies=operator_auth, tags=["admin"], status_code=201)
def add_event(body: EventIn):
    try:
        eid = registry.log_change("site", body.machine_id, body.event_type, body.step, body.logged_by,
                                  body.sensor, body.note)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"id": eid, "rebaseline_rows": registry.REBASELINE_STEPS}


@app.get("/registry/events", dependencies=operator_auth, tags=["admin"])
def list_events(machine_id: str | None = None):
    return _records(registry.change_events("site", machine_id))


@app.put("/registry/machines/{machine_id}", dependencies=admin_auth, tags=["admin"])
def set_machine_type(machine_id: str, body: MachineTypeIn):
    registry.register_machine("site", machine_id, body.machine_type)
    return {"machine_id": machine_id, "machine_type": body.machine_type.strip()}


def _model_info(rep: dict, st: dict) -> dict:
    status = rep["status"]
    promotable, nxt = False, "none"
    if status == "candidate":
        promotable = True
        nxt = "promote: goes live" if st["live"] is None else f"promote: starts a {lifecycle.SHADOW_DAYS}-day shadow run"
    elif status == "shadow":
        chk = lifecycle.shadow_check(rep["model"])
        promotable = chk["done"] and not chk["missed"]
        nxt = ("promote: goes live" if promotable else
               f"shadow run until {rep['shadow_until']} ({chk['detail']}); end_shadow_early needs a reason")
    elif status == "rejected" and st["live"] is None:
        nxt = "failed a gate; can go live only with override_failed_gates, because no model is live yet"
    return {"model": rep["model"], "status": status, "dataset": rep["dataset"], "created_at": rep["created_at"],
            "by": rep["by"], "mode_reason": rep.get("mode_reason"), "metrics": rep["challenger_metrics"],
            "champion_metrics": rep.get("champion_metrics"), "gates": rep["gates"], "warning": rep.get("warning"),
            "promotable": promotable, "next_step": nxt}


@app.get("/models", response_model=Models, dependencies=admin_auth, tags=["admin"])
def models():
    st = lifecycle.state()
    return {"live": st["live"], "shadow": st["shadow"], "retrain_suggested": lifecycle.retrain_reasons(),
            "models": [_model_info(r, st) for r in reversed(lifecycle.list_models())], "history": st["history"]}


@app.post("/models/{model_id}/promote", response_model=ModelInfo, dependencies=admin_auth, tags=["admin"])
def promote(model_id: str, body: PromoteIn):
    """Move a model one step forward: candidate -> shadow run (or live, for the first model);
    shadow -> live. A model that failed an automatic gate is refused (409)."""
    if not (lifecycle.root() / "models" / model_id / "report.json").exists():
        raise HTTPException(404, f"No model {model_id}")
    rep = lifecycle.report(model_id)
    try:
        if rep["status"] in ("candidate", "rejected"):
            lifecycle.approve(model_id, body.by, body.reason, override_failed_gates=body.override_failed_gates)
        elif rep["status"] == "shadow":
            lifecycle.promote(model_id, body.by, body.reason, override_shadow=body.end_shadow_early)
        else:
            raise ValueError(f"{model_id} is {rep['status']}; nothing to promote.")
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    return _model_info(lifecycle.report(model_id), lifecycle.state())


@app.post("/models/{model_id}/reject", response_model=ModelInfo, dependencies=admin_auth, tags=["admin"])
def reject(model_id: str, body: ActionIn):
    if not (lifecycle.root() / "models" / model_id / "report.json").exists():
        raise HTTPException(404, f"No model {model_id}")
    lifecycle.reject(model_id, body.by, body.reason)
    return _model_info(lifecycle.report(model_id), lifecycle.state())


@app.post("/models/rollback", dependencies=admin_auth, tags=["admin"])
def rollback(body: ActionIn):
    try:
        return {"live": lifecycle.rollback(body.by, body.reason)}
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


# ---------------- training runs in the background, one at a time ----------------
_train_lock = threading.Lock()
_jobs: dict[str, dict] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_training(job_id: str, by: str) -> None:
    job = _jobs[job_id]
    try:
        job["status"] = "running"
        site = SiteSettings.load()
        raw = pd.read_csv(site_dir() / "training.csv")
        df = to_canonical(raw, _site_spec(site, for_scoring=False))
        df = feedback.apply_feedback_labels(df, feedback.confirmed_failures("site"))
        version = lifecycle.snapshot_dataset(df, site.data_spec, by=by)
        mid = lifecycle.train_challenger(version, site, by=by, types=registry.machine_types("site"))
        rep = lifecycle.report(mid)
        job.update(status="done", model=mid, result=f"{mid} is {rep['status']}. {rep['mode_reason']}")
    except Exception as e:  # report, don't crash the server
        job.update(status="failed", error=f"{type(e).__name__}: {e}")
    finally:
        job["finished_at"] = _now()
        _train_lock.release()


@app.post("/models/train", response_model=Job, dependencies=admin_auth, tags=["admin"], status_code=202)
def train_model(body: TrainIn, background: BackgroundTasks):
    """Train a new version from the uploaded training data plus operator-confirmed failures.
    Returns at once; poll GET /jobs/{job_id}. The new version only goes live through promote."""
    site = SiteSettings.load()
    if not site or not site.data_spec or not (site_dir() / "training.csv").exists():
        raise HTTPException(409, "Need data_spec (PUT /config) and training data (POST /upload?purpose=training).")
    if not _train_lock.acquire(blocking=False):
        raise HTTPException(409, "A training run is already in progress.")
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {"job_id": job_id, "status": "queued", "started_at": _now()}
    background.add_task(_run_training, job_id, body.by)
    return _jobs[job_id]


@app.get("/jobs/{job_id}", response_model=Job, dependencies=admin_auth, tags=["admin"])
def job(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Unknown job (jobs are kept in memory and lost on restart).")
    return _jobs[job_id]
