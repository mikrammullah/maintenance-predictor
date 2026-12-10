"""REST API over the predictor, for the PdM Console (built in Floot) or any other server-side client.

Run:  uvicorn mpredict.api:app --host 0.0.0.0 --port 8000

Everything is under /v1 and follows docs/api_contract.md (the console's contract, amended).

Auth: `Authorization: Bearer <key>` on every call except GET /v1/health. Two keys, two roles:
- PREDICTOR_OPERATOR_KEY: machines, alerts (log, explain) and registry events.
- PREDICTOR_ADMIN_KEY: everything, including upload, config, models and jobs.
An operator key on an admin endpoint gets 403. If PREDICTOR_ADMIN_KEY is not set, or both keys are
the same, every call is refused with 503 (fails closed). Call the API from the console's server only:
a key in browser code can be read by anyone who opens the page. No CORS headers are sent.

Every non-2xx response is {"error": {"code", "message", "details"}}.

AI provider keys are write-only: PUT /v1/config can set or remove one, and nothing returns it.
Predictions come from the ML model; the AI only explains them.
"""
from __future__ import annotations

import copy
import hmac
import importlib.util
import io
import json
import os
import re
import tempfile
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, File, Query, Request, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import alerts as alert_store
from . import feedback, lifecycle, llm, memory, registry
from .data import DataSpec, load_cmapss_fd001, to_canonical
from .features import BASELINE_STEPS
from .guarded import FallbackCache, score_guarded
from .models import Predictor
from .pipeline import ARTIFACTS, build_facts, count_failures
from .settings import KEY_VARS, SiteSettings, secret_source, set_secret, settings_path, site_dir

API_VERSION = "1.1.0"
DEMO_SOURCE = "demo-cmapss"
DEMO_MODEL = "demo-fd001"
HISTORY_ROWS = 200  # risk history rows per machine
SENSOR_WINDOW_HOURS = 72  # sensor points returned per machine (72 rows when the unit is cycles)
TREND_HOURS = 24
TREND_DELTA = 0.05
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_ZIP_BYTES = 100 * 1024 * 1024
MAX_ISSUES = 200
UNIT_HOURS = {"seconds": 1 / 3600, "minutes": 1 / 60, "hours": 1.0, "days": 24.0}

app = FastAPI(
    title="Maintenance Predictor API",
    version=API_VERSION,
    description="Failure prediction, drift checks, gated retraining and AI explanations. Predictions come "
                "from the ML model; the AI only explains them. Send `Authorization: Bearer <key>` on every "
                "call except /v1/health, from your server, never from a browser. Operator key: machines, "
                "alerts, registry events. Admin key: everything. Errors: {error: {code, message, details}}.",
)
v1 = APIRouter(prefix="/v1")
_bearer = HTTPBearer(auto_error=False, description="PREDICTOR_OPERATOR_KEY or PREDICTOR_ADMIN_KEY")


# ---------------- errors: one envelope for every non-2xx ----------------
class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, details: list | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details or []


def _envelope(status: int, code: str, message: str, details: list | None = None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "details": details or []}}, status_code=status)


@app.exception_handler(APIError)
async def _api_error(_: Request, e: APIError):
    return _envelope(e.status, e.code, e.message, e.details)


_HTTP_CODES = {401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed",
               413: "file_too_large", 503: "unavailable"}


@app.exception_handler(StarletteHTTPException)
async def _http_error(_: Request, e: StarletteHTTPException):
    return _envelope(e.status_code, _HTTP_CODES.get(e.status_code, "error"), str(e.detail))


def _issue(row: int | None, column: str | None, code: str, message: str, value=None, file: str | None = None) -> dict:
    return {"row": row, "column": column, "code": code, "message": message,
            "value": None if value is None else str(value), "file": file}


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, e: RequestValidationError):
    details = []
    for err in e.errors():
        loc = [str(x) for x in err.get("loc", []) if x not in ("body", "query", "path")]
        val = err.get("input")
        details.append(_issue(None, ".".join(loc) or None,
                              "missing_column" if err.get("type") == "missing" and not loc else "invalid_value",
                              err.get("msg", "invalid"), None if isinstance(val, (dict, list)) else val))
    return _envelope(422, "validation_failed", f"{len(details)} problem(s) in the request", details)


def _bad(message: str, column: str | None = None, value=None) -> APIError:
    return APIError(422, "validation_failed", message, [_issue(None, column, "invalid_value", message, value)])


# ---------------- auth ----------------
def _role_of(creds: HTTPAuthorizationCredentials | None) -> str:
    admin = os.getenv("PREDICTOR_ADMIN_KEY", "")
    operator = os.getenv("PREDICTOR_OPERATOR_KEY", "")
    if not admin:
        raise APIError(503, "unavailable", "PREDICTOR_ADMIN_KEY is not set on the server, so every call is refused.")
    if operator and hmac.compare_digest(operator.encode(), admin.encode()):
        raise APIError(503, "unavailable", "PREDICTOR_OPERATOR_KEY must differ from PREDICTOR_ADMIN_KEY.")
    key = creds.credentials if creds and creds.scheme.lower() == "bearer" else ""
    if key and hmac.compare_digest(key.encode(), admin.encode()):
        return "admin"
    if key and operator and hmac.compare_digest(key.encode(), operator.encode()):
        return "operator"
    raise APIError(401, "unauthorized", "Missing or wrong API key (send Authorization: Bearer <key>).")


def require_operator(creds: HTTPAuthorizationCredentials | None = Security(_bearer)) -> str:
    """Operator endpoints accept the operator key or the admin key."""
    return _role_of(creds)


def require_admin(creds: HTTPAuthorizationCredentials | None = Security(_bearer)) -> str:
    if _role_of(creds) != "admin":
        raise APIError(403, "forbidden", "This endpoint needs the admin key.")
    return "admin"


operator_auth = [Depends(require_operator)]
admin_auth = [Depends(require_admin)]


# ---------------- schemas ----------------
DriftName = Literal["normal", "quarantined_sensor", "unverified", "anomaly_only", "shadow"]
Outcome = Literal["failure_confirmed", "fault_found", "false_alarm"]
EventKind = Literal["sensor_replaced", "recalibration", "firmware_update", "new_machine", "maintenance",
                    "config_change", "process_change", "other"]
KIND_TO_EVENT = {"sensor_replaced": "sensor_swap"}
EVENT_TO_KIND = {v: k for k, v in KIND_TO_EVENT.items()}
ERRORS = {
    401: {"description": "unauthorized"}, 403: {"description": "forbidden (operator key on an admin endpoint)"},
    404: {"description": "not_found"}, 409: {"description": "action not allowed in the current state"},
    422: {"description": "validation_failed"}, 503: {"description": "unavailable"}}


class Issue(BaseModel):
    row: int | None = Field(description="1-based data row; null = whole file or header")
    column: str | None
    code: Literal["empty_file", "missing_column", "bad_timestamp", "not_numeric", "unknown_machine",
                  "duplicate_row", "out_of_range", "invalid_value"]
    message: str
    value: str | None
    file: str | None = Field(None, description="Package uploads only: which file in the zip")


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    model_version: str | None
    time: str
    source: Literal["site", "demo-cmapss", "not_set_up"]


class DriftState(BaseModel):
    state: DriftName
    sensors: list[str]
    note: str | None
    since: str | None = Field(description="Time the state started; null without timestamps (demo, cycles)")
    since_step: int | None = None


class MachineSummary(BaseModel):
    id: str
    name: str
    site: str
    equipment_type: str
    risk: float | None = Field(description="Failure probability inside the warning window. Null when the model "
                                           "runs anomaly detection only (state anomaly_only, or no failure data).")
    risk_trend: Literal["up", "flat", "down"]
    rul_hours: float | None = Field(description="Null when there are fewer readings than the baseline needs, "
                                                "the model has no failure prediction, or the unit is cycles.")
    rul_p10_hours: float | None = Field(description="Always null: the model gives no interval yet.")
    rul_p90_hours: float | None = Field(description="Always null: the model gives no interval yet.")
    rul_steps: float | None = Field(description="Remaining life in readings (rows); use when the unit is cycles.")
    anomaly_percentile: float
    drift: DriftState
    open_alerts: int
    last_reading_at: str | None
    last_step: int
    model_version: str


class Machines(BaseModel):
    as_of: str
    warning_window_hours: float | None
    warning_window_steps: int
    source: str
    model_version: str
    prediction_mode: Literal["failure prediction", "anomaly only"]
    mode_reason: str | None
    machines: list[MachineSummary]


class Signal(BaseModel):
    sensor: str
    change: str


class AlertLog(BaseModel):
    outcome: Outcome
    note: str
    operator: str
    logged_at: str
    failure_mode: str | None
    action_taken: str | None


class Alert(BaseModel):
    id: str
    machine_id: str
    machine_name: str
    title: str
    severity: Literal["critical", "warning"]
    raised_at: str
    raised_step: int | None
    risk_at_raise: float | None
    anomaly_percentile_at_raise: float | None
    model_version: str | None
    missed_by_model: bool = Field(description="True for a failure logged on a machine that had no open alert")
    status: Literal["open", "failure_confirmed", "fault_found", "false_alarm"]
    top_signals: list[Signal]
    log: AlertLog | None


class Alerts(BaseModel):
    alerts: list[Alert]


class Point(BaseModel):
    t: str | None
    step: int
    v: float | None


class Sensor(BaseModel):
    key: str
    label: str
    unit: str
    limit_high: float | None
    limit_low: float | None
    quarantined: bool
    points: list[Point]


class RiskPoint(BaseModel):
    t: str | None
    step: int
    risk: float | None = Field(description="Failure probability; in anomaly-only mode, anomaly percentile / 100")


class MachineDetail(MachineSummary):
    sensors: list[Sensor]
    alerts: list[Alert]
    risk_history: list[RiskPoint]
    drivers: list[dict]
    inspection_log: list[dict]
    change_events: list[dict]


class LogIn(BaseModel):
    outcome: Outcome
    note: str = Field(..., min_length=1, max_length=2000)
    operator: str = Field(..., min_length=1, max_length=200)
    failure_mode: str = Field("", max_length=500, description="What failed or was found. Required unless false_alarm.")
    action_taken: str = Field("", max_length=2000)


class ExplainIn(BaseModel):
    notes: str | None = Field(None, max_length=2000)


class ExplainOut(BaseModel):
    alert_id: str
    text: str = Field(description="What to show. The fixed template when the AI is off, down, or failed a check.")
    fallback_used: bool
    provider: str
    model: str | None
    prompt_version: str | None
    generated_at: str
    latency_ms: int
    error: str | None = Field(description="Why the AI text was not used, e.g. provider unavailable")
    unsupported_numbers: list[str]
    unsupported_case_ids: list[str]
    facts: dict


class SensorDef(BaseModel):
    key: str = Field(..., min_length=1)
    label: str = ""
    unit: str = ""
    limit_high: float | None = None
    limit_low: float | None = None


class EquipmentDef(BaseModel):
    type: str = Field(..., min_length=1)
    sensors: list[SensorDef] = []


class ProviderOut(BaseModel):
    name: str
    model: str | None
    base_url: str | None
    prompt_version: str
    api_key_set: bool
    api_key_source: Literal["secrets file", "environment", "not set", "not needed"]
    api_key_updated_at: str | None


class ProviderIn(BaseModel):
    name: Literal["anthropic", "openai", "gemini", "openai_compatible", "none"] | None = None
    model: str | None = None
    base_url: str | None = None
    prompt_version: str | None = None
    api_key: str | None = Field(None, description="Write-only. Empty string or null removes the key. Never returned.")


class ConfigOut(BaseModel):
    site_name: str
    warning_window_hours: float | None = Field(description="Null when one reading is a cycle, not a time")
    warning_window_steps: int
    sample_interval: float
    sample_unit: str
    equipment_type: str
    min_failures: int
    data_spec: dict | None
    equipment: list[EquipmentDef]
    ai_provider: ProviderOut
    prompt_versions: list[str]
    retrain_needed: bool
    retrain_reason: str | None


class ConfigIn(BaseModel):
    site_name: str | None = None
    warning_window_hours: float | None = Field(None, ge=1, le=720)
    warning_window_steps: int | None = Field(None, ge=1)
    sample_interval: float | None = Field(None, gt=0)
    sample_unit: Literal["seconds", "minutes", "hours", "days", "cycles"] | None = None
    equipment_type: str | None = None
    min_failures: int | None = Field(None, ge=1)
    data_spec: dict | None = Field(None, description="machine_col, time_col, sensor_cols, and at most one of "
                                                     "failed_col / run_to_failure / rul_col")
    equipment: list[EquipmentDef] | None = None
    ai_provider: ProviderIn | None = None


class EventIn(BaseModel):
    kind: EventKind
    machine_id: str | None = Field(None, description="null = every machine")
    sensor: str | None = Field(None, description="null = every sensor")
    occurred_at: str | None = Field(None, description="ISO-8601; give this or step")
    step: int | None = Field(None, ge=0, description="Reading number instead of a time (cycle data)")
    note: str = Field("", max_length=2000)
    actor: str = Field(..., min_length=1)


class EventOut(BaseModel):
    id: str
    kind: str
    machine_id: str | None
    sensor: str | None
    occurred_at: str | None
    step: int | None
    note: str
    actor: str
    recorded_at: str
    effect: str


class Events(BaseModel):
    events: list[EventOut]


class MachineTypeIn(BaseModel):
    machine_type: str = Field(..., min_length=1)


class Gate(BaseModel):
    key: Literal["no_leakage", "recall", "false_alarm_rate", "lead_time", "type_regression", "shadow_run",
                 "admin_signoff"]
    label: str
    threshold: str
    value: str
    passed: bool | None = Field(description="null = pending or not measurable")
    state: str


class ModelInfo(BaseModel):
    id: str
    status: Literal["production", "candidate", "shadow", "retired", "failed"]
    status_detail: str
    trained_at: str
    data_window: str
    by: str
    mode_reason: str | None
    metrics: dict
    champion_metrics: dict | None
    gates: list[Gate]
    warning: str | None
    shadow_until: str | None
    promotable: bool = Field(description="True when promote would succeed now without overrides")
    next_step: str


class Models(BaseModel):
    production: str | None
    previous: str | None
    shadow: str | None
    retrain_suggested: list[str]
    models: list[ModelInfo]
    history: list[dict]


class ActionIn(BaseModel):
    by: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)


class PromoteIn(ActionIn):
    end_shadow_early: bool = False
    override_failed_gates: bool = Field(False, description="Only allowed when no model is in production yet.")


class PromoteOut(BaseModel):
    production: str | None
    previous: str | None
    shadow: str | None
    model: ModelInfo


class Production(BaseModel):
    production: str | None
    previous: str | None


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


class UploadResult(BaseModel):
    job_id: str
    purpose: Literal["readings", "training"]
    rows_received: int
    rows_accepted: int
    machines_updated: list[str]
    sensors: list[str]
    failures_in_file: int | None = None
    warnings: list[Issue]
    next_step: str


class PackageResult(UploadResult):
    machine_types_registered: int
    sensor_descriptions_set: int
    past_cases_imported: int = Field(description="failures.csv rows saved to AI memory as WO-... cases")
    data_origin: str | None = Field(description="From manifest.json: real or simulated")
    not_used: list[str] = Field(description="Files in the package the app does not read yet")


# ---------------- time helpers ----------------
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso(ts) -> str | None:
    if ts is None or (not isinstance(ts, str) and pd.isna(ts)):
        return None
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc(series: pd.Series) -> pd.Series:
    s = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    return s


def _hours_per_row(site: SiteSettings | None) -> float | None:
    if site is None or site.sample_unit not in UNIT_HOURS:
        return None
    return float(site.sample_interval) * UNIT_HOURS[site.sample_unit]


def _f(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v) for k, v in r.items()}
            for r in df.to_dict("records")]


# ---------------- data source and scoring, cached ----------------
_cache: dict = {}
_cache_lock = threading.Lock()


def _readings_path() -> Path:
    return site_dir() / "readings.csv"


def _mtime(p: Path) -> float:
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


def _timestamps(raw: pd.DataFrame, spec: DataSpec) -> pd.Series | None:
    """The reading time of each canonical row, in to_canonical's row order. None for numeric time columns."""
    t = raw[spec.time_col]
    if pd.api.types.is_numeric_dtype(t):
        return None
    out = pd.DataFrame({"machine_id": raw[spec.machine_col].astype(str), "_t_raw": pd.to_datetime(t)})
    out["ts"] = _utc(t)
    return out.sort_values(["machine_id", "_t_raw"]).reset_index(drop=True)["ts"]


def _resolve_events(ev: pd.DataFrame, df: pd.DataFrame, ts: pd.Series | None) -> pd.DataFrame:
    """Turn fleet-wide and time-stamped events into per-machine row numbers for the drift monitor.

    A change logged after the latest reading is placed on the latest reading, so the machine shows
    unverified at once; when newer readings arrive it moves to the first reading at or after it.
    A change before a machine's first reading is ignored (the data already reflects it)."""
    cols = ["machine_id", "sensor", "event_type", "step"]
    if ev is None or ev.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    machines = df["machine_id"].astype(str).unique()
    for e in ev.itertuples():
        targets = machines if e.machine_id == registry.ALL_MACHINES else [str(e.machine_id)]
        for m in targets:
            if int(e.step) >= 0:
                rows.append((m, e.sensor, e.event_type, int(e.step)))
                continue
            if ts is None or not getattr(e, "occurred_at", None):
                continue
            at = pd.Timestamp(e.occurred_at)
            at = at.tz_localize("UTC") if at.tzinfo is None else at.tz_convert("UTC")
            mask = (df["machine_id"].astype(str) == m).to_numpy()
            if not mask.any():
                continue
            mts, mt = ts[mask], df.loc[mask, "t"]
            if at < mts.min():
                continue
            after = mt[(mts >= at).to_numpy()]
            rows.append((m, e.sensor, e.event_type, int(after.min()) if len(after) else int(mt.max())))
    return pd.DataFrame(rows, columns=cols)


def _not_set_up() -> APIError:
    return APIError(409, "not_set_up", "Not set up: PUT /v1/config (data_spec), POST /v1/upload?purpose=training, "
                                       "POST /v1/models/train, then promote a model.")


def _score() -> dict:
    """Score the latest readings. Cached until the readings, settings, model or registry change."""
    src = _source()
    if src == "not_set_up":
        raise _not_set_up()
    st = lifecycle.state()
    ev = registry.change_events("site") if src == "site" else pd.DataFrame()
    types = registry.machine_types("site") if src == "site" else {}
    key = (src, st["live"], st["shadow"], _mtime(_readings_path()), _mtime(site_dir() / "training.csv"),
           _mtime(site_dir() / "model.joblib"), len(ev), tuple(sorted(types.items())), _mtime(settings_path()))
    with _cache_lock:
        if _cache.get("key") == key:
            return _cache["value"]
        value = _score_uncached(src, st, ev, types)
        _sync_alerts(value)
        _cache.clear()
        if not (value["scored"].get("note", pd.Series(dtype=str)) == "fallback_pending").any():
            _cache.update(key=key, value=value)  # rescore on the next call until fallback models are built
        return value


def _score_uncached(src: str, st: dict, ev: pd.DataFrame, types: dict) -> dict:
    if src == DEMO_SOURCE:
        pred = Predictor.load(ARTIFACTS / "model_fd001.joblib")
        _, test = load_cmapss_fd001()
        df = test.drop(columns="rul")
        df["machine_id"] = df["machine_id"].astype(str)
        scored = pred.predict(df)
        scored["mode"], scored["alert_shown"] = "normal", scored["alert"]
        status = pd.DataFrame({"machine_id": df["machine_id"].unique()})
        status["drifting"], status["rebaselining"], status["since_step"] = [[]] * len(status), [[]] * len(status), None
        return {"source": src, "pred": pred, "scored": scored, "status": status, "df": df, "ts": None,
                "model_version": DEMO_MODEL, "horizon": pred.horizon, "hours_per_row": None, "site": None,
                "types": {}, "equipment": "turbofan engine (NASA simulation)", "unit": "cycles", "descriptions": {}}
    site = SiteSettings.load()
    path = _readings_path() if _readings_path().exists() else site_dir() / "training.csv"
    if not path.exists():
        raise APIError(409, "not_set_up", "No readings yet: POST /v1/upload with the latest readings.")
    try:
        raw = pd.read_csv(path)
        spec = _site_spec(site, for_scoring=True)
        df = to_canonical(raw, spec)
        ts = _timestamps(raw, spec)
    except Exception as e:
        raise APIError(422, "validation_failed", f"Stored readings no longer match the column mapping: {e}") from e
    live = lifecycle.live_model()
    monitor = fallbacks = trained = None
    if live:
        pred, monitor, rep = live
        fallbacks = FallbackCache(pred, None, lifecycle.root() / "models" / rep["model"] / "fallbacks", background=True)
        trained = set(rep.get("trained_types") or []) or None
    else:
        pred = Predictor.load(site_dir() / "model.joblib")
    if pred.horizon != site.horizon_steps:  # never show probabilities for a window the model wasn't trained for
        pred = copy.copy(pred)
        pred.has_labels = False
        pred.mode_reason = (f"Model trained for a {pred.horizon}-reading window but settings say "
                            f"{site.horizon_steps}: anomaly detection only until a new version is trained.")
    if fallbacks is not None:
        fallbacks.base, fallbacks.train_df = pred, lifecycle.train_rows(st["live"])
    scored, status = score_guarded(pred, monitor, df, _resolve_events(ev, df, ts), fallbacks, types, trained)
    sh = lifecycle.shadow_model()
    if sh is not None:
        lifecycle.log_shadow_alerts(sh[0], sh[1].predict(df))
    if st["live"]:
        lifecycle.log_shadow_alerts(st["live"], scored)
    unit = f"{site.sample_unit} (one reading = {site.sample_interval:g} {site.sample_unit})"
    return {"source": src, "pred": pred, "scored": scored, "status": status, "df": df, "ts": ts,
            "model_version": st["live"] or "unversioned", "horizon": site.horizon_steps,
            "hours_per_row": _hours_per_row(site), "site": site, "types": types,
            "equipment": site.equipment_type, "unit": unit, "descriptions": site.sensor_descriptions or {}}


def _ts_at(s: dict, idx) -> str | None:
    return None if s["ts"] is None else _iso(s["ts"].iloc[idx])


def _signals(pred: Predictor, row, k: int = 3) -> list[dict]:
    out = []
    for d in pred.drivers(row, k):
        base = (d["current_avg"] or 0) - (d["change_vs_baseline"] or 0)
        if abs(base) > 1e-9:
            change = f"{100 * d['change_vs_baseline'] / abs(base):+.0f}% vs own baseline"
        else:
            change = f"{d['change_vs_baseline']:+.3g} vs own baseline"
        out.append({"sensor": d["sensor"], "change": f"{change} ({d['z']:+.1f} sd)"})
    return out


def _sync_alerts(s: dict) -> None:
    """Open an alert record for every machine whose latest reading alerts (one open alert per machine)."""
    pred = s["pred"]
    for idx, r in _latest(s).iterrows():
        if not bool(r["alert_shown"]):
            continue
        alert_store.open_alert(
            s["source"], str(r["machine_id"]), raised_at=_ts_at(s, idx), raised_step=int(r["t"]),
            risk=_f(r.get("fail_prob")) if pred.has_labels else None, anomaly=round(float(min(r["anomaly_pct"], 100)), 1),
            model=s["model_version"], top_signals=_signals(pred, r),
            anomaly_only=not pred.has_labels or pd.isna(r.get("fail_prob", np.nan)))


def _latest(s: dict) -> pd.DataFrame:
    return s["scored"].sort_values("t").groupby("machine_id").tail(1)


def _machine_rows(s: dict, machine_id: str) -> pd.DataFrame:
    m = s["scored"][s["scored"]["machine_id"].astype(str) == machine_id].sort_values("t")
    if m.empty:
        raise APIError(404, "not_found", f"No machine {machine_id!r} in the latest readings.")
    return m


def _drift(s: dict, mid: str, mode: str) -> dict:
    st = s["status"]
    r = st[st["machine_id"].astype(str) == mid]
    r = r.iloc[0] if len(r) else None
    since_step = None if r is None or r.get("since_step") is None or pd.isna(r.get("since_step")) else int(r["since_step"])
    since = None
    if since_step is not None and s["ts"] is not None:
        rows = s["df"].index[(s["df"]["machine_id"].astype(str) == mid) & (s["df"]["t"] == since_step)]
        since = _ts_at(s, rows[0]) if len(rows) else None
    when = f" since {since or f'reading {since_step}'}" if since_step is not None else ""
    rows = s["scored"][s["scored"]["machine_id"].astype(str) == mid]
    pending = "note" in rows and (rows["note"] == "fallback_pending").any()
    wait = (" Failure risk is withheld for a few minutes while a model without that sensor is built."
            if pending else "")
    drifting = list(r["drifting"]) if r is not None else []
    rebase = list(r["rebaselining"]) if r is not None else []
    if mode == "low_confidence":
        return {"state": "quarantined_sensor", "sensors": drifting, "since": since, "since_step": since_step,
                "note": f"{', '.join(drifting)} out of line with the other sensors{when}; excluded from scoring.{wait}"}
    if mode == "unverified":
        return {"state": "anomaly_only", "sensors": drifting, "since": since, "since_step": since_step,
                "note": f"{len(drifting)} sensors drifting{when}: failure risk withheld, anomaly detection only"}
    if mode == "rebaselining":
        return {"state": "unverified", "sensors": rebase, "since": since, "since_step": since_step,
                "note": f"new or changed sensor, no baseline yet: learning it from {registry.REBASELINE_STEPS} "
                        f"readings; prediction is low-confidence.{wait}"}
    if mode == "shadow":
        return {"state": "shadow", "sensors": [], "since": None, "since_step": None,
                "note": "machine type not in the model's training data: scored and logged, not used for alerting"}
    return {"state": "normal", "sensors": [], "note": None, "since": None, "since_step": None}


def _trend(s: dict, m: pd.DataFrame, col: str) -> str:
    hpr = s["hours_per_row"]
    back = max(1, round(TREND_HOURS / hpr)) if hpr else TREND_HOURS
    if len(m) <= back:
        return "flat"
    scale = 1.0 if col == "fail_prob" else 0.01
    now, then = m[col].iloc[-1], m[col].iloc[-1 - back]
    if pd.isna(now) or pd.isna(then):
        return "flat"
    d = (now - then) * scale
    return "up" if d > TREND_DELTA else "down" if d < -TREND_DELTA else "flat"


def _summary(s: dict, m: pd.DataFrame, open_counts: dict) -> dict:
    pred, row = s["pred"], m.iloc[-1]
    mid, mode = str(row["machine_id"]), row.get("mode", "normal")
    has_risk = pred.has_labels and not pd.isna(row.get("fail_prob", np.nan))
    risk = _f(row["fail_prob"]) if has_risk else None
    rul_steps = _f(row["rul_pred"]) if has_risk and len(m) >= BASELINE_STEPS else None
    hpr = s["hours_per_row"]
    site = s["site"]
    return {"id": mid, "name": mid, "site": (site.site_name if site else "") or "",
            "equipment_type": s["types"].get(mid) or s["equipment"] or "",
            "risk": None if risk is None else round(risk, 4),
            "risk_trend": _trend(s, m, "fail_prob" if has_risk else "anomaly_pct"),
            "rul_hours": None if rul_steps is None or hpr is None else round(rul_steps * hpr, 1),
            "rul_p10_hours": None, "rul_p90_hours": None,
            "rul_steps": None if rul_steps is None else round(rul_steps, 1),
            "anomaly_percentile": round(float(min(row["anomaly_pct"], 100.0)), 1),
            "drift": _drift(s, mid, mode), "open_alerts": int(open_counts.get(mid, 0)),
            "last_reading_at": _ts_at(s, m.index[-1]), "last_step": int(row["t"]),
            "model_version": s["model_version"]}


def _sensor_meta(s: dict) -> dict[str, dict]:
    meta = {}
    site = s["site"]
    for eq in (site.equipment if site else []) or []:
        for x in eq.get("sensors", []):
            meta.setdefault(x["key"], x)
    return meta


# ---------------- endpoints: status ----------------
@v1.get("/health", response_model=Health, tags=["status"])
def health():
    src = _source()
    ok = src != "not_set_up" and bool(os.getenv("PREDICTOR_ADMIN_KEY"))
    model = lifecycle.state()["live"] or (DEMO_MODEL if src == DEMO_SOURCE else None)
    return {"status": "ok" if ok else "degraded", "version": API_VERSION, "model_version": model,
            "time": _now(), "source": src}


# ---------------- endpoints: operator ----------------
@v1.get("/machines", response_model=Machines, dependencies=operator_auth, tags=["operator"], responses=ERRORS)
def machines():
    s = _score()
    pred = s["pred"]
    counts = alert_store.open_count(s["source"])
    rows = [_summary(s, m.sort_values("t"), counts) for _, m in s["scored"].groupby("machine_id")]
    rows.sort(key=lambda r: -(r["risk"] if r["risk"] is not None else r["anomaly_percentile"] / 100))
    last = [r["last_reading_at"] for r in rows if r["last_reading_at"]]
    hpr = s["hours_per_row"]
    return {"as_of": max(last) if last else _now(),
            "warning_window_hours": None if hpr is None else round(s["horizon"] * hpr, 2),
            "warning_window_steps": s["horizon"], "source": s["source"], "model_version": s["model_version"],
            "prediction_mode": "failure prediction" if pred.has_labels else "anomaly only",
            "mode_reason": pred.mode_reason or None, "machines": rows}


@v1.get("/machines/{machine_id}", response_model=MachineDetail, dependencies=operator_auth, tags=["operator"],
        responses=ERRORS)
def machine(machine_id: str):
    s = _score()
    pred, src = s["pred"], s["source"]
    m = _machine_rows(s, machine_id)
    row = m.iloc[-1]
    summ = _summary(s, m, alert_store.open_count(src))
    hpr = s["hours_per_row"]
    n_points = max(1, round(SENSOR_WINDOW_HOURS / hpr)) if hpr else SENSOR_WINDOW_HOURS
    raw = s["df"].loc[m.index].tail(n_points)
    meta, quarantined = _sensor_meta(s), set(summ["drift"]["sensors"]) if summ["drift"]["state"] != "shadow" else set()
    sensors = []
    for c in pred.sensors:
        x = meta.get(c, {})
        label = x.get("label") or (s["descriptions"].get(c, "").split(",")[0]) or c
        sensors.append({"key": c, "label": label, "unit": x.get("unit") or "", "limit_high": x.get("limit_high"),
                        "limit_low": x.get("limit_low"), "quarantined": c in quarantined,
                        "points": [{"t": _ts_at(s, i), "step": int(t), "v": _f(v)}
                                   for i, t, v in zip(raw.index, raw["t"], raw[c])]})
    has_risk = pred.has_labels and m["fail_prob"].notna().any() if "fail_prob" in m else False
    tail = m.tail(HISTORY_ROWS)
    hist = [{"t": _ts_at(s, i), "step": int(t),
             "risk": _f(fp) if has_risk else round(float(min(a, 100.0)) / 100, 4)}
            for i, t, fp, a in zip(tail.index, tail["t"], tail.get("fail_prob", tail["anomaly_pct"]), tail["anomaly_pct"])]
    return {**summ, "sensors": sensors, "alerts": alert_store.list_alerts(src, machine_id=machine_id),
            "risk_history": hist, "drivers": pred.drivers(row),
            "inspection_log": _records(feedback.list_feedback(src, machine_id)),
            "change_events": [_event_out(e) for e in _records(registry.change_events("site", machine_id))]
            if src == "site" else []}


@v1.get("/alerts", response_model=Alerts, dependencies=operator_auth, tags=["operator"], responses=ERRORS)
def list_alerts(status: Literal["open", "all"] = Query("all")):
    s = _score()  # opens alerts for machines that started alerting since the last call
    return {"alerts": alert_store.list_alerts(s["source"], status)}


def _write_log(s: dict, alert: dict, body: LogIn) -> dict:
    mid = alert["machine_id"]
    in_data = s["scored"]["machine_id"].astype(str) == mid
    row = s["scored"][in_data].sort_values("t").iloc[-1] if in_data.any() else None
    if body.outcome != "false_alarm" and not body.failure_mode.strip():
        raise _bad("Say what failed or was found (failure_mode).", "failure_mode")
    fid = feedback.add_feedback(
        source=s["source"], machine_id=mid, step=int(row["t"]) if row is not None else int(alert["raised_step"] or 0),
        outcome=body.outcome, inspector=body.operator, failure_mode=body.failure_mode,
        action_taken=body.action_taken, notes=body.note, alert=not alert["missed_by_model"],
        fail_prob=_f(row.get("fail_prob")) if row is not None else None,
        rul_pred=_f(row.get("rul_pred")) if row is not None else None,
        anomaly_pct=float(row["anomaly_pct"]) if row is not None else None)
    if body.outcome != "false_alarm":
        memory.add_case(site_source=s["source"], machine_id=mid, failure_mode=body.failure_mode,
                        machine_type=s["types"].get(mid, ""), step=int(row["t"]) if row is not None else None,
                        outcome=body.outcome, action=body.action_taken,
                        drivers=s["pred"].drivers(row) if row is not None else [])
    return alert_store.log(s["source"], alert["id"], outcome=body.outcome, note=body.note, operator=body.operator,
                           failure_mode=body.failure_mode, action_taken=body.action_taken, feedback_id=fid)


@v1.post("/alerts/{alert_id}/log", response_model=Alert, dependencies=operator_auth, tags=["operator"],
         responses=ERRORS)
def log_alert(alert_id: str, body: LogIn):
    """Log what was found. Each alert can be logged once (409 already_logged after that)."""
    s = _score()
    alert = alert_store.get(s["source"], alert_id)
    if alert is None:
        raise APIError(404, "not_found", f"No alert {alert_id!r}.")
    if alert["log"] is not None:
        raise APIError(409, "already_logged", f"Already logged by {alert['log']['operator']} at "
                                              f"{alert['log']['logged_at']}.", [alert["log"]])
    return _write_log(s, alert, body)


@v1.post("/machines/{machine_id}/log", response_model=Alert, dependencies=operator_auth, tags=["operator"],
         responses=ERRORS)
def log_machine(machine_id: str, body: LogIn):
    """Log a failure or fault on a machine that has no open alert: a failure the model missed is the
    most important record. It is kept as an alert with missed_by_model=true. If the machine has an
    open alert, that alert is logged instead."""
    s = _score()
    m = _machine_rows(s, machine_id)
    row = m.iloc[-1]
    open_ = alert_store.list_alerts(s["source"], "open", machine_id)
    if open_:
        return _write_log(s, open_[0], body)
    if body.outcome != "false_alarm" and not body.failure_mode.strip():
        raise _bad("Say what failed or was found (failure_mode).", "failure_mode")
    alert = alert_store.record_missed(
        s["source"], machine_id, raised_at=_ts_at(s, m.index[-1]), raised_step=int(row["t"]),
        risk=_f(row.get("fail_prob")) if s["pred"].has_labels else None,
        anomaly=round(float(min(row["anomaly_pct"], 100)), 1), model=s["model_version"],
        top_signals=_signals(s["pred"], row))
    return _write_log(s, alert, body)


@v1.post("/alerts/{alert_id}/explain", response_model=ExplainOut, dependencies=operator_auth, tags=["operator"],
         responses=ERRORS)
def explain(alert_id: str, body: ExplainIn | None = None):
    """Explain an alert in plain words. Always 200: when the AI provider is off, down or its text fails
    the number/case-id checks, a fixed-template explanation built only from the facts is returned with
    fallback_used=true and the reason in `error`."""
    s = _score()
    alert = alert_store.get(s["source"], alert_id)
    if alert is None:
        raise APIError(404, "not_found", f"No alert {alert_id!r}.")
    mid = alert["machine_id"]
    pred, src = s["pred"], s["source"]
    m = _machine_rows(s, mid)
    row = m.iloc[-1]
    past = feedback.list_feedback(src, mid)
    history = [{"step": int(r.step), "outcome": feedback.OUTCOMES[r.outcome], "found": r.failure_mode or None,
                "action": r.action_taken or None} for r in past.head(3).itertuples()]
    cases = memory.similar_cases(src, mid, s["types"].get(mid, ""), pred.drivers(row))
    facts = build_facts(pred, s["scored"], m["machine_id"].iloc[0], (body.notes if body else None) or None,
                        s["descriptions"], s["equipment"], s["unit"], history, past_cases=cases, mode=row.get("mode"))
    cfg = llm.current_config()
    t0 = time.perf_counter()
    r = llm.explain(facts)
    latency = int((time.perf_counter() - t0) * 1000)
    if r["text"] is None:
        r["text"], r["fallback_used"] = llm.template_explanation(facts), True
    provider = r.get("provider") or "none"
    model = cfg.get("model") or llm.DEFAULT_MODELS.get(provider)
    return {"alert_id": alert_id, "text": r["text"], "fallback_used": bool(r["fallback_used"]), "provider": provider,
            "model": model if provider != "none" else None, "prompt_version": r.get("prompt_version"),
            "generated_at": _now(), "latency_ms": latency, "error": r.get("error"),
            "unsupported_numbers": r.get("unsupported_numbers") or [],
            "unsupported_case_ids": r.get("unsupported_case_ids") or [], "facts": facts}


# ---------------- endpoints: registry ----------------
def _event_out(e: dict) -> dict:
    kind = EVENT_TO_KIND.get(e["event_type"], e["event_type"])
    if e["event_type"] in registry.REBASELINE_TYPES:
        who = "every machine" if e["machine_id"] == registry.ALL_MACHINES else e["machine_id"]
        what = "every sensor" if e["sensor"] == registry.ALL_SENSORS else e["sensor"]
        effect = (f"{what} on {who} is re-baselined over the next {registry.REBASELINE_STEPS} readings; "
                  "drift shows unverified until then")
    else:
        effect = "recorded only: does not change scoring"
    step = e.get("step")
    return {"id": f"ev-{e['id']}", "kind": kind,
            "machine_id": None if e["machine_id"] == registry.ALL_MACHINES else e["machine_id"],
            "sensor": None if e["sensor"] == registry.ALL_SENSORS else e["sensor"],
            "occurred_at": e.get("occurred_at"), "step": None if step is None or step < 0 else int(step),
            "note": e.get("note") or "", "actor": e["logged_by"], "recorded_at": e["created_at"], "effect": effect}


@v1.post("/registry/events", response_model=EventOut, dependencies=operator_auth, tags=["registry"],
         status_code=201, responses=ERRORS)
def add_event(body: EventIn):
    if body.step is None and not body.occurred_at:
        raise _bad("Give occurred_at (or step for cycle data).", "occurred_at")
    occurred = None
    if body.occurred_at:
        ts = pd.to_datetime(body.occurred_at, errors="coerce", utc=True)
        if pd.isna(ts):
            raise APIError(422, "validation_failed", "occurred_at is not an ISO-8601 time.",
                           [_issue(None, "occurred_at", "bad_timestamp", "not an ISO-8601 time", body.occurred_at)])
        occurred = _iso(ts)
    eid = registry.log_change("site", body.machine_id or registry.ALL_MACHINES, KIND_TO_EVENT.get(body.kind, body.kind),
                              body.step, body.actor, body.sensor or registry.ALL_SENSORS, body.note, occurred)
    ev = registry.change_events("site")
    return _event_out(_records(ev[ev["id"] == eid])[0])


@v1.get("/registry/events", response_model=Events, dependencies=operator_auth, tags=["registry"], responses=ERRORS)
def list_events(machine_id: str | None = None):
    ev = _records(registry.change_events("site", machine_id))
    return {"events": [_event_out(e) for e in sorted(ev, key=lambda e: -e["id"])]}


@v1.put("/registry/machines/{machine_id}", dependencies=admin_auth, tags=["registry"], responses=ERRORS)
def set_machine_type(machine_id: str, body: MachineTypeIn):
    registry.register_machine("site", machine_id, body.machine_type)
    return {"machine_id": machine_id, "machine_type": body.machine_type.strip()}


# ---------------- endpoints: upload ----------------
def _check_csv(raw: pd.DataFrame, spec: DataSpec, purpose: str, equipment_sensors: set) -> tuple[list, list, pd.Series]:
    """Return (errors, warnings, rows to keep). Any error rejects the whole file."""
    errors, warnings = [], []
    if raw.empty:
        return [_issue(None, None, "empty_file", "The file has no data rows.")], [], pd.Series(dtype=bool)
    need = [spec.machine_col, spec.time_col, *spec.sensor_cols]
    if purpose == "training":
        need += [c for c in (spec.failed_col, spec.rul_col) if c]
    for c in need:
        if c not in raw.columns:
            errors.append(_issue(None, c, "missing_column", f"Required column {c!r} is missing."))
    if errors:
        return errors, warnings, pd.Series(True, index=raw.index)
    row_no = raw.index + 1
    if not pd.api.types.is_numeric_dtype(raw[spec.time_col]):
        parsed = _utc(raw[spec.time_col])
        for i in raw.index[parsed.isna()]:
            errors.append(_issue(int(row_no[i]), spec.time_col, "bad_timestamp", "Not an ISO-8601 time.",
                                 raw.at[i, spec.time_col]))
    blank = pd.Series(False, index=raw.index)
    for c in spec.sensor_cols:
        vals = pd.to_numeric(raw[c], errors="coerce")
        is_blank = raw[c].isna() | (raw[c].astype(str).str.strip() == "")
        for i in raw.index[vals.isna() & ~is_blank]:
            errors.append(_issue(int(row_no[i]), c, "not_numeric", "Not a number.", raw.at[i, c]))
        blank |= is_blank
    if spec.failed_col and spec.failed_col in raw:
        bad = ~raw[spec.failed_col].astype(str).str.strip().isin(["0", "1", "0.0", "1.0"])
        for i in raw.index[bad]:
            errors.append(_issue(int(row_no[i]), spec.failed_col, "invalid_value", "Must be 0 or 1.",
                                 raw.at[i, spec.failed_col]))
    dup = raw.duplicated([spec.machine_col, spec.time_col], keep="first")
    for i in raw.index[dup]:
        errors.append(_issue(int(row_no[i]), spec.time_col, "duplicate_row",
                             "Same machine and time as an earlier row.", raw.at[i, spec.time_col]))
    if purpose == "readings":
        known = set(registry.machine_types("site"))
        tp = site_dir() / "training.csv"
        if tp.exists():
            known |= set(pd.read_csv(tp, usecols=[spec.machine_col], dtype=str)[spec.machine_col])
        if known:
            ids = raw[spec.machine_col].astype(str)
            for i in raw.index[~ids.isin(known)]:
                errors.append(_issue(int(row_no[i]), spec.machine_col, "unknown_machine",
                                     "Machine not in the training data or the registry; register it first.",
                                     raw.at[i, spec.machine_col]))
    if blank.any():
        warnings.append(_issue(None, None, "not_numeric", f"{int(blank.sum())} rows with an empty sensor value "
                                                          "were skipped.", None))
    unknown_limits = set(spec.sensor_cols) - equipment_sensors if equipment_sensors else set()
    if unknown_limits:
        warnings.append(_issue(None, None, "invalid_value", "No label, unit or limits configured for: "
                                                            + ", ".join(sorted(unknown_limits)), None))
    return errors, warnings, ~blank


def _reject(errors: list, what: str = "file") -> APIError:
    total = len(errors)
    msg = f"{total} problem{'s' if total != 1 else ''} in the {what}; nothing was saved."
    if total > MAX_ISSUES:
        msg += f" The first {MAX_ISSUES} are listed."
    return APIError(422, "validation_failed", msg, errors[:MAX_ISSUES])


@v1.post("/upload", response_model=UploadResult, dependencies=admin_auth, tags=["data"], responses=ERRORS)
async def upload(file: UploadFile = File(..., description="CSV, one row per machine per reading, at most 20 MB"),
                 purpose: Literal["readings", "training"] = Query("readings")):
    """Upload readings (default) or training data. The file is checked first; any problem rejects the
    whole file (422, details = Issue[]) and nothing is saved."""
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise APIError(413, "file_too_large", "File is over 20 MB. Split it by machine or by time.")
    site = SiteSettings.load()
    if not site or not site.data_spec:
        raise APIError(409, "not_set_up", "Set data_spec (the column mapping) with PUT /v1/config first.")
    if not data.strip():
        raise _reject([_issue(None, None, "empty_file", "The file is empty.")])
    try:
        raw = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    except Exception as e:
        raise _reject([_issue(None, None, "empty_file", f"Not a readable CSV: {e}")]) from e
    raw = raw.replace({"": np.nan})
    spec = _site_spec(site, for_scoring=purpose == "readings")
    eq_sensors = {x["key"] for eq in site.equipment or [] for x in eq.get("sensors", [])}
    errors, warnings, keep = _check_csv(raw, spec, purpose, eq_sensors)
    if errors:
        raise _reject(errors)
    kept = raw[keep]
    typed = pd.read_csv(io.StringIO(kept.to_csv(index=False)))
    try:
        df = to_canonical(typed, spec)
    except Exception as e:
        raise _reject([_issue(None, None, "invalid_value", str(e))]) from e
    site_dir().mkdir(parents=True, exist_ok=True)
    target = _readings_path() if purpose == "readings" else site_dir() / "training.csv"
    kept.to_csv(target, index=False)
    return {"job_id": f"up-{uuid.uuid4().hex[:10]}", "purpose": purpose, "rows_received": len(raw),
            "rows_accepted": len(df), "machines_updated": sorted(df["machine_id"].unique().tolist()),
            "sensors": spec.sensor_cols, "failures_in_file": count_failures(df) if purpose == "training" else None,
            "warnings": warnings, "next_step": "GET /v1/machines" if purpose == "readings" else "POST /v1/models/train"}


PACKAGE_FILES = {"telemetry.csv", "machines.csv", "sensors.csv", "failures.csv", "maintenance.csv", "errors.csv",
                 "manifest.json"}
MAX_PACKAGE_BYTES = 500 * 1024 * 1024  # uncompressed
_VALIDATOR = Path(__file__).resolve().parent.parent / "scripts" / "validate_upload.py"
_LINE = re.compile(r"^(?P<file>[\w.]+\.(?:csv|json))(?: line (?P<line>\d+))?(?:, column '(?P<col>[^']+)')?: (?P<msg>.*)$")


def _validate_package(folder: Path) -> tuple[list[str], list[str]]:
    spec = importlib.util.spec_from_file_location("validate_upload", _VALIDATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.validate_package(folder, with_warnings=True)


def _as_issue(text: str) -> dict:
    """Map one validator message ("telemetry.csv line 5, column 'x': ...") onto an Issue."""
    m = _LINE.match(text)
    file, line, col, msg = (m["file"], m["line"], m["col"], m["msg"]) if m else (None, None, None, text)
    low = text.lower()
    if "empty" in low and line is None:
        code = "empty_file"
    elif "missing required columns" in low or "is required" in low:
        code = "missing_column"
    elif "duplicate" in low and line:
        code = "duplicate_row"
    elif "has no telemetry" in low or "is not listed" in low:
        code = "unknown_machine"
    elif col == "timestamp" or "timestamp" in (msg or "").lower() and line:
        code = "bad_timestamp"
    elif "number" in low or "numeric" in low:
        code = "not_numeric"
    else:
        code = "invalid_value"
    return _issue(int(line) - 1 if line else None, col, code, text, file=file)


def _unzip_package(data: bytes, dest: Path) -> list[str]:
    """Extract only the known v1 file names, flat, from the zip root or one top folder.
    Never trusts paths inside the zip, and refuses zip bombs."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise _reject([_issue(None, None, "empty_file", f"Not a zip file: {e}")], what="package") from e
    infos = [i for i in zf.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX/")]
    if sum(i.file_size for i in infos) > MAX_PACKAGE_BYTES:
        raise APIError(413, "file_too_large", "Package is larger than 500 MB uncompressed.")
    found, extra = {}, []
    for i in infos:
        parts = i.filename.replace("\\", "/").split("/")
        name = parts[-1]
        if name in PACKAGE_FILES and len(parts) <= 2:
            if name in found:
                raise _reject([_issue(None, None, "invalid_value", f"{name} appears twice in the zip", file=name)],
                              what="package")
            found[name] = i
        else:
            extra.append(i.filename)
    for name, i in found.items():
        (dest / name).write_bytes(zf.read(i))
    return extra


@v1.post("/upload/package", response_model=PackageResult, dependencies=admin_auth, tags=["data"], responses=ERRORS)
async def upload_package(file: UploadFile = File(..., description="Zip of an upload-format v1 package, at most 100 MB"),
                         purpose: Literal["readings", "training"] = Query("training")):
    """Upload a whole v1 package (docs/upload_format.md) in one call. It is validated first; any
    error rejects the whole package (422, details = Issue[] with `file`) and nothing is saved.

    - telemetry.csv becomes the training data (or the latest readings). For training, the column
      mapping is set from the package; for readings, the sensors must match the current mapping.
    - machines.csv sets machine types; sensors.csv sets sensor descriptions and the equipment list.
    - failures.csv rows become past cases the AI can cite (WO-...).
    - maintenance.csv and errors.csv are not used yet."""
    data = await file.read(MAX_ZIP_BYTES + 1)
    if len(data) > MAX_ZIP_BYTES:
        raise APIError(413, "file_too_large", "Package zip is over 100 MB.")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        extra = _unzip_package(data, folder)
        try:
            errors, warnings = _validate_package(folder)
        except Exception as e:  # a validator crash must still reject the package, not save it
            errors, warnings = [f"The package could not be validated ({type(e).__name__}: {e})"], []
        if errors:
            raise _reject([_as_issue(x) for x in errors], what="package")
        telemetry = pd.read_csv(folder / "telemetry.csv", dtype={"machine_id": str})
        sensors = [c for c in telemetry.columns if c not in ("machine_id", "timestamp", "failed")]
        site = SiteSettings.load() or SiteSettings()
        if purpose == "training":
            site.data_spec = {"machine_col": "machine_id", "time_col": "timestamp", "sensor_cols": sensors,
                              "name": "upload v1", **({"failed_col": "failed"} if "failed" in telemetry else {})}
        elif not site.data_spec or set(site.data_spec.get("sensor_cols", [])) != set(sensors):
            have = sorted((site.data_spec or {}).get("sensor_cols", []))
            raise _reject([_issue(None, None, "missing_column", "These readings' sensors do not match the training "
                                  f"data's: {sorted(sensors)} vs {have}", file="telemetry.csv")], what="package")
        try:
            df = to_canonical(telemetry, _site_spec(site, for_scoring=purpose == "readings"))
        except Exception as e:
            raise _reject([_issue(None, None, "invalid_value", str(e), file="telemetry.csv")], what="package") from e

        # Everything checked: now save.
        site_dir().mkdir(parents=True, exist_ok=True)
        target = _readings_path() if purpose == "readings" else site_dir() / "training.csv"
        target.write_bytes((folder / "telemetry.csv").read_bytes())
        n_types = n_desc = n_cases = 0
        types_in_pkg: dict[str, str] = {}
        if (folder / "machines.csv").exists():
            for r in pd.read_csv(folder / "machines.csv", dtype=str).itertuples():
                registry.register_machine("site", r.machine_id, r.machine_type)
                types_in_pkg[r.machine_id] = r.machine_type
                n_types += 1
        if (folder / "sensors.csv").exists():
            sd = pd.read_csv(folder / "sensors.csv", dtype=str).fillna("")
            desc = {r.sensor: ", ".join(x for x in [getattr(r, "description", ""),
                                                    f"unit: {r.unit}" if r.unit else ""] if x)
                    for r in sd.itertuples()}
            site.sensor_descriptions = {**(site.sensor_descriptions or {}), **desc}
            n_desc = len(desc)
            defs = [{"key": r.sensor, "label": getattr(r, "description", "") or r.sensor,
                     "unit": "" if r.unit == "unknown" else r.unit, "limit_high": None, "limit_low": None}
                    for r in sd.itertuples()]
            site.equipment = [{"type": t, "sensors": defs} for t in sorted(set(types_in_pkg.values()))] or \
                [{"type": site.equipment_type or "equipment", "sensors": defs}]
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
    return {"job_id": f"up-{uuid.uuid4().hex[:10]}", "purpose": purpose, "rows_received": len(telemetry),
            "rows_accepted": len(df), "machines_updated": sorted(df["machine_id"].unique().tolist()),
            "sensors": sensors, "failures_in_file": count_failures(df) if purpose == "training" else None,
            "machine_types_registered": n_types, "sensor_descriptions_set": n_desc, "past_cases_imported": n_cases,
            "data_origin": origin, "warnings": [{**_as_issue(w)} for w in warnings],
            "not_used": not_used + [f"{x} (not a v1 file name)" for x in extra],
            "next_step": "POST /v1/models/train" if purpose == "training" else "GET /v1/machines"}


# ---------------- endpoints: config ----------------
def _key_meta_path() -> Path:
    return site_dir() / "key_meta.json"


def _key_meta() -> dict:
    p = _key_meta_path()
    return json.loads(p.read_text()) if p.exists() else {}


def _config_out(site: SiteSettings) -> dict:
    live = lifecycle.live_model()
    reason = None
    if live and live[0].horizon != site.horizon_steps:
        reason = f"production model uses a {live[0].horizon}-reading window, settings say {site.horizon_steps}"
    elif live and site.data_spec and set(live[0].sensors) - set(site.data_spec.get("sensor_cols", [])):
        reason = "the production model uses sensors that are no longer in the column mapping"
    hpr = _hours_per_row(site)
    name = (site.llm_provider or "none").lower()
    var = KEY_VARS.get(name)
    src = secret_source(var) if var else "not needed"
    return {"site_name": site.site_name or "", "warning_window_hours": None if hpr is None else round(site.horizon_steps * hpr, 2),
            "warning_window_steps": site.horizon_steps, "sample_interval": site.sample_interval,
            "sample_unit": site.sample_unit, "equipment_type": site.equipment_type or "",
            "min_failures": site.min_failures, "data_spec": site.data_spec, "equipment": site.equipment or [],
            "ai_provider": {"name": name, "model": site.llm_model or llm.DEFAULT_MODELS.get(name),
                            "base_url": site.llm_base_url or None, "prompt_version": site.prompt_version,
                            "api_key_set": src in ("secrets file", "environment"), "api_key_source": src,
                            "api_key_updated_at": _key_meta().get(var) if var else None},
            "prompt_versions": llm.prompt_versions(), "retrain_needed": reason is not None, "retrain_reason": reason}


@v1.get("/config", response_model=ConfigOut, dependencies=admin_auth, tags=["admin"], responses=ERRORS)
def get_config():
    """The provider key is never returned: only api_key_set and when it last changed."""
    return _config_out(SiteSettings.load() or SiteSettings())


@v1.put("/config", response_model=ConfigOut, dependencies=admin_auth, tags=["admin"], responses=ERRORS)
def put_config(body: ConfigIn):
    """Partial update. Changing the warning window (or what one reading means) needs a retrain before
    failure risk is shown again; GET /v1/config says so in retrain_needed."""
    site = SiteSettings.load() or SiteSettings()
    ch = body.model_dump(exclude_unset=True, exclude={"ai_provider", "warning_window_hours", "warning_window_steps"})
    if "data_spec" in ch and ch["data_spec"] is not None:
        try:
            DataSpec(**ch["data_spec"])
        except TypeError as e:
            raise _bad(f"Bad data_spec: {e}", "data_spec") from e
    for k, v in ch.items():
        if v is not None or k == "data_spec":
            setattr(site, k, v)
    if body.warning_window_hours is not None and body.warning_window_steps is not None:
        raise _bad("Give warning_window_hours or warning_window_steps, not both.", "warning_window_hours")
    if body.warning_window_hours is not None:
        hpr = _hours_per_row(site)
        if hpr is None:
            raise _bad("One reading is a cycle, not a time: set warning_window_steps instead.",
                       "warning_window_hours", body.warning_window_hours)
        site.horizon_steps = max(1, round(body.warning_window_hours / hpr))
    if body.warning_window_steps is not None:
        site.horizon_steps = body.warning_window_steps
    p = body.ai_provider
    if p is not None:
        if p.prompt_version and p.prompt_version not in llm.prompt_versions():
            raise _bad(f"Unknown prompt_version; have {llm.prompt_versions()}", "ai_provider.prompt_version",
                       p.prompt_version)
        for attr, val in (("llm_provider", p.name), ("llm_model", p.model), ("llm_base_url", p.base_url),
                          ("prompt_version", p.prompt_version)):
            if val is not None:
                setattr(site, attr, val)
    try:
        if p is not None and "api_key" in p.model_fields_set:
            var = KEY_VARS.get((site.llm_provider or "none").lower())
            if var is None:
                raise ValueError("Provider 'none' takes no key; pick a provider first.")
            set_secret(var, p.api_key or None)
            meta = _key_meta()
            meta[var] = _now() if p.api_key else None
            site_dir().mkdir(parents=True, exist_ok=True)
            _key_meta_path().write_text(json.dumps(meta))
        site.save()
    except ValueError as e:
        raise _bad(str(e).replace(p.api_key, "[key hidden]") if p and p.api_key else str(e), "ai_provider") from e
    return _config_out(site)


# ---------------- endpoints: models ----------------
GATE_KEYS = {1: "no_leakage", 2: "recall", 3: "false_alarm_rate", 4: "lead_time", 5: "type_regression",
             6: "shadow_run", 7: "admin_signoff"}


def _gate_threshold(n: int, rep: dict) -> str:
    h = rep.get("horizon") or 0
    return {1: "no test machine in training",
            2: f"recall >= {lifecycle.MIN_RECALL:.2f} and not below production",
            3: f"precision >= {lifecycle.MIN_PRECISION:.2f} and at most {lifecycle.PRECISION_SLACK:.2f} below production",
            4: f"median warning >= {h / 2:g} readings and not below production",
            5: f"no machine type loses more than {100 * lifecycle.TYPE_RECALL_DROP:.0f} recall points",
            6: f"{lifecycle.SHADOW_DAYS} days; misses no confirmed failure production caught",
            7: "named admin and a reason"}[n]


def _gate(g: dict, rep: dict) -> dict:
    st = g["status"]
    passed = True if st in ("pass", "not needed") else False if st == "fail" else None
    return {"key": GATE_KEYS[g["n"]], "label": g["gate"], "threshold": _gate_threshold(g["n"], rep),
            "value": g["detail"], "passed": passed, "state": st}


STATUS_MAP = {"live": "production", "candidate": "candidate", "shadow": "shadow", "rejected": "failed",
              "retired": "retired", "rolled_back": "retired", "superseded": "retired"}


def _previous(st: dict) -> str | None:
    prev = [h["model"] for h in st["history"] if h["action"] in ("promoted", "rolled_back")
            and h["model"] != st["live"] and lifecycle.report(h["model"])["status"] != "rolled_back"]
    return prev[-1] if prev else None


def _data_window(rep: dict) -> str:
    try:
        _, man = lifecycle.load_dataset(rep["dataset"])
        return f"dataset {rep['dataset']}: {man['rows']} readings, {man['machines']} machines, {man['failures']} failures"
    except Exception:
        return f"dataset {rep['dataset']}"


def _model_info(rep: dict, st: dict) -> dict:
    status = rep["status"]
    promotable, nxt = False, "none"
    if status == "candidate":
        promotable = True
        nxt = ("promote: goes to production" if st["live"] is None
               else f"promote: starts a {lifecycle.SHADOW_DAYS}-day shadow run")
    elif status == "shadow":
        chk = lifecycle.shadow_check(rep["model"])
        promotable = bool(chk["done"] and not chk["missed"])
        nxt = ("promote: goes to production" if promotable else
               f"shadow run until {rep['shadow_until']} ({chk['detail']}); end_shadow_early needs a reason")
    elif status == "rejected" and st["live"] is None:
        nxt = "failed a gate; can go to production only with override_failed_gates, because none is in production yet"
    return {"id": rep["model"], "status": STATUS_MAP.get(status, "retired"), "status_detail": status,
            "trained_at": rep["created_at"], "data_window": _data_window(rep), "by": rep["by"],
            "mode_reason": rep.get("mode_reason"), "metrics": rep["challenger_metrics"],
            "champion_metrics": rep.get("champion_metrics"), "gates": [_gate(g, rep) for g in rep["gates"]],
            "warning": rep.get("warning"), "shadow_until": rep.get("shadow_until"), "promotable": promotable,
            "next_step": nxt}


def _require_model(model_id: str) -> dict:
    if not re.fullmatch(r"m\d{4}", model_id) or not (lifecycle.root() / "models" / model_id / "report.json").exists():
        raise APIError(404, "not_found", f"No model {model_id!r}.")
    return lifecycle.report(model_id)


@v1.get("/models", response_model=Models, dependencies=admin_auth, tags=["admin"], responses=ERRORS)
def models():
    st = lifecycle.state()
    return {"production": st["live"], "previous": _previous(st), "shadow": st["shadow"],
            "retrain_suggested": lifecycle.retrain_reasons(),
            "models": [_model_info(r, st) for r in reversed(lifecycle.list_models())], "history": st["history"]}


@v1.post("/models/{model_id}/promote", response_model=PromoteOut, dependencies=admin_auth, tags=["admin"],
         responses=ERRORS)
def promote(model_id: str, body: PromoteIn):
    """Move a model one step forward. Gates are re-checked here; the console's button is not a safeguard.

    - candidate, nothing in production: goes to production.
    - candidate, a model in production: starts a 14-day shadow run (call again to finish it).
    - shadow: goes to production once the run is over (or with end_shadow_early and a reason), unless
      it missed a confirmed failure that production caught (409 shadow_failed).
    - failed a gate: 409 gates_failed, unless nothing is in production yet and override_failed_gates."""
    rep = _require_model(model_id)
    st = lifecycle.state()
    status = rep["status"]
    if status == "rejected":
        failed = [g["gate"] for g in rep["gates"] if g["status"] == "fail"]
        if not (body.override_failed_gates and st["live"] is None):
            raise APIError(409, "gates_failed", f"{model_id} failed: {', '.join(failed) or 'rejected by an admin'}."
                           + (" Only the first model can be forced past failed gates." if st["live"] else ""),
                           [_gate(g, rep) for g in rep["gates"] if g["status"] == "fail"])
    try:
        if status in ("candidate", "rejected"):
            lifecycle.approve(model_id, body.by, body.reason, override_failed_gates=body.override_failed_gates)
        elif status == "shadow":
            chk = lifecycle.shadow_check(model_id)
            if chk["missed"]:
                raise APIError(409, "shadow_failed", f"Shadow run failed: {chk['detail']}.")
            if not chk["done"] and not body.end_shadow_early:
                raise APIError(409, "shadow_running", f"Shadow run lasts until {rep['shadow_until']}. "
                                                      "Send end_shadow_early with a reason to finish it now.")
            lifecycle.promote(model_id, body.by, body.reason, override_shadow=body.end_shadow_early)
        else:
            raise APIError(409, "invalid_state", f"{model_id} is {STATUS_MAP.get(status, status)}; nothing to promote.")
    except ValueError as e:
        raise APIError(409, "invalid_state", str(e)) from e
    st = lifecycle.state()
    return {"production": st["live"], "previous": _previous(st), "shadow": st["shadow"],
            "model": _model_info(lifecycle.report(model_id), st)}


@v1.post("/models/{model_id}/reject", response_model=ModelInfo, dependencies=admin_auth, tags=["admin"],
         responses=ERRORS)
def reject(model_id: str, body: ActionIn):
    rep = _require_model(model_id)
    if rep["status"] in ("live", "retired", "rolled_back"):
        raise APIError(409, "invalid_state", f"{model_id} is {STATUS_MAP[rep['status']]}; use rollback instead.")
    lifecycle.reject(model_id, body.by, body.reason)
    return _model_info(lifecycle.report(model_id), lifecycle.state())


@v1.post("/models/rollback", response_model=Production, dependencies=admin_auth, tags=["admin"], responses=ERRORS)
def rollback(body: ActionIn):
    try:
        lifecycle.rollback(body.by, body.reason)
    except ValueError as e:
        raise APIError(409, "no_previous", str(e)) from e
    st = lifecycle.state()
    return {"production": st["live"], "previous": _previous(st)}


# ---------------- training runs in the background, one at a time ----------------
_train_lock = threading.Lock()
_jobs: dict[str, dict] = {}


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
        job.update(status="done", model=mid,
                   result=f"{mid} is {STATUS_MAP.get(rep['status'], rep['status'])}. {rep['mode_reason'] or ''}".strip())
    except Exception as e:  # report, don't crash the server
        job.update(status="failed", error=f"{type(e).__name__}: {e}")
    finally:
        job["finished_at"] = _now()
        _train_lock.release()


@v1.post("/models/train", response_model=Job, dependencies=admin_auth, tags=["admin"], status_code=202,
         responses=ERRORS)
def train_model(body: TrainIn, background: BackgroundTasks):
    """Train a new version from the uploaded training data plus operator-confirmed failures.
    Returns at once; poll GET /v1/jobs/{job_id}. The new version only reaches production through promote."""
    site = SiteSettings.load()
    if not site or not site.data_spec or not (site_dir() / "training.csv").exists():
        raise APIError(409, "not_set_up", "Need data_spec (PUT /v1/config) and training data "
                                          "(POST /v1/upload?purpose=training).")
    if not _train_lock.acquire(blocking=False):
        raise APIError(409, "training_running", "A training run is already in progress.")
    job_id = f"tr-{uuid.uuid4().hex[:10]}"
    _jobs[job_id] = {"job_id": job_id, "status": "queued", "started_at": _now()}
    background.add_task(_run_training, job_id, body.by)
    return _jobs[job_id]


@v1.get("/jobs/{job_id}", response_model=Job, dependencies=admin_auth, tags=["admin"], responses=ERRORS)
def job(job_id: str):
    if job_id not in _jobs:
        raise APIError(404, "not_found", "Unknown job (jobs are kept in memory and lost on restart).")
    return _jobs[job_id]


app.include_router(v1)
