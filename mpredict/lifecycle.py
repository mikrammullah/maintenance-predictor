"""Gated retraining loop: versioned datasets, challenger vs champion, admin approval,
shadow run, promotion and one-click rollback.

Nothing here promotes a model on its own. A challenger that fails an automatic gate is
rejected; one that passes waits for an admin, then runs in shadow, then is promoted by an
admin. Every action is written to an append-only history.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import feedback
from .data import DataSpec
from .drift import DriftMonitor
from .evaluation import holdout_metrics
from .models import Predictor
from .pipeline import count_failures, train
from .settings import SiteSettings, site_dir

SHADOW_DAYS = 14
MIN_RECALL, MIN_PRECISION = 0.85, 0.60
PRECISION_SLACK = 0.03  # challenger precision may be this much below the champion's
TYPE_RECALL_DROP = 0.05  # no machine type may lose more recall than this
RETRAIN_MIN_NEW_FAILURES = 5
RETRAIN_MAX_AGE_DAYS = 30
FALSE_ALARM_LIMIT = 0.5


def root() -> Path:
    return site_dir() / "lifecycle"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(d: datetime) -> str:
    return d.isoformat(timespec="seconds")


def _read(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))


def state() -> dict:
    return _read(root() / "state.json", {"live": None, "shadow": None, "history": []})


def _log(st: dict, action: str, model: str | None, by: str, reason: str = "") -> None:
    st["history"].append({"at": _iso(_now()), "action": action, "model": model, "by": by, "reason": reason})
    _write(root() / "state.json", st)


# ---------------- versioned datasets ----------------
def snapshot_dataset(df: pd.DataFrame, spec_kw: dict, by: str, note: str = "") -> str:
    """Store a canonical dataset (machine_id, t, sensors, rul) as a new immutable version.
    Identical data returns the existing latest version instead of a duplicate."""
    data = df.sort_values(["machine_id", "t"]).reset_index(drop=True)
    digest = hashlib.sha256(pd.util.hash_pandas_object(data, index=False).values.tobytes()).hexdigest()[:16]
    versions = list_datasets()
    if versions and versions[-1]["sha"] == digest:
        return versions[-1]["version"]
    v = f"d{len(versions) + 1:04d}"
    d = root() / "datasets" / v
    d.mkdir(parents=True)
    data.to_csv(d / "data.csv", index=False)
    _write(d / "manifest.json", {
        "version": v, "sha": digest, "created_at": _iso(_now()), "by": by, "note": note, "spec": spec_kw,
        "rows": len(data), "machines": int(data["machine_id"].nunique()), "failures": count_failures(data),
        "confirmed_failures_from_operators": int(len(feedback.confirmed_failures("site"))),
    })
    return v


def list_datasets() -> list[dict]:
    d = root() / "datasets"
    return [json.loads((p / "manifest.json").read_text()) for p in sorted(d.glob("d*"))] if d.exists() else []


def load_dataset(version: str) -> tuple[pd.DataFrame, dict]:
    d = root() / "datasets" / version
    df = pd.read_csv(d / "data.csv", dtype={"machine_id": str})
    return df, json.loads((d / "manifest.json").read_text())


# ---------------- frozen holdout ----------------
def ensure_holdout(df: pd.DataFrame, frac: float = 0.2, min_machines: int = 3, seed: int = 0) -> list[str]:
    """Pick test machines once and freeze them. Failed machines are sampled first so the
    holdout can measure recall. Only an explicit reset (an admin decision) changes it."""
    p = root() / "holdout.json"
    if p.exists():
        return json.loads(p.read_text())["machines"]
    mins = df.groupby("machine_id")["rul"].min() if "rul" in df else pd.Series(dtype=float)
    failed = sorted(mins[mins <= 0].index.astype(str))
    others = sorted(set(df["machine_id"].astype(str)) - set(failed))
    rng = np.random.default_rng(seed)
    n_f = max(min_machines, int(round(frac * len(failed)))) if failed else 0
    n_o = int(round(frac * len(others)))
    pick = list(rng.choice(failed, min(n_f, len(failed)), replace=False)) if failed else []
    pick += list(rng.choice(others, min(n_o, len(others)), replace=False)) if others else []
    _write(p, {"machines": sorted(map(str, pick)), "created_at": _iso(_now())})
    return sorted(map(str, pick))


def reset_holdout(by: str, reason: str) -> None:
    (root() / "holdout.json").unlink(missing_ok=True)
    _log(state(), "holdout_reset", None, by, reason)


# ---------------- models ----------------
def _model_dir(mid: str) -> Path:
    return root() / "models" / mid


def list_models() -> list[dict]:
    d = root() / "models"
    return [json.loads((p / "report.json").read_text()) for p in sorted(d.glob("m*"))] if d.exists() else []


def report(mid: str) -> dict:
    return json.loads((_model_dir(mid) / "report.json").read_text())


def load_model(mid: str) -> tuple[Predictor, DriftMonitor]:
    d = _model_dir(mid)
    return joblib.load(d / "model.joblib"), joblib.load(d / "monitor.joblib")


def _save_report(mid: str, rep: dict) -> None:
    _write(_model_dir(mid) / "report.json", rep)


def _gate(n, name, ok, detail):
    return {"n": n, "gate": name, "status": "pass" if ok is True else "fail" if ok is False else ok,
            "detail": detail}


def train_challenger(version: str, site: SiteSettings, by: str, types: dict | None = None, seed: int = 0,
                     _train=train) -> str:
    """Train on a dataset version minus the frozen holdout, score both challenger and the
    live champion on the holdout, and apply the automatic gates (1-5)."""
    df, manifest = load_dataset(version)
    spec = DataSpec(**manifest["spec"])
    hold = set(ensure_holdout(df))
    is_hold = df["machine_id"].astype(str).isin(hold)
    train_df, hold_df = df[~is_hold].reset_index(drop=True), df[is_hold].reset_index(drop=True)

    pred = _train(train_df, spec, seed=seed, horizon=site.horizon_steps, min_failures=site.min_failures)
    monitor = DriftMonitor(pred.sensors).fit(train_df)
    ch = holdout_metrics(pred, hold_df, types, seed)

    st = state()
    champ_id = st["live"]
    champ = None
    if champ_id:
        cp, _ = load_model(champ_id)
        champ = holdout_metrics(cp, hold_df, types, seed) if set(cp.sensors) <= set(df.columns) else None
    comparable = bool(champ and champ.get("horizon") == ch["horizon"] and "recall" in champ and "recall" in ch)

    gates = [_gate(1, "No leakage", not (set(train_df["machine_id"].astype(str)) & hold),
                   f"{len(hold)} frozen test machines, none in training")]
    if "recall" not in ch and champ and "recall" in champ:
        gates.append(_gate(2, "Catch rate", False, "challenger is anomaly detection only, but the live model "
                           f"predicts failures (recall {champ['recall']:.3f}): this would be a downgrade"))
        for n, name in [(3, "False alarms"), (4, "Warning time"), (5, "No type regression")]:
            gates.append(_gate(n, name, "not measurable", "challenger has no failure prediction"))
    elif "recall" not in ch:
        why = ("anomaly detection only: no failures to measure on" if not pred.has_labels
               else "no failures in the test machines")
        for n, name in [(2, "Catch rate"), (3, "False alarms"), (4, "Warning time"), (5, "No type regression")]:
            gates.append(_gate(n, name, "not measurable", why))
    else:
        r_ok = ch["recall"] >= MIN_RECALL and (not comparable or ch["recall"] >= champ["recall"])
        gates.append(_gate(2, "Catch rate", r_ok, f"recall {ch['recall']:.3f}"
                           + (f" vs champion {champ['recall']:.3f}" if comparable else "")
                           + (f"; 90% range {ch['recall_ci90'][0]:.2f}-{ch['recall_ci90'][1]:.2f}"
                              if "recall_ci90" in ch else "")))
        p_ok = ch["precision"] >= MIN_PRECISION and (not comparable
                                                     or ch["precision"] >= champ["precision"] - PRECISION_SLACK)
        gates.append(_gate(3, "False alarms", p_ok, f"precision {ch['precision']:.3f}"
                           + (f" vs champion {champ['precision']:.3f}" if comparable else "")))
        min_lead = site.horizon_steps / 2
        l_ok = ch["median_lead"] >= min_lead and (not comparable or ch["median_lead"] >= champ["median_lead"])
        gates.append(_gate(4, "Warning time", l_ok, f"median {ch['median_lead']:.0f} steps (minimum {min_lead:g})"
                           + (f" vs champion {champ['median_lead']:.0f}" if comparable else "")))
        if comparable and ch.get("recall_by_type") and champ.get("recall_by_type"):
            drops = {k: champ["recall_by_type"][k] - v for k, v in ch["recall_by_type"].items()
                     if k in champ["recall_by_type"]}
            worst = max(drops.values()) if drops else 0.0
            gates.append(_gate(5, "No type regression", worst <= TYPE_RECALL_DROP,
                               f"largest recall drop {100 * worst:.1f} points"))
        else:
            gates.append(_gate(5, "No type regression", "not measurable",
                               "no comparable champion or no machine types registered"))
    gates.append(_gate(6, "Shadow run", "pending", f"{SHADOW_DAYS} days after approval"))
    gates.append(_gate(7, "Admin sign-off", "pending", "waiting for an admin"))
    auto_failed = any(g["status"] == "fail" for g in gates[:5])

    mid = f"m{len(list_models()) + 1:04d}"
    d = _model_dir(mid)
    d.mkdir(parents=True)
    joblib.dump(pred, d / "model.joblib")
    joblib.dump(monitor, d / "monitor.joblib")
    rep = {"model": mid, "dataset": version, "created_at": _iso(_now()), "by": by,
           "status": "rejected" if auto_failed else "candidate", "champion": champ_id, "comparable": comparable,
           "challenger_metrics": ch, "champion_metrics": champ, "gates": gates, "mode_reason": pred.mode_reason,
           "horizon": pred.horizon, "sensors": pred.sensors, "trained_types": sorted(set((types or {}).get(
               str(m), "unregistered") for m in train_df["machine_id"].unique()))}
    if not comparable and champ_id:
        rep["warning"] = "Champion could not be compared like for like (different horizon or sensors)."
    if comparable and "recall_ci90" in ch and ch["recall"] - champ["recall"] < (ch["recall_ci90"][1] - ch["recall_ci90"][0]) / 2:
        rep["warning"] = ("The recall gain is smaller than the uncertainty on this small test set; "
                          "the challenger is not clearly better.")
    _save_report(mid, rep)
    _log(st, "rejected" if auto_failed else "trained", mid, by,
         "failed automatic gates" if auto_failed else "passed automatic gates")
    return mid


def _set_gate(rep: dict, n: int, status: str, detail: str) -> None:
    for g in rep["gates"]:
        if g["n"] == n:
            g["status"], g["detail"] = status, detail


def approve(mid: str, by: str, reason: str, override_failed_gates: bool = False) -> str:
    """Admin sign-off (gate 7). Starts the shadow run, or promotes directly if there is no
    champion to shadow against. Returns the new status.

    A model that failed an automatic gate can only be approved when no model is live yet
    (something beats nothing on day one), with override_failed_gates and a logged reason."""
    if not by.strip() or not reason.strip():
        raise ValueError("Approval needs a name and a reason.")
    rep, st = report(mid), state()
    if rep["status"] == "rejected" and override_failed_gates and st["live"] is None \
            and not any(g["n"] == 7 and g["status"] == "fail" for g in rep["gates"]):
        rep["status"] = "candidate"
        rep["override"] = f"approved despite failed gates by {by}: {reason}"
        _save_report(mid, rep)
        _log(st, "override_failed_gates", mid, by, reason)
    if rep["status"] != "candidate":
        raise ValueError(f"{mid} is {rep['status']}, not a candidate."
                         + (" A model that failed a gate can only be forced live when no model is live yet."
                            if rep["status"] == "rejected" else ""))
    _set_gate(rep, 7, "pass", f"approved by {by}: {reason}")
    if st["live"] is None:
        _set_gate(rep, 6, "not needed", "first model: there is no champion to compare against")
        _save_report(mid, rep)
        _log(st, "approved", mid, by, reason)
        promote(mid, by, "first model")
        return "live"
    rep["status"] = "shadow"
    rep["shadow_started"] = _iso(_now())
    rep["shadow_until"] = _iso(_now() + timedelta(days=SHADOW_DAYS))
    _save_report(mid, rep)
    if st["shadow"] and st["shadow"] != mid:
        old = report(st["shadow"])
        old["status"] = "superseded"
        _save_report(st["shadow"], old)
    st["shadow"] = mid
    _log(st, "approved_to_shadow", mid, by, reason)
    return "shadow"


def reject(mid: str, by: str, reason: str) -> None:
    rep, st = report(mid), state()
    rep["status"] = "rejected"
    _set_gate(rep, 7, "fail", f"rejected by {by}: {reason}")
    _save_report(mid, rep)
    if st["shadow"] == mid:
        st["shadow"] = None
    _log(st, "rejected", mid, by, reason)


# ---------------- shadow run ----------------
def _shadow_path() -> Path:
    return root() / "shadow_alerts.csv"


def log_shadow_alerts(model_id: str, scored: pd.DataFrame) -> None:
    """Record which machines each model alerted on, at which step (deduplicated)."""
    a = scored.loc[scored["alert"], ["machine_id", "t"]].astype({"machine_id": str})
    if a.empty:
        return
    a = a.assign(model=model_id, logged_at=_iso(_now()))
    p = _shadow_path()
    old = pd.read_csv(p, dtype={"machine_id": str}) if p.exists() else pd.DataFrame(columns=a.columns)
    pd.concat([old, a]).drop_duplicates(["model", "machine_id", "t"]).to_csv(p, index=False)


def shadow_check(mid: str) -> dict:
    """Gate 6: during the shadow run, did the challenger miss a confirmed failure that the
    champion warned about within the horizon?"""
    rep, st = report(mid), state()
    if rep.get("status") != "shadow":
        return {"done": False, "missed": None, "detail": "not in shadow"}
    alerts = pd.read_csv(_shadow_path(), dtype={"machine_id": str}) if _shadow_path().exists() else pd.DataFrame(
        columns=["model", "machine_id", "t"])
    fb = feedback.list_feedback("site")
    fb = fb[(fb["outcome"] == "failure_confirmed") & (fb["created_at"] >= rep["shadow_started"])]
    missed = []
    for r in fb.itertuples():
        win = lambda m: alerts[(alerts["model"] == m) & (alerts["machine_id"] == str(r.machine_id))  # noqa: E731
                               & (alerts["t"] >= r.step - rep["horizon"]) & (alerts["t"] <= r.step)]
        if len(win(st["live"])) and not len(win(mid)):
            missed.append(str(r.machine_id))
    done = _now() >= datetime.fromisoformat(rep["shadow_until"])
    return {"done": done, "missed": missed, "failures_during_shadow": int(len(fb)),
            "detail": f"{len(fb)} confirmed failures during shadow; challenger missed {len(missed)} the champion caught"}


def promote(mid: str, by: str, reason: str, override_shadow: bool = False) -> None:
    rep, st = report(mid), state()
    if rep["status"] == "shadow":
        chk = shadow_check(mid)
        if chk["missed"]:
            raise ValueError(f"Shadow run failed: {chk['detail']}.")
        if not chk["done"] and not override_shadow:
            raise ValueError(f"Shadow run lasts until {rep['shadow_until']}. Override needs a reason.")
        _set_gate(rep, 6, "pass" if chk["done"] else "overridden", chk["detail"]
                  + ("" if chk["done"] else f"; ended early by {by}: {reason}"))
    elif not (rep["status"] == "candidate" and st["live"] is None):
        raise ValueError(f"{mid} is {rep['status']}: only a model in shadow (or the first approved model) "
                         "can be promoted.")
    if st["live"]:
        old = report(st["live"])
        old["status"] = "retired"
        _save_report(st["live"], old)
    rep["status"] = "live"
    rep["promoted_at"] = _iso(_now())
    _save_report(mid, rep)
    st["live"] = mid
    if st["shadow"] == mid:
        st["shadow"] = None
    _log(st, "promoted", mid, by, reason)


def rollback(by: str, reason: str) -> str:
    """Make the previously live model live again."""
    st = state()
    previous = [h["model"] for h in st["history"] if h["action"] == "promoted" and h["model"] != st["live"]
                and report(h["model"])["status"] != "rolled_back"]
    if not previous:
        raise ValueError("No earlier model to roll back to.")
    target = previous[-1]
    if st["live"]:
        cur = report(st["live"])
        cur["status"] = "rolled_back"
        _save_report(st["live"], cur)
    rep = report(target)
    rep["status"] = "live"
    _save_report(target, rep)
    st["live"] = target
    _log(st, "rolled_back", target, by, reason)
    return target


# ---------------- retraining triggers ----------------
def retrain_reasons(drifting_machines: int = 0, fleet_shifted_sensors: int = 0) -> list[str]:
    reasons = []
    versions = list_datasets()
    last = versions[-1] if versions else None
    n_conf = len(feedback.confirmed_failures("site"))
    if last and n_conf - last.get("confirmed_failures_from_operators", 0) >= RETRAIN_MIN_NEW_FAILURES:
        reasons.append(f"{n_conf - last['confirmed_failures_from_operators']} new confirmed failures since the last dataset")
    if drifting_machines:
        reasons.append(f"sensor drift on {drifting_machines} machines")
    if fleet_shifted_sensors:
        reasons.append(f"{fleet_shifted_sensors} sensors shifted fleet-wide (PSI above 0.25)")
    if last and _now() - datetime.fromisoformat(last["created_at"]) > timedelta(days=RETRAIN_MAX_AGE_DAYS):
        reasons.append(f"last dataset is older than {RETRAIN_MAX_AGE_DAYS} days")
    s = feedback.summary("site")
    if s["inspected_alerts"] >= 5 and s["alert_precision_from_feedback"] is not None \
            and 1 - s["alert_precision_from_feedback"] > FALSE_ALARM_LIMIT:
        reasons.append(f"false-alarm share {100 * (1 - s['alert_precision_from_feedback']):.0f}% "
                       f"of inspected alerts is above {100 * FALSE_ALARM_LIMIT:.0f}%")
    return reasons


# ---------------- what the operator view runs ----------------
def live_model() -> tuple[Predictor, DriftMonitor, dict] | None:
    """The live model, its drift monitor and report, or None if no model has gone through the loop."""
    mid = state()["live"]
    if not mid:
        return None
    pred, mon = load_model(mid)
    return pred, mon, report(mid)


def shadow_model() -> tuple[str, Predictor] | None:
    mid = state()["shadow"]
    return (mid, load_model(mid)[0]) if mid else None


def train_rows(mid: str) -> pd.DataFrame:
    """The rows a model was trained on (its dataset minus the frozen holdout), for fallback models."""
    rep = report(mid)
    df, _ = load_dataset(rep["dataset"])
    hold = set(ensure_holdout(df))
    return df[~df["machine_id"].astype(str).isin(hold)].reset_index(drop=True)
