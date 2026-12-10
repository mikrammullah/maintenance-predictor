"""Scoring with a graded drift response. Some prediction always keeps running.

Per machine, from the latest drift status:
- normal: the main model.
- rebaselining: a logged change is being re-baselined; the affected sensors are left out
  (fallback model), no alarm is raised.
- low_confidence: one sensor drifts without a logged change; it is quarantined and a
  fallback model without it is used.
- unverified: two or more sensors drift; anomaly detection only (without those sensors),
  alerts are marked unverified.
- shadow: the machine's type was not in the training data; predictions are logged but
  alerts are not shown to operators until a model trained with that type passes the gates.
"""
from __future__ import annotations

import copy
import hashlib
import threading
from pathlib import Path

import joblib
import pandas as pd

from .drift import DriftMonitor, machine_status
from .models import Predictor

MODE_LABELS = {
    "normal": "Normal",
    "rebaselining": "Re-baselining after a logged change",
    "low_confidence": "Low confidence: sensor quarantined",
    "unverified": "Unverified: several sensors drifting, anomaly detection only",
    "shadow": "Shadow: new machine type, alerts not shown",
}


PENDING = object()  # FallbackCache.get: the fallback model is being built in the background
_building: dict[str, threading.Thread] = {}
_building_lock = threading.Lock()


def wait_for_fallbacks(timeout: float | None = None) -> None:
    """Block until background fallback builds finish (for tests and scripts)."""
    for t in list(_building.values()):
        t.join(timeout)


class FallbackCache:
    """Models trained without given sensors, built on first use and kept on disk.

    With background=True a missing model is built in a background thread and get() returns PENDING
    at once, so a request never waits for a training run (a fit can take 10+ seconds)."""

    def __init__(self, base: Predictor, train_df: pd.DataFrame | None, cache_dir: Path, background: bool = False):
        self.base, self.train_df, self.dir, self.background = base, train_df, Path(cache_dir), background

    def _build(self, keep: list[str], path: Path) -> Predictor:
        p = Predictor(sensors=keep, has_labels=self.base.has_labels, horizon=self.base.horizon,
                      rul_cap=self.base.rul_cap)
        p.n_failures, p.min_failures, p.mode_reason = self.base.n_failures, self.base.min_failures, self.base.mode_reason
        p.fit(self.train_df)
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        joblib.dump(p, tmp)
        tmp.replace(path)  # never leave a half-written model where get() looks
        return p

    def get(self, drop: frozenset[str]):
        keep = [s for s in self.base.sensors if s not in drop]
        if not drop:
            return self.base
        if not keep or self.train_df is None:
            return None
        key = hashlib.sha1(",".join(sorted(drop)).encode()).hexdigest()[:12]
        path = self.dir / f"fallback_{key}.joblib"
        if path.exists():
            return joblib.load(path)
        if not self.background:
            return self._build(keep, path)
        with _building_lock:
            t = _building.get(str(path))
            if t is None or not t.is_alive():
                if path.exists():
                    return joblib.load(path)
                t = threading.Thread(target=self._build, args=(keep, path), daemon=True)
                _building[str(path)] = t
                t.start()
        return PENDING


def _since(flags: pd.DataFrame, df: pd.DataFrame, machine_id) -> int | None:
    """First step of the current (unbroken, up to the last row) run of non-ok flags on any sensor."""
    rows = df.index[df["machine_id"] == machine_id]
    f = flags.loc[rows].assign(_t=df.loc[rows, "t"]).sort_values("_t")
    best = None
    for c in flags.columns:
        bad = (f[c] != "ok").to_numpy()
        if not bad[-1]:
            continue
        start = len(bad) - 1
        while start > 0 and bad[start - 1]:
            start -= 1
        t0 = int(f["_t"].iloc[start])
        best = t0 if best is None else min(best, t0)
    return best


def score_guarded(pred: Predictor, monitor: DriftMonitor | None, df: pd.DataFrame,
                  events: pd.DataFrame | None = None, fallbacks: FallbackCache | None = None,
                  machine_types: dict | None = None, trained_types: set | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (scored rows, per-machine status). Scored rows carry `mode` and `alert_shown`."""
    if monitor is not None:
        corrected, flags = monitor.assess(df, events)
        status = machine_status(flags, df)
        status["since_step"] = [_since(flags, df, m) for m in status["machine_id"]]
    else:
        corrected = df
        status = pd.DataFrame({"machine_id": df["machine_id"].unique(), "drifting": [[]] * df["machine_id"].nunique(),
                               "rebaselining": [[]] * df["machine_id"].nunique()})
        status["since_step"] = None
    used = set(pred.sensors)
    status["drifting"] = status["drifting"].map(lambda s: [x for x in s if x in used])
    status["rebaselining"] = status["rebaselining"].map(lambda s: [x for x in s if x in used])
    types = machine_types or {}

    def mode_of(r) -> str:
        if trained_types and types.get(str(r.machine_id), "unregistered") not in trained_types:
            return "shadow"
        if len(r.drifting) >= 2:
            return "unverified"
        if r.drifting:
            return "low_confidence"
        if r.rebaselining:
            return "rebaselining"
        return "normal"

    status["mode"] = [mode_of(r) for r in status.itertuples()]
    status["quarantined"] = [sorted(set(r.drifting) | set(r.rebaselining)) for r in status.itertuples()]

    parts = []
    for key, grp in status.groupby(status["quarantined"].map(tuple)):
        rows = corrected[corrected["machine_id"].isin(grp["machine_id"])]
        model = fallbacks.get(frozenset(key)) if (key and fallbacks) else (pred if not key else None)
        note, pending = "", model is PENDING
        if pending:  # fallback still being built: anomaly score only, failure risk withheld, no alert
            model, note = pred, "fallback_pending"
        elif model is None:  # no fallback possible: keep the main model running, but say so
            model, note = pred, "fallback unavailable; main model used with quarantined sensors"
        scored = model.predict(rows)
        if pending:
            scored["alert"] = False
            if "fail_prob" in scored:
                scored[["fail_prob", "rul_pred"]] = float("nan")
        modes = rows["machine_id"].map(dict(zip(grp["machine_id"], grp["mode"])))
        unverified = (modes == "unverified").to_numpy()
        if unverified.any() and model.has_labels:  # anomaly detection only for these machines
            anomaly_model = copy.copy(model)
            anomaly_model.has_labels = False
            a = anomaly_model.predict(rows[unverified])
            scored.loc[unverified, "alert"] = a["alert"].to_numpy()
            scored.loc[unverified, ["fail_prob", "rul_pred"]] = float("nan")
        scored["mode"] = modes.to_numpy()
        scored["model_sensors"] = len(model.sensors)
        scored["note"] = note
        parts.append(scored)
    scored = pd.concat(parts).loc[df.index]
    scored["alert_shown"] = scored["alert"] & (scored["mode"] != "shadow")
    return scored, status
