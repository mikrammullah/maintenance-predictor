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


class FallbackCache:
    """Models trained without given sensors, built on first use and kept on disk."""

    def __init__(self, base: Predictor, train_df: pd.DataFrame | None, cache_dir: Path):
        self.base, self.train_df, self.dir = base, train_df, Path(cache_dir)

    def get(self, drop: frozenset[str]) -> Predictor | None:
        keep = [s for s in self.base.sensors if s not in drop]
        if not drop:
            return self.base
        if not keep or self.train_df is None:
            return None
        key = hashlib.sha1(",".join(sorted(drop)).encode()).hexdigest()[:12]
        path = self.dir / f"fallback_{key}.joblib"
        if path.exists():
            return joblib.load(path)
        p = Predictor(sensors=keep, has_labels=self.base.has_labels, horizon=self.base.horizon,
                      rul_cap=self.base.rul_cap)
        p.n_failures, p.min_failures, p.mode_reason = self.base.n_failures, self.base.min_failures, self.base.mode_reason
        p.fit(self.train_df)
        self.dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(p, path)
        return p


def score_guarded(pred: Predictor, monitor: DriftMonitor | None, df: pd.DataFrame,
                  events: pd.DataFrame | None = None, fallbacks: FallbackCache | None = None,
                  machine_types: dict | None = None, trained_types: set | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (scored rows, per-machine status). Scored rows carry `mode` and `alert_shown`."""
    if monitor is not None:
        corrected, flags = monitor.assess(df, events)
        status = machine_status(flags, df)
    else:
        corrected = df
        status = pd.DataFrame({"machine_id": df["machine_id"].unique(), "drifting": [[]] * df["machine_id"].nunique(),
                               "rebaselining": [[]] * df["machine_id"].nunique()})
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
        note = ""
        if model is None:  # no fallback possible: keep the main model running, but say so
            model, note = pred, "fallback unavailable; main model used with quarantined sensors"
        scored = model.predict(rows)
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
