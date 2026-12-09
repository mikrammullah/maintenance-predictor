"""Operator feedback on alerts ("inspected: fault found / false alarm").

Stored append-only in SQLite so it becomes the site's failure record over time.
A confirmed fault is used as a failure label for its machine at that step.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import site_dir

OUTCOMES = {"fault_found": "Fault found", "false_alarm": "No fault (false alarm)"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    machine_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('fault_found', 'false_alarm')),
    failure_mode TEXT,
    action_taken TEXT,
    inspector TEXT NOT NULL,
    notes TEXT,
    alert INTEGER,
    fail_prob REAL,
    rul_pred REAL,
    anomaly_pct REAL
)"""


def db_path() -> Path:
    return site_dir() / "feedback.db"


def _conn() -> sqlite3.Connection:
    p = db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.execute(_SCHEMA)
    return c


def add_feedback(*, source: str, machine_id, step: int, outcome: str, inspector: str,
                 failure_mode: str = "", action_taken: str = "", notes: str = "",
                 alert: bool | None = None, fail_prob: float | None = None,
                 rul_pred: float | None = None, anomaly_pct: float | None = None) -> int:
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {list(OUTCOMES)}")
    if not inspector.strip():
        raise ValueError("Inspector name is required.")
    if outcome == "fault_found" and not failure_mode.strip():
        raise ValueError("Say what was found (the failure mode).")

    def f(x):
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)

    with _conn() as c:
        cur = c.execute(
            "INSERT INTO feedback (created_at, source, machine_id, step, outcome, failure_mode, action_taken,"
            " inspector, notes, alert, fail_prob, rul_pred, anomaly_pct) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), source, str(machine_id), int(step),
             outcome, failure_mode.strip(), action_taken.strip(), inspector.strip(), notes.strip(),
             None if alert is None else int(bool(alert)), f(fail_prob), f(rul_pred), f(anomaly_pct)))
        return int(cur.lastrowid)


def list_feedback(source: str | None = None, machine_id=None) -> pd.DataFrame:
    q, args = "SELECT * FROM feedback WHERE 1=1", []
    if source is not None:
        q += " AND source = ?"
        args.append(source)
    if machine_id is not None:
        q += " AND machine_id = ?"
        args.append(str(machine_id))
    with _conn() as c:
        return pd.read_sql_query(q + " ORDER BY id DESC", c, params=args)


def summary(source: str) -> dict:
    fb = list_feedback(source)
    on_alerts = fb[fb["alert"] == 1]
    found = int((on_alerts["outcome"] == "fault_found").sum())
    n = len(on_alerts)
    return {
        "records": len(fb),
        "confirmed_faults": int((fb["outcome"] == "fault_found").sum()),
        "machines_with_confirmed_fault": int(fb.loc[fb["outcome"] == "fault_found", "machine_id"].nunique()),
        "false_alarms": int((fb["outcome"] == "false_alarm").sum()),
        "inspected_alerts": n,
        # Share of inspected alerts that found a real fault. Biased: only inspected alerts count.
        "alert_precision_from_feedback": round(found / n, 3) if n else None,
    }


def confirmed_failures(source: str) -> pd.DataFrame:
    """Earliest confirmed fault per machine: columns machine_id, step."""
    fb = list_feedback(source)
    fb = fb[fb["outcome"] == "fault_found"]
    return fb.groupby("machine_id", as_index=False)["step"].min()


def apply_feedback_labels(df: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Use confirmed faults as failure labels for machines that have no failure label yet.

    A fault found at inspection is treated as the failure point at that step. This is an
    assumption: the model then learns to warn before an inspection would find the fault,
    which is earlier than a breakdown. Rows after the fault are left unlabeled.
    Existing labels are never overwritten.
    """
    out = df.copy()
    if "rul" not in out:
        out["rul"] = np.nan
    for mid, step in zip(failures["machine_id"].astype(str), failures["step"]):
        m = out["machine_id"].astype(str) == mid
        if not m.any() or out.loc[m, "rul"].notna().any():
            continue
        r = step - out.loc[m, "t"]
        out.loc[m, "rul"] = r.where(r >= 0)
    return out
