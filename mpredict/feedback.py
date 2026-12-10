"""Operator feedback on alerts, stored append-only in SQLite as the site's failure record.

Three outcomes, kept and counted separately:
- failure_confirmed: the machine actually failed. Only these become failure labels and
  count towards the failure-record gate.
- fault_found: a fault was found at inspection and repaired before failure. The machine's
  true failure time is unknown, so it is NOT a failure label (it is right-censored).
- false_alarm: nothing wrong was found.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import next_failure_rul
from .settings import site_dir

OUTCOMES = {
    "failure_confirmed": "Failure confirmed (the machine failed)",
    "fault_found": "Fault found during inspection (repaired before failure)",
    "false_alarm": "No fault (false alarm)",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    machine_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('failure_confirmed', 'fault_found', 'false_alarm')),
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
    old = c.execute("SELECT sql FROM sqlite_master WHERE name='feedback'").fetchone()
    if old and "failure_confirmed" not in old[0]:  # migrate the two-outcome table from the first version
        with c:
            c.execute("ALTER TABLE feedback RENAME TO feedback_v1")
            c.execute(_SCHEMA)
            c.execute("INSERT INTO feedback SELECT * FROM feedback_v1")
            c.execute("DROP TABLE feedback_v1")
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
    if outcome != "false_alarm" and not failure_mode.strip():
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
    found = int(on_alerts["outcome"].isin(["failure_confirmed", "fault_found"]).sum())
    n = len(on_alerts)
    failed = fb["outcome"] == "failure_confirmed"
    return {
        "records": len(fb),
        "failures_confirmed": int(failed.sum()),
        "machines_with_confirmed_failure": int(fb.loc[failed, "machine_id"].nunique()),
        "faults_found": int((fb["outcome"] == "fault_found").sum()),
        "false_alarms": int((fb["outcome"] == "false_alarm").sum()),
        "inspected_alerts": n,
        # Share of inspected alerts with a real problem (failure or fault). Only inspected alerts count.
        "alert_precision_from_feedback": round(found / n, 3) if n else None,
    }


def confirmed_failures(source: str) -> pd.DataFrame:
    """Every confirmed failure: columns machine_id, step (one row per distinct failure).
    A machine can fail, be repaired, and fail again. Faults found at inspection are
    excluded: the repair hid the real failure time."""
    fb = list_feedback(source)
    fb = fb[fb["outcome"] == "failure_confirmed"]
    return (fb[["machine_id", "step"]].drop_duplicates()
            .sort_values(["machine_id", "step"]).reset_index(drop=True))


def apply_feedback_labels(df: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Add operator-confirmed failures as failure labels. Each unlabelled row gets the steps
    to the next failure, whether that failure is in the data already (rul == 0) or confirmed
    by an operator. Rows after a machine's last failure stay unlabelled. Existing labels are
    never overwritten."""
    out = df.copy()
    if "rul" not in out:
        out["rul"] = np.nan
    mids = out["machine_id"].astype(str)
    for mid, steps in failures.groupby(failures["machine_id"].astype(str))["step"]:
        m = mids == mid
        if not m.any():
            continue
        g = out.loc[m]
        known = g.loc[g["rul"] == 0, "t"].to_numpy()
        new = next_failure_rul(g["t"].to_numpy(), np.concatenate([known, steps.to_numpy()]))
        out.loc[m, "rul"] = g["rul"].where(g["rul"].notna(), new)
    return out
