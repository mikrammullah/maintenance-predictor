"""Alert records: an alert opens when a machine starts alerting and stays until an operator logs
what was found. Each alert can be logged once. A failure on a machine that never alerted is
recorded as an alert record too (a missed failure), so the misses are counted.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from .settings import site_dir

STATUSES = ("open", "failure_confirmed", "fault_found", "false_alarm")
CRITICAL_RISK = 0.8

_SCHEMA = """CREATE TABLE IF NOT EXISTS alerts (
    n INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, machine_id TEXT NOT NULL,
    title TEXT NOT NULL, severity TEXT NOT NULL, raised_at TEXT, raised_step INTEGER,
    risk_at_raise REAL, anomaly_at_raise REAL, model TEXT, missed INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL, top_signals TEXT NOT NULL, created_at TEXT NOT NULL,
    log_outcome TEXT, log_note TEXT, log_operator TEXT, log_at TEXT, failure_mode TEXT, action_taken TEXT,
    feedback_id INTEGER)"""


class AlreadyLogged(Exception):
    def __init__(self, alert: dict):
        super().__init__(f"Alert {alert['id']} was already logged by {alert['log']['operator']} "
                         f"at {alert['log']['logged_at']}.")
        self.alert = alert


def _conn() -> sqlite3.Connection:
    p = site_dir() / "alerts.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.row_factory = sqlite3.Row
    c.execute(_SCHEMA)
    return c


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _out(r: sqlite3.Row) -> dict:
    log = None
    if r["log_outcome"]:
        log = {"outcome": r["log_outcome"], "note": r["log_note"], "operator": r["log_operator"],
               "logged_at": r["log_at"], "failure_mode": r["failure_mode"] or None,
               "action_taken": r["action_taken"] or None}
    return {"id": f"A-{r['n']}", "machine_id": r["machine_id"], "machine_name": r["machine_id"],
            "title": r["title"], "severity": r["severity"], "raised_at": r["raised_at"] or r["created_at"],
            "raised_step": r["raised_step"], "risk_at_raise": r["risk_at_raise"],
            "anomaly_percentile_at_raise": r["anomaly_at_raise"], "model_version": r["model"],
            "missed_by_model": bool(r["missed"]), "status": r["status"],
            "top_signals": json.loads(r["top_signals"]), "log": log}


def _n(alert_id: str) -> int | None:
    if not alert_id.startswith("A-") or not alert_id[2:].isdigit():
        return None
    return int(alert_id[2:])


def open_alert(source: str, machine_id: str, *, raised_at: str | None, raised_step: int, risk: float | None,
               anomaly: float, model: str | None, top_signals: list[dict], anomaly_only: bool) -> dict:
    """Open an alert for this machine unless one is already open. Returns the open alert."""
    with _conn() as c:
        r = c.execute("SELECT * FROM alerts WHERE source=? AND machine_id=? AND status='open' ORDER BY n DESC",
                      (source, machine_id)).fetchone()
        if r:
            return _out(r)
        if anomaly_only:
            title, severity = f"Abnormal readings on {machine_id}", "warning"
        else:
            title = f"High failure risk on {machine_id}"
            severity = "critical" if (risk or 0) >= CRITICAL_RISK else "warning"
        cur = c.execute("INSERT INTO alerts (source, machine_id, title, severity, raised_at, raised_step, risk_at_raise,"
                        " anomaly_at_raise, model, status, top_signals, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (source, machine_id, title, severity, raised_at, raised_step, risk, anomaly, model, "open",
                         json.dumps(top_signals), _now()))
        return _out(c.execute("SELECT * FROM alerts WHERE n=?", (cur.lastrowid,)).fetchone())


def record_missed(source: str, machine_id: str, *, raised_at: str | None, raised_step: int, risk: float | None,
                  anomaly: float, model: str | None, top_signals: list[dict]) -> dict:
    """An outcome on a machine with no open alert: kept as an alert record the model missed."""
    with _conn() as c:
        cur = c.execute("INSERT INTO alerts (source, machine_id, title, severity, raised_at, raised_step, risk_at_raise,"
                        " anomaly_at_raise, model, missed, status, top_signals, created_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?,1,'open',?,?)",
                        (source, machine_id, f"Logged on {machine_id} without an alert", "warning", raised_at,
                         raised_step, risk, anomaly, model, json.dumps(top_signals), _now()))
        return _out(c.execute("SELECT * FROM alerts WHERE n=?", (cur.lastrowid,)).fetchone())


def get(source: str, alert_id: str) -> dict | None:
    n = _n(alert_id)
    if n is None:
        return None
    with _conn() as c:
        r = c.execute("SELECT * FROM alerts WHERE source=? AND n=?", (source, n)).fetchone()
    return _out(r) if r else None


def list_alerts(source: str, status: str = "all", machine_id: str | None = None) -> list[dict]:
    q, args = "SELECT * FROM alerts WHERE source=?", [source]
    if status == "open":
        q += " AND status='open'"
    if machine_id is not None:
        q += " AND machine_id=?"
        args.append(machine_id)
    with _conn() as c:
        return [_out(r) for r in c.execute(q + " ORDER BY n DESC", args).fetchall()]


def open_count(source: str) -> dict[str, int]:
    with _conn() as c:
        return dict(c.execute("SELECT machine_id, COUNT(*) FROM alerts WHERE source=? AND status='open' "
                              "GROUP BY machine_id", (source,)).fetchall())


def log(source: str, alert_id: str, *, outcome: str, note: str, operator: str, failure_mode: str = "",
        action_taken: str = "", feedback_id: int | None = None) -> dict:
    """Close an alert with what was found. A second log raises AlreadyLogged."""
    if outcome not in STATUSES[1:]:
        raise ValueError(f"outcome must be one of {list(STATUSES[1:])}")
    current = get(source, alert_id)
    if current is None:
        raise KeyError(alert_id)
    if current["log"] is not None:
        raise AlreadyLogged(current)
    with _conn() as c:
        c.execute("UPDATE alerts SET status=?, log_outcome=?, log_note=?, log_operator=?, log_at=?, failure_mode=?,"
                  " action_taken=?, feedback_id=? WHERE n=? AND log_outcome IS NULL",
                  (outcome, outcome, note, operator, _now(), failure_mode, action_taken, feedback_id, _n(alert_id)))
    return get(source, alert_id)
