"""Machine and sensor registry with change events.

A logged change (sensor swap, recalibration, firmware update, new machine) starts a
re-baselining window for the affected sensors of that machine. During the window the
sensor is left out of predictions and its drift alarms are suppressed; afterwards its
readings are re-aligned to the old scale (see drift.rebaseline) and it rejoins the model.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pandas as pd

from .settings import site_dir

EVENT_TYPES = {
    "sensor_swap": "Sensor replaced",
    "recalibration": "Sensor recalibrated",
    "firmware_update": "Firmware or controller update",
    "new_machine": "New machine installed",
    # Logged for the record only: they do not start a re-baselining window.
    "maintenance": "Maintenance",
    "config_change": "Configuration change",
    "process_change": "Process change",
    "other": "Other",
}
REBASELINE_TYPES = {"sensor_swap", "recalibration", "firmware_update", "new_machine"}
ALL_MACHINES = "*"
REBASELINE_STEPS = 30  # rows after a change used to learn the sensor's new offset
ALL_SENSORS = "*"

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS machines (
        source TEXT NOT NULL, machine_id TEXT NOT NULL, machine_type TEXT NOT NULL,
        added_at TEXT NOT NULL, PRIMARY KEY (source, machine_id))""",
    """CREATE TABLE IF NOT EXISTS change_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, source TEXT NOT NULL,
        machine_id TEXT NOT NULL, sensor TEXT NOT NULL, event_type TEXT NOT NULL,
        step INTEGER NOT NULL, logged_by TEXT NOT NULL, note TEXT)""",
]
_MIGRATIONS = ["ALTER TABLE change_events ADD COLUMN occurred_at TEXT"]


def _conn() -> sqlite3.Connection:
    p = site_dir() / "registry.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    for s in _SCHEMA:
        c.execute(s)
    cols = {r[1] for r in c.execute("PRAGMA table_info(change_events)")}
    if "occurred_at" not in cols:
        for m in _MIGRATIONS:
            c.execute(m)
    return c


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def register_machine(source: str, machine_id, machine_type: str) -> None:
    if not machine_type.strip():
        raise ValueError("Machine type is required.")
    with _conn() as c:
        c.execute("INSERT INTO machines VALUES (?,?,?,?) ON CONFLICT(source, machine_id) "
                  "DO UPDATE SET machine_type = excluded.machine_type",
                  (source, str(machine_id), machine_type.strip(), _now()))


def machine_types(source: str) -> dict[str, str]:
    with _conn() as c:
        rows = c.execute("SELECT machine_id, machine_type FROM machines WHERE source = ?", (source,)).fetchall()
    return dict(rows)


def log_change(source: str, machine_id, event_type: str, step: int | None, logged_by: str,
               sensor: str = ALL_SENSORS, note: str = "", occurred_at: str | None = None) -> int:
    """Log a change at a row number (`step`) or at a time (`occurred_at`, ISO 8601; turned into a
    row number per machine when readings are scored). machine_id "*" means every machine."""
    if event_type not in EVENT_TYPES:
        raise ValueError(f"event_type must be one of {list(EVENT_TYPES)}")
    if not logged_by.strip():
        raise ValueError("Say who logged the change.")
    if step is None and not occurred_at:
        raise ValueError("Give the step or the time of the change.")
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO change_events (created_at, source, machine_id, sensor, event_type, step, logged_by, note,"
            " occurred_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (_now(), source, str(machine_id), sensor or ALL_SENSORS, event_type, -1 if step is None else int(step),
             logged_by.strip(), note, occurred_at))
        return int(cur.lastrowid)


def change_events(source: str, machine_id=None) -> pd.DataFrame:
    q, args = "SELECT * FROM change_events WHERE source = ?", [source]
    if machine_id is not None:
        q += " AND machine_id = ?"
        args.append(str(machine_id))
    with _conn() as c:
        return pd.read_sql_query(q + " ORDER BY step, id", c, params=args)


def events_for(events: pd.DataFrame, machine_id, sensor: str) -> list[int]:
    """Steps of change events that affect this machine's sensor."""
    if events is None or events.empty:
        return []
    e = events[(events["machine_id"].astype(str) == str(machine_id))
               & ((events["sensor"] == sensor) | (events["sensor"] == ALL_SENSORS))]
    if "event_type" in e:
        e = e[e["event_type"].isin(REBASELINE_TYPES)]
    return sorted(s for s in e["step"].astype(int).tolist() if s >= 0)
