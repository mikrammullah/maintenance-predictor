"""AI memory: past confirmed findings and work orders, retrieved by machine and symptoms.

This is retrieval, not training. The AI is shown the few most similar past cases and may
cite them by case_id; any case_id it cites that was not shown is treated as invented.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone

import pandas as pd

from .settings import site_dir

CASE_ID = re.compile(r"\b(?:CASE|WO)-[A-Za-z0-9][A-Za-z0-9_-]*\b")
MIN_Z = 2.0  # a sensor counts as a symptom when it moved this far from its baseline

_SCHEMA = """CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY, source TEXT NOT NULL, site_source TEXT NOT NULL, machine_id TEXT NOT NULL,
    machine_type TEXT, step INTEGER, recorded_at TEXT NOT NULL, outcome TEXT, failure_mode TEXT NOT NULL,
    action TEXT, signature TEXT NOT NULL)"""


def _conn() -> sqlite3.Connection:
    p = site_dir() / "memory.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.execute(_SCHEMA)
    return c


def signature(drivers: list[dict]) -> list[str]:
    """Symptoms as 'sensor:+' / 'sensor:-' for sensors that moved at least MIN_Z."""
    return sorted(f"{d['sensor']}:{'+' if d['z'] > 0 else '-'}" for d in drivers if abs(d.get("z", 0)) >= MIN_Z)


def add_case(*, site_source: str, machine_id, failure_mode: str, source: str = "inspection",
             case_id: str | None = None, machine_type: str = "", step: int | None = None, outcome: str = "",
             action: str = "", drivers: list[dict] | None = None, symptoms: list[str] | None = None) -> str:
    if not failure_mode.strip():
        raise ValueError("A case needs a failure mode.")
    sig = symptoms if symptoms is not None else signature(drivers or [])
    with _conn() as c:
        if case_id is None:
            n = c.execute("SELECT COUNT(*) FROM cases WHERE case_id LIKE 'CASE-%'").fetchone()[0]
            case_id = f"CASE-{n + 1}"
        if not CASE_ID.fullmatch(case_id):
            raise ValueError(f"Bad case id {case_id!r}: use CASE-... or WO-... with letters, digits, - or _.")
        c.execute("INSERT OR REPLACE INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (case_id, source, site_source, str(machine_id), machine_type, step,
                   datetime.now(timezone.utc).isoformat(timespec="seconds"), outcome, failure_mode.strip(),
                   action.strip(), json.dumps(sig)))
    return case_id


def import_work_orders(df: pd.DataFrame, site_source: str = "site", types: dict | None = None) -> int:
    """Columns: wo_id, machine_id, failure_mode; optional action, symptoms ('s7:+;s12:-')."""
    need = {"wo_id", "machine_id", "failure_mode"}
    if not need <= set(df.columns):
        raise ValueError(f"Work-order file needs columns {sorted(need)}")
    n = 0
    for r in df.itertuples():
        wo = re.sub(r"[^A-Za-z0-9_-]", "-", str(r.wo_id)).strip("-")
        sy = [s.strip() for s in str(getattr(r, "symptoms", "") or "").split(";") if re.fullmatch(r".+:[+-]", s.strip())]
        add_case(site_source=site_source, machine_id=r.machine_id, failure_mode=str(r.failure_mode),
                 source="work_order", case_id=f"WO-{wo}", machine_type=(types or {}).get(str(r.machine_id), ""),
                 action=str(getattr(r, "action", "") or ""), symptoms=sy)
        n += 1
    return n


def list_cases(site_source: str) -> pd.DataFrame:
    with _conn() as c:
        return pd.read_sql_query("SELECT * FROM cases WHERE site_source = ? ORDER BY recorded_at DESC", c,
                                 params=[site_source])


def similar_cases(site_source: str, machine_id, machine_type: str, drivers: list[dict], k: int = 3) -> list[dict]:
    """Rank past cases: symptom overlap (Jaccard, x2) + same machine (+1) + same type (+0.5).
    A case needs at least one shared symptom, or to be from the same machine."""
    cur = set(signature(drivers))
    cases = list_cases(site_source)
    out = []
    for r in cases.itertuples():
        sig = set(json.loads(r.signature))
        jac = len(cur & sig) / len(cur | sig) if (cur | sig) else 0.0
        same_m = str(r.machine_id) == str(machine_id)
        if not (jac > 0 or same_m):
            continue
        score = 2 * jac + same_m + 0.5 * (bool(machine_type) and r.machine_type == machine_type)
        out.append((score, {"case_id": r.case_id, "machine_id": r.machine_id, "failure_mode": r.failure_mode,
                            "action": r.action or None, "shared_symptoms": sorted(cur & sig),
                            "same_machine": same_m}))
    out.sort(key=lambda x: -x[0])
    return [c for _, c in out[:k]]
