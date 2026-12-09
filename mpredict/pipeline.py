"""Glue: train, score a fleet, and build the facts the LLM is allowed to see."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import DataSpec, to_canonical, usable_sensors
from .models import HORIZON, RUL_CAP, Predictor
from .settings import MIN_FAILURES_DEFAULT

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def count_failures(df: pd.DataFrame) -> int:
    """Machines with an observed failure (a row where remaining life is 0)."""
    if "rul" not in df or df["rul"].notna().sum() == 0:
        return 0
    return int((df.groupby("machine_id")["rul"].min() <= 0).sum())


def train(df: pd.DataFrame, spec: DataSpec, seed: int = 0, horizon: int = HORIZON,
          min_failures: int = MIN_FAILURES_DEFAULT) -> Predictor:
    """Train the predictor. Failure prediction is only switched on when the data holds at
    least `min_failures` machines with an observed failure (go/no-go gate); otherwise the
    model is anomaly detection only, and says why."""
    sensors = usable_sensors(df, spec.sensor_cols)
    if not sensors:
        raise ValueError("No usable sensors: every sensor column is constant or mostly missing.")
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("The warning horizon must be at least 1 step.")
    n_fail = count_failures(df)
    has_labels = n_fail >= min_failures
    if has_labels:
        reason = f"{n_fail} recorded failures (minimum {min_failures}): failure prediction on."
    else:
        reason = (f"Only {n_fail} recorded failures (minimum {min_failures}): anomaly detection only. "
                  "Confirmed faults logged by operators count towards the minimum.")
    pred = Predictor(sensors=sensors, has_labels=has_labels, horizon=horizon,
                     rul_cap=max(RUL_CAP, 2 * horizon))
    pred.n_failures, pred.min_failures, pred.mode_reason = n_fail, min_failures, reason
    return pred.fit(df, seed=seed)


def train_from_csv(csv: str | Path | pd.DataFrame, spec: DataSpec, **kw) -> tuple[Predictor, pd.DataFrame]:
    raw = csv if isinstance(csv, pd.DataFrame) else pd.read_csv(csv)
    df = to_canonical(raw, spec)
    return train(df, spec, **kw), df


def fleet_status(pred: Predictor, scored: pd.DataFrame) -> pd.DataFrame:
    """Latest row per machine, sorted by risk."""
    last = scored.sort_values("t").groupby("machine_id").tail(1).copy()
    key = "fail_prob" if pred.has_labels else "anomaly_pct"
    return last.sort_values(key, ascending=False).reset_index(drop=True)


def build_facts(pred: Predictor, scored: pd.DataFrame, machine_id, notes: str | None = None,
                sensor_descriptions: dict | None = None, equipment_type: str = "",
                step_unit: str = "cycles/steps since start of record", history: list[dict] | None = None,
                past_cases: list[dict] | None = None, mode: str | None = None) -> dict:
    """The only information the LLM receives. All values come from the ML model."""
    m = scored[scored["machine_id"] == machine_id].sort_values("t")
    row = m.iloc[-1]
    facts: dict = {
        "machine_id": str(machine_id),
        "current_step": int(row["t"]),
        "step_unit": step_unit,
        "anomaly_percentile_vs_healthy": round(float(min(row["anomaly_pct"], 100.0)), 1),
        "anomaly_flag": bool(row["anomaly_flag"]),
        "top_drivers": pred.drivers(row),
    }
    if pred.has_labels:
        recent = m["fail_prob"].tail(10)
        facts.update(
            {
                "alert": bool(row["alert"]),
                "failure_probability_within_horizon": round(float(row["fail_prob"]), 2),
                "horizon_steps": pred.horizon,
                "predicted_remaining_life_steps": int(round(float(row["rul_pred"]))),
                "remaining_life_cap_steps": pred.rul_cap,
                "failure_probability_10_steps_ago": round(float(recent.iloc[0]), 2) if len(recent) == 10 else None,
                "alert_threshold": round(pred.threshold, 2),
            }
        )
    else:
        facts["alert"] = bool(row["alert"])
        facts["note"] = "No failure labels were provided, so only anomaly detection is available."
    if equipment_type:
        facts["equipment_type"] = equipment_type
    if sensor_descriptions:
        used = {d["sensor"] for d in facts["top_drivers"]}
        facts["sensor_descriptions"] = {k: v for k, v in sensor_descriptions.items() if k in used and v}
    if history:
        facts["past_inspections"] = history
    if past_cases:
        facts["similar_past_cases"] = past_cases
    if mode and mode != "normal":
        facts["data_quality_mode"] = mode
    if notes:
        facts["maintenance_notes"] = notes
    return facts


def debounced_first_alert(alerts: pd.Series, run: int = 3) -> int | None:
    """Index position of the first time `alerts` is True for `run` consecutive steps."""
    a = alerts.to_numpy().astype(int)
    if len(a) < run:
        return None
    c = np.convolve(a, np.ones(run, dtype=int), mode="valid")
    hits = np.flatnonzero(c == run)
    return int(hits[0] + run - 1) if len(hits) else None
