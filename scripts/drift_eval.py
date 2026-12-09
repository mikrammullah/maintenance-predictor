"""Pass/fail checks for drift detection and re-baselining on NASA C-MAPSS FD001.

Injects a step shift into one sensor of each held-out engine and measures:
  A. detection: share of unlogged shifts flagged as drift within DETECT_ROWS rows (pass: >= 90%)
  B. re-baselining: the same shift, logged as a recalibration, raises no drift alarm on any sensor (pass: 0)
  Also reported: how often an unlogged one-sensor shift wrongly flags other sensors too.
  C. false alarms on the untouched held-out engines (reported; pass: < 1% of engines)
C-MAPSS has no clock, one row = one flight cycle. DETECT_ROWS = 24 stands in for "one day" at
hourly readings; for another site, set it to the number of rows in a day.

Usage: python scripts/drift_eval.py [--sigma 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mpredict.data import load_cmapss_fd001, usable_sensors, cmapss_spec  # noqa: E402
from mpredict.drift import DriftMonitor  # noqa: E402
from mpredict.registry import REBASELINE_STEPS  # noqa: E402

SEED, HOLDOUT_UNITS, DETECT_ROWS = 42, 20, 24


def split():
    train_df, _ = load_cmapss_fd001()
    rng = np.random.default_rng(SEED)
    units = np.sort(train_df["machine_id"].unique())
    hold = set(rng.choice(units, HOLDOUT_UNITS, replace=False).tolist())
    return (train_df[~train_df["machine_id"].isin(hold)].reset_index(drop=True),
            train_df[train_df["machine_id"].isin(hold)].reset_index(drop=True))


def run(sigma: float, trials_per_engine: int = 3) -> dict:
    fit_df, hold_df = split()
    sensors = usable_sensors(fit_df, cmapss_spec().sensor_cols)
    mon = DriftMonitor(sensors).fit(fit_df)
    rng = np.random.default_rng(SEED + 1)

    _, clean_flags = mon.assess(hold_df)
    fa_engines = int(hold_df.loc[(clean_flags == "drift").any(axis=1), "machine_id"].nunique())
    fa_rows = float((clean_flags == "drift").any(axis=1).mean())

    detected, total, logged_alarms, spill, delays = 0, 0, 0, 0, []
    for mid, g in hold_df.groupby("machine_id"):
        tmax = int(g["t"].max())
        for _ in range(trials_per_engine):
            s = str(rng.choice(sensors))
            sign = rng.choice([-1, 1])
            # shift after the baseline rows, early enough to leave room for the window
            t0 = int(rng.integers(50, max(51, tmax - REBASELINE_STEPS - DETECT_ROWS)))
            shifted = g.copy()
            shifted[sensors] = shifted[sensors].astype(float)
            shifted.loc[shifted["t"] >= t0, s] += sign * sigma * mon.raw_std[s]
            _, f = mon.assess(shifted)
            hit = shifted["t"][(f[s] == "drift") & (shifted["t"] >= t0)]
            others = [c for c in sensors if c != s]
            spill += bool((f[others] == "drift").any().any())
            total += 1
            if len(hit) and hit.min() - t0 <= DETECT_ROWS:
                detected += 1
                delays.append(int(hit.min() - t0))
            ev = pd.DataFrame([{"machine_id": str(mid), "sensor": s, "step": t0, "event_type": "recalibration"}])
            _, f2 = mon.assess(shifted, ev)
            logged_alarms += int((f2 == "drift").any().any())
    res = {
        "shift_sigma": sigma, "trials": total, "detect_rows": DETECT_ROWS,
        "A_detected_share": round(detected / total, 3), "A_median_delay_rows": float(np.median(delays)) if delays else None,
        "A_pass": detected / total >= 0.90,
        "A_other_sensors_also_flagged_share": round(spill / total, 3),
        "B_logged_shifts_with_alarm": logged_alarms, "B_pass": logged_alarms == 0,
        "C_clean_engines_with_false_alarm": fa_engines, "C_clean_rows_flagged_share": round(fa_rows, 5),
        "C_pass": fa_engines / hold_df["machine_id"].nunique() < 0.01,
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    a = ap.parse_args()
    out = [run(s) for s in a.sigma]
    print(json.dumps(out, indent=2))
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "drift_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
