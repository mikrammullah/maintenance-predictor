"""Synthetic pump fleet, used for tests and to demo the bring-your-own-CSV path.

It is NOT evidence that the model works on real pumps: the failure physics here is
invented (slow exponential drift in vibration and temperature before failure).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_pump_fleet(n_machines: int = 30, seed: int = 0, censored_frac: float = 0.0) -> pd.DataFrame:
    """Hourly readings. Columns: pump_id, timestamp, vibration_mm_s, bearing_temp_c,
    discharge_pressure_bar, motor_current_a, failed (1 on the failure row).

    `censored_frac` of machines are cut off before failing (no failure row), like real fleets.
    """
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2026-01-01")
    for m in range(n_machines):
        life = int(rng.integers(150, 400))
        onset = int(life * rng.uniform(0.5, 0.8))
        h = np.arange(life)
        deg = np.where(h > onset, np.expm1((h - onset) / (life - onset) * 2.5) / np.expm1(2.5), 0.0)
        vib = 2.0 + rng.normal(0, 0.15, life) + 4.0 * deg
        temp = 55 + rng.normal(0, 0.8, life) + 18 * deg
        pres = 6.0 + rng.normal(0, 0.1, life) - 0.8 * deg
        cur = 12 + rng.normal(0, 0.2, life) + 1.5 * deg
        failed = np.zeros(life, dtype=int)
        failed[-1] = 1
        n = life
        if rng.random() < censored_frac:
            n = int(life * rng.uniform(0.4, 0.9))
        rows.append(pd.DataFrame({
            "pump_id": f"P-{m + 1:03d}",
            "timestamp": start + pd.to_timedelta(h[:n], unit="h"),
            "vibration_mm_s": vib[:n].round(3),
            "bearing_temp_c": temp[:n].round(2),
            "discharge_pressure_bar": pres[:n].round(3),
            "motor_current_a": cur[:n].round(2),
            "failed": failed[:n],
        }))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    from pathlib import Path

    out = Path(__file__).resolve().parent.parent / "examples" / "synthetic_pumps.csv"
    out.parent.mkdir(exist_ok=True)
    make_pump_fleet(30, seed=1, censored_frac=0.2).to_csv(out, index=False)
    print(f"wrote {out}")
