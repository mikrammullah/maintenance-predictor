"""Per-machine rolling features. Every feature at time t uses only rows <= t (no look-ahead)."""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 10  # steps in the rolling window
BASELINE_STEPS = 15  # first N steps of each machine define its own "healthy" baseline


def _rolling_slope(g: pd.DataFrame, cols: list[str], w: int) -> pd.DataFrame:
    t = g["t"].astype(float)
    n = t.rolling(w, min_periods=2).count()
    st = t.rolling(w, min_periods=2).sum()
    stt = (t * t).rolling(w, min_periods=2).sum()
    denom = n * stt - st * st
    out = {}
    for c in cols:
        x = g[c]
        sx = x.rolling(w, min_periods=2).sum()
        stx = (t * x).rolling(w, min_periods=2).sum()
        out[f"{c}__slope"] = ((n * stx - st * sx) / denom.replace(0, np.nan)).fillna(0.0)
    return pd.DataFrame(out, index=g.index)


def build_features(df: pd.DataFrame, sensors: list[str], window: int = WINDOW) -> pd.DataFrame:
    """Return a feature frame aligned to df's index.

    Features per sensor: rolling mean, rolling std, rolling slope, and the change of the
    rolling mean versus that machine's own baseline (mean of its first BASELINE_STEPS rows).
    Plus `t` (machine age in steps).
    """
    if not df.index.is_unique:
        raise ValueError("Rows need a unique index.")
    order = df.index
    df = df.sort_values(["machine_id", "t"])
    parts = []
    for _, g in df.groupby("machine_id", sort=False):
        x = g[sensors].ffill().bfill()
        g2 = pd.concat([g[["t"]], x], axis=1)
        roll = x.rolling(window, min_periods=1)
        mean = roll.mean().add_suffix("__mean")
        std = roll.std().fillna(0.0).add_suffix("__std")
        slope = _rolling_slope(g2, sensors, window)
        base = x.iloc[:BASELINE_STEPS].mean()
        delta = (roll.mean() - base).add_suffix("__delta")
        parts.append(pd.concat([g[["t"]], mean, std, slope, delta], axis=1))
    # Same row order as the input: callers pair these rows with df's columns by position.
    return pd.concat(parts).loc[order]


def feature_columns(sensors: list[str]) -> list[str]:
    cols = ["t"]
    for suf in ("mean", "std", "slope", "delta"):
        cols += [f"{s}__{suf}" for s in sensors]
    return cols
