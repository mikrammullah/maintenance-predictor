"""Metrics on held-out machines, shared by the benchmark script and the retraining gates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import Predictor
from .pipeline import debounced_first_alert


def holdout_metrics(pred: Predictor, df: pd.DataFrame, types: dict | None = None, seed: int = 0) -> dict:
    """Row-level recall/precision for "fails within the horizon", lead time per failure,
    per-type recall, and a bootstrap 90% interval for recall (resampling machines)."""
    lab = df[df["rul"].notna()]
    out: dict = {"machines": int(df["machine_id"].nunique()), "labelled_rows": int(len(lab)),
                 "failed_machines": int((df.groupby("machine_id")["rul"].min() <= 0).sum()),
                 "horizon": pred.horizon, "mode": "failure prediction" if pred.has_labels else "anomaly only"}
    if not pred.has_labels or lab.empty:
        return out
    s = pred.predict(lab)
    y = (lab["rul"] <= pred.horizon).to_numpy()
    a = s["alert"].to_numpy()
    out["recall"] = float((a & y).sum() / max(y.sum(), 1))
    out["precision"] = float((a & y).sum() / max(a.sum(), 1))
    out["positive_rows"] = int(y.sum())

    # Lead time per failure, not per machine: a machine that failed three times has three
    # runs, each from the row after the previous failure up to and including this one.
    leads, missed, missed_m = [], 0, set()
    for mid, g in s.assign(rul=lab["rul"].to_numpy()).sort_values("t").groupby("machine_id"):
        g = g.reset_index(drop=True)
        start = 0
        for end in np.flatnonzero(g["rul"].to_numpy() <= 0):
            run = g.iloc[start:end + 1]
            start = end + 1
            i = debounced_first_alert(run["alert"].reset_index(drop=True))
            if i is None:
                missed += 1
                missed_m.add(mid)
            else:
                leads.append(int(run["rul"].iloc[i]))
    out["median_lead"] = float(np.median(leads)) if leads else 0.0
    out["failure_events"] = len(leads) + missed
    out["missed_failures"] = missed
    out["missed_machines"] = len(missed_m)

    per_machine = pd.DataFrame({"m": lab["machine_id"].to_numpy(), "y": y, "hit": a & y})
    agg = per_machine.groupby("m")[["y", "hit"]].sum()
    agg = agg[agg["y"] > 0]
    if len(agg) >= 2:
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(500):
            b = agg.iloc[rng.integers(0, len(agg), len(agg))]
            boots.append(b["hit"].sum() / b["y"].sum())
        out["recall_ci90"] = [float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))]
    if types:
        t = lab["machine_id"].astype(str).map(types).fillna("unregistered").to_numpy()
        out["recall_by_type"] = {k: float((a & y)[t == k].sum() / max(y[t == k].sum(), 1))
                                 for k in sorted(set(t)) if y[t == k].sum()}
    return out
