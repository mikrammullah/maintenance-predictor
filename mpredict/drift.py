"""Sensor drift detection, re-baselining after logged changes, and fleet distribution checks.

Why not just compare each sensor to its own history? Because a degrading machine also
shifts its sensors, and that is exactly what we want to predict, not suppress. Instead,
each sensor is predicted from the *other* sensors with a model fitted on run-to-failure
data, so normal wear (which moves sensors together) leaves the residual small, while a
single sensor jumping on its own (recalibration, swap, fault) shows up as a residual shift.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import Ridge

from .registry import REBASELINE_STEPS, events_for

SMOOTH = 10  # rolling-mean window applied before the residual model
BASE_ROWS = (5, 35)  # rows of each machine's record used as its own baseline offset
PERSIST = 3  # consecutive rows over threshold before a sensor counts as drifting
PSI_ALERT = 0.25  # conventional "significant shift" level for the population stability index


def _smooth(g: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    return g[sensors].ffill().bfill().rolling(SMOOTH, min_periods=1).mean()


@dataclass
class DriftMonitor:
    sensors: list[str]
    models: dict = field(default_factory=dict, repr=False)
    threshold: dict = field(default_factory=dict)
    raw_std: dict = field(default_factory=dict)

    def fit(self, df: pd.DataFrame, quantile: float = 0.999, margin: float = 1.25) -> "DriftMonitor":
        parts = [_smooth(g, self.sensors) for _, g in df.sort_values(["machine_id", "t"]).groupby("machine_id")]
        sm = pd.concat(parts).loc[df.sort_values(["machine_id", "t"]).index]
        mids = df.sort_values(["machine_id", "t"])["machine_id"]
        for s in self.sensors:
            others = [o for o in self.sensors if o != s]
            m = Ridge(alpha=1.0).fit(sm[others], sm[s])
            self.models[s] = m
            resid = sm[s] - m.predict(sm[others])
            resid = resid - _machine_offsets(resid, mids)
            self.threshold[s] = float(np.quantile(np.abs(resid), quantile) * margin)
            self.raw_std[s] = float(df[s].std())
        return self

    def residuals(self, g: pd.DataFrame) -> pd.DataFrame:
        return self._resid(_smooth(g, self.sensors))

    def _resid(self, sm: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for s in self.sensors:
            others = [o for o in self.sensors if o != s]
            out[s] = sm[s] - self.models[s].predict(sm[others])
        return pd.DataFrame(out, index=sm.index)

    def assess(self, df: pd.DataFrame, events: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Re-baseline logged changes and flag drift.

        Returns (corrected_df, flags) where flags has one row per input row and, per sensor,
        a status: "ok", "rebaselining" (inside a logged change's window) or "drift"
        (sustained unexplained shift). Corrected readings remove the offset a logged change
        introduced, once its re-baselining window is complete.
        """
        corrected, flags = [], []
        for mid, g in df.sort_values(["machine_id", "t"]).groupby("machine_id", sort=False):
            g = g.copy()
            g[self.sensors] = g[self.sensors].astype(float)
            t = g["t"].to_numpy()
            status = pd.DataFrame("ok", index=g.index, columns=self.sensors)
            for s in self.sensors:
                for e in events_for(events, mid, s):
                    in_win = (t >= e) & (t < e + REBASELINE_STEPS)
                    status.loc[in_win, s] = "rebaselining"
                    if t.max() >= e + REBASELINE_STEPS:  # window complete: learn and remove the offset
                        r = self.residuals(g)[s].to_numpy()
                        before = r[(t >= e - REBASELINE_STEPS) & (t < e)]
                        after = r[(t >= e + SMOOTH) & (t < e + REBASELINE_STEPS)]
                        if len(before) and len(after):
                            g.loc[t >= e, s] = g.loc[t >= e, s] - (np.median(after) - np.median(before))
            sm = _smooth(g, self.sensors)
            r = self._resid(sm)
            base = r[(t >= BASE_ROWS[0]) & (t < BASE_ROWS[1])]
            base = base.median() if len(base) else r.iloc[:BASE_ROWS[1]].median()
            # Attribution: one sensor jumping also moves the predictions for the sensors it helps
            # predict. Flag the worst sensor, replace it with its prediction from the others,
            # recompute, and repeat, so neighbours of a faulty sensor are not flagged too.
            culprits: list[str] = []
            ok_rows = {c: (status[c] == "ok").to_numpy() for c in self.sensors}
            while True:
                rr = r - base
                cand = {}
                for c in self.sensors:
                    if c in culprits:
                        continue
                    ratio = (rr[c].abs() / self.threshold[c]).to_numpy()
                    over = (ratio > 1).astype(int)
                    sus = (np.convolve(over, np.ones(PERSIST, dtype=int), mode="full")[: len(over)] >= PERSIST) & ok_rows[c]
                    if sus.any():
                        cand[c] = (float(ratio[sus].max()), sus)
                if not cand:
                    break
                worst = max(cand, key=lambda c: cand[c][0])
                sus = cand[worst][1]
                culprits.append(worst)
                status.loc[sus, worst] = "drift"
                others = [o for o in self.sensors if o != worst]
                sm.loc[sus, worst] = self.models[worst].predict(sm.loc[sus, others]) + base[worst]
                r = self._resid(sm)
            corrected.append(g)
            flags.append(status)
        return pd.concat(corrected).loc[df.index], pd.concat(flags).loc[df.index]


def _machine_offsets(resid: pd.Series, machine_ids: pd.Series) -> pd.Series:
    """Each machine's own baseline: the median residual over its BASE_ROWS."""
    pos = machine_ids.groupby(machine_ids).cumcount()
    base = resid[(pos >= BASE_ROWS[0]) & (pos < BASE_ROWS[1])]
    med = base.groupby(machine_ids[base.index]).median()
    return machine_ids.map(med).fillna(0.0)


def machine_status(flags: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Latest status per machine: which sensors are drifting or re-baselining."""
    last = flags.loc[df.sort_values("t").groupby("machine_id").tail(1).index]
    mids = df.loc[last.index, "machine_id"]
    rows = []
    for idx, mid in zip(last.index, mids):
        row = last.loc[idx]
        rows.append({"machine_id": mid,
                     "drifting": sorted(row.index[row == "drift"]),
                     "rebaselining": sorted(row.index[row == "rebaselining"])})
    return pd.DataFrame(rows)


# ---------------- fleet-level distribution checks (retraining trigger) ----------------
def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) < bins or len(current) < bins:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(reference, edges)[0] / len(reference)
    q = np.histogram(current, edges)[0] / len(current)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def distribution_report(train: pd.DataFrame, recent: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """PSI and Kolmogorov-Smirnov test per sensor, recent fleet data vs training data.

    A fleet that is older on average than the training data will also shift, so this is a
    reason to look and retrain, not an alarm.
    """
    rows = []
    for s in sensors:
        a, b = train[s].dropna().to_numpy(), recent[s].dropna().to_numpy()
        ks = ks_2samp(a, b) if len(a) and len(b) else None
        p = psi(a, b)
        rows.append({"sensor": s, "psi": round(p, 3), "ks_stat": round(float(ks.statistic), 3) if ks else None,
                     "ks_p": float(ks.pvalue) if ks else None, "shifted": bool(p > PSI_ALERT)})
    return pd.DataFrame(rows)
