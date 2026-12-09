"""A machine that fails, is repaired and fails again yields one labelled run per failure."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mpredict.data import DataSpec, next_failure_rul, to_canonical
from mpredict.evaluation import holdout_metrics


def test_next_failure_rul():
    r = next_failure_rul(np.arange(1, 11), [3, 7])
    assert r[:3].tolist() == [2, 1, 0]
    assert r[3:7].tolist() == [3, 2, 1, 0]
    assert np.isnan(r[7:]).all()
    assert np.isnan(next_failure_rul(np.arange(1, 4), [])).all()


def test_to_canonical_uses_every_failure():
    raw = pd.DataFrame({"m": ["A"] * 10 + ["B"] * 5, "ts": list(range(10)) + list(range(5)),
                        "x": np.arange(15.0), "failed": [0, 0, 1, 0, 0, 0, 1, 0, 0, 0] + [0] * 5})
    df = to_canonical(raw, DataSpec(machine_col="m", time_col="ts", sensor_cols=["x"], failed_col="failed"))
    a = df[df.machine_id == "A"]["rul"]
    assert a.iloc[:7].tolist() == [2, 1, 0, 3, 2, 1, 0]  # restarts after the repair
    assert a.iloc[7:].isna().all()  # after the last failure: censored
    assert df[df.machine_id == "B"]["rul"].isna().all()  # never failed: censored


class _AlwaysAlert:
    has_labels, horizon = True, 5

    def predict(self, df):
        return df.assign(alert=True)


def test_lead_time_is_counted_per_failure():
    df = pd.DataFrame({"machine_id": ["A"] * 20, "t": range(1, 21),
                       "rul": list(range(9, -1, -1)) + list(range(9, -1, -1))})
    m = holdout_metrics(_AlwaysAlert(), df)
    assert m["failure_events"] == 2 and m["missed_failures"] == 0
    assert m["median_lead"] == 7  # third consecutive alert in each run, 7 steps before failure
