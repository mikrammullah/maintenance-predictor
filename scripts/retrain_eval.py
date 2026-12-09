"""Pass/fail check for the gated retraining loop on NASA C-MAPSS FD001, in a throwaway site folder.

  1. First model: trained, gates checked, approved by an admin, goes live.
  2. Deliberately worse model: failure dates recorded 40 steps early (a realistic data-entry error).
     Pass: the automatic gates reject it and the live model does not change.
  3. A good retrain: passes the gates, approved, runs in shadow, promoted early with a logged reason.
  4. Rollback. Pass: the first model is live again.

Usage: python scripts/retrain_eval.py
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["MP_SITE_DIR"] = tempfile.mkdtemp(prefix="retrain_eval_")

from mpredict import lifecycle  # noqa: E402
from mpredict.data import cmapss_spec, load_cmapss_fd001  # noqa: E402
from mpredict.pipeline import train  # noqa: E402
from mpredict.settings import SiteSettings  # noqa: E402


def labels_40_early(df, spec, **kw):
    bad = df.copy()
    bad["rul"] = bad["rul"] - 40
    return train(bad, spec, **kw)


def main():
    train_df, _ = load_cmapss_fd001()
    spec_kw = dataclasses.asdict(cmapss_spec())
    site = SiteSettings(horizon_steps=30, min_failures=10)
    v = lifecycle.snapshot_dataset(train_df, spec_kw, by="eval", note="C-MAPSS FD001 train set")
    res = {}

    m1 = lifecycle.train_challenger(v, site, by="eval", seed=0)
    r1 = lifecycle.report(m1)
    res["first_model"] = {"id": m1, "status": r1["status"], "metrics": r1["challenger_metrics"],
                          "gates": [(g["gate"], g["status"]) for g in r1["gates"]]}
    res["first_model"]["after_approval"] = lifecycle.approve(m1, "eval-admin", "baseline")

    m2 = lifecycle.train_challenger(v, site, by="eval", seed=0, _train=labels_40_early)
    r2 = lifecycle.report(m2)
    res["worse_model"] = {"id": m2, "status": r2["status"], "metrics": r2["challenger_metrics"],
                          "failed_gates": [g["gate"] + ": " + g["detail"] for g in r2["gates"] if g["status"] == "fail"],
                          "live_after": lifecycle.state()["live"]}
    res["worse_model"]["pass"] = r2["status"] == "rejected" and lifecycle.state()["live"] == m1

    m3 = lifecycle.train_challenger(v, site, by="eval", seed=1)
    r3 = lifecycle.report(m3)
    res["retrain"] = {"id": m3, "status": r3["status"], "warning": r3.get("warning"),
                      "gates": [(g["gate"], g["status"], g["detail"]) for g in r3["gates"]]}
    if r3["status"] == "candidate":
        res["retrain"]["after_approval"] = lifecycle.approve(m3, "eval-admin", "seed change")
        lifecycle.promote(m3, "eval-admin", "eval script: end shadow early", override_shadow=True)
        res["retrain"]["live_after_promote"] = lifecycle.state()["live"]
        back = lifecycle.rollback("eval-admin", "eval script: test rollback")
        res["rollback"] = {"restored": back, "pass": back == m1 and lifecycle.state()["live"] == m1}
    res["history"] = lifecycle.state()["history"]
    print(json.dumps(res, indent=2, default=str))
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "retrain_eval.json").write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
