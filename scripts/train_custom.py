"""Train on your own CSV and print the fleet risk table.

    python scripts/train_custom.py --csv examples/synthetic_pumps.csv --config config/example_pumps.yaml
    python scripts/train_custom.py ... --explain P-007     # also ask the LLM about one machine

No held-out evaluation is done here: with your own data, hold out whole machines and
adapt scripts/evaluate.py before trusting any number.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mpredict import llm  # noqa: E402
from mpredict.data import DataSpec, quality_report  # noqa: E402
from mpredict.pipeline import ARTIFACTS, build_facts, fleet_status, train_from_csv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(ARTIFACTS / "model_custom.joblib"))
    ap.add_argument("--explain", help="machine id to explain with the LLM")
    a = ap.parse_args()

    spec = DataSpec.from_yaml(a.config)
    pred, df = train_from_csv(a.csv, spec)
    print("Data quality:\n", quality_report(df, spec.sensor_cols).to_string(index=False), "\n")
    print(f"Mode: {'failure prediction' if pred.has_labels else 'anomaly detection only (no failure labels)'}")
    print(f"Sensors used: {pred.sensors}\n")
    scored = pred.predict(df)
    cols = ["machine_id", "t", "anomaly_pct", "alert"] + (["fail_prob", "rul_pred"] if pred.has_labels else [])
    with pd.option_context("display.width", 140):
        print(fleet_status(pred, scored)[cols].head(15).to_string(index=False))
    Path(a.out).parent.mkdir(exist_ok=True)
    pred.save(a.out)
    print(f"\nSaved model to {a.out}")
    if a.explain:
        r = llm.explain(build_facts(pred, scored, a.explain))
        print("\nLLM:", r["text"] or r["error"])
        if r["unsupported_numbers"]:
            print("WARNING: numbers not found in the facts:", r["unsupported_numbers"])


if __name__ == "__main__":
    main()
