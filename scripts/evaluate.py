"""Train on NASA C-MAPSS FD001 and check the 9 pass/fail constraints from the plan.

Usage:
    python scripts/evaluate.py              # constraints 1-6, 8, 9 (no API calls)
    python scripts/evaluate.py --llm 50     # also constraint 7: 50 LLM explanations (costs API credits)

Writes artifacts/eval_report.md and artifacts/eval_results.json, and saves the trained
model to artifacts/model_fd001.joblib for the dashboard.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mpredict import llm  # noqa: E402
from mpredict.data import cmapss_spec, load_cmapss_fd001  # noqa: E402
from mpredict.pipeline import ARTIFACTS, build_facts, debounced_first_alert, train  # noqa: E402

SEED = 42
HOLDOUT_UNITS = 20


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def secret_scan() -> list[str]:
    patterns = [r"sk-ant-[A-Za-z0-9_\-]{20,}", r"sk-[A-Za-z0-9]{32,}", r"AIza[0-9A-Za-z_\-]{35}"]
    try:
        files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except Exception:
        files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
    hits = []
    for f in files:
        p = ROOT / f
        if not p.is_file() or p.stat().st_size > 2_000_000:
            continue
        text = p.read_text(errors="ignore")
        for pat in patterns:
            if re.search(pat, text):
                hits.append(f)
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", type=int, default=0, help="number of LLM explanations to check (0 = skip)")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    train_df, test_df = load_cmapss_fd001()
    spec = cmapss_spec()

    # Constraint 1: split by machine. 20 training engines are held out entirely for lead time.
    rng = np.random.default_rng(SEED)
    units = np.sort(train_df["machine_id"].unique())
    hold = set(rng.choice(units, HOLDOUT_UNITS, replace=False).tolist())
    fit_df = train_df[~train_df["machine_id"].isin(hold)].reset_index(drop=True)
    hold_df = train_df[train_df["machine_id"].isin(hold)].reset_index(drop=True)
    overlap = set(fit_df["machine_id"]) & set(hold_df["machine_id"])

    pred = train(fit_df, spec, seed=SEED)
    cap, H = pred.rul_cap, pred.horizon

    # Constraints 2-3: RUL on the official test set, last cycle of each engine.
    scored_test = pred.predict(test_df)
    scored_test["rul_true"] = test_df["rul"].to_numpy()
    last = scored_test.sort_values("t").groupby("machine_id").tail(1)
    y_last = last["rul_true"].clip(upper=cap)
    model_rmse = rmse(last["rul_pred"], y_last)
    model_rmse_uncapped = rmse(last["rul_pred"], last["rul_true"])
    base_rmse = rmse(np.full(len(last), pred.train_rul_mean), y_last)

    # Constraints 4-5: row-level "fails within H" on every test row.
    y_cls = (scored_test["rul_true"] <= H).astype(int)
    recall = float(recall_score(y_cls, scored_test["alert"]))
    precision = float(precision_score(y_cls, scored_test["alert"]))
    anomaly_auc = float(roc_auc_score(y_cls, scored_test["anomaly_score"]))
    cls_auc = float(roc_auc_score(y_cls, scored_test["fail_prob"]))

    # Constraint 6: lead time on held-out run-to-failure engines (3 consecutive alerts).
    scored_hold = pred.predict(hold_df)
    scored_hold["rul_true"] = hold_df["rul"].to_numpy()
    leads, missed, early = [], 0, 0
    for _, g in scored_hold.sort_values("t").groupby("machine_id"):
        i = debounced_first_alert(g["alert"].reset_index(drop=True))
        if i is None:
            missed += 1
            continue
        lead = int(g["rul_true"].iloc[i])
        leads.append(lead)
        early += lead > 2 * H
    median_lead = float(np.median(leads)) if leads else 0.0

    # Constraint 8: the whole thing runs with the LLM disabled.
    worst = last.sort_values("fail_prob", ascending=False)["machine_id"].iloc[0]
    facts = build_facts(pred, scored_test, worst)
    off = llm.explain(facts, provider="none")
    runs_without_llm = off["text"] is None and off["error"] is not None and bool(facts)

    # Constraint 7: LLM honesty (only when asked, because it costs money).
    llm_result = {"status": "NOT RUN", "detail": "run with --llm 50 and an API key"}
    if args.llm:
        provider = llm.provider_name()
        ids = last.sort_values("fail_prob", ascending=False)["machine_id"].tolist()[: args.llm]
        n_ok, n_bad, errors, examples = 0, 0, 0, []
        for mid in ids:
            r = llm.explain(build_facts(pred, scored_test, mid), provider=provider)
            if r["error"]:
                errors += 1
                continue
            n_ok += 1
            if r["unsupported_numbers"]:
                n_bad += 1
                examples.append({"machine": int(mid), "numbers": r["unsupported_numbers"]})
        llm_result = {"status": "RUN", "provider": provider, "explanations": n_ok, "errors": errors,
                      "with_unsupported_numbers": n_bad, "examples": examples[:5]}

    secrets = secret_scan()
    pred.save(ARTIFACTS / "model_fd001.joblib")

    checks = [
        (1, "Split by machine, never by row", f"{len(overlap)} engines shared", len(overlap) == 0),
        (2, "Beat naive baseline by 40%+", f"model {model_rmse:.1f} vs baseline {base_rmse:.1f} RMSE "
            f"({100 * (1 - model_rmse / base_rmse):.0f}% lower)", model_rmse <= 0.6 * base_rmse),
        (3, "RUL RMSE <= 20 cycles (FD001 test)", f"{model_rmse:.2f} cycles (capped truth); "
            f"{model_rmse_uncapped:.2f} vs uncapped truth", model_rmse <= 20),
        (4, f"Recall >= 85% for fails within {H}", f"{100 * recall:.1f}%", recall >= 0.85),
        (5, "Precision >= 60% at same threshold", f"{100 * precision:.1f}%", precision >= 0.60),
        (6, "Median lead time >= 15 cycles", f"{median_lead:.0f} cycles median over {len(leads)} engines; "
            f"{missed} missed, {early} alerted >{2 * H} cycles early", median_lead >= 15 and missed == 0),
        (7, "0 invented numbers in LLM explanations",
         "not run (needs API key)" if llm_result["status"] == "NOT RUN"
         else f"{llm_result['with_unsupported_numbers']} of {llm_result['explanations']} had unsupported numbers"
              f" ({llm_result['errors']} errors)",
         None if llm_result["status"] == "NOT RUN"
         else (llm_result["explanations"] > 0 and llm_result["with_unsupported_numbers"] == 0)),
        (8, "Works with LLM_PROVIDER=none", "predictions + facts produced, LLM skipped", runs_without_llm),
        (9, "No secrets in repo files", f"{len(secrets)} files flagged" + (f": {secrets}" if secrets else ""),
         not secrets),
    ]

    lines = ["# Evaluation report: NASA C-MAPSS FD001", "",
             f"Trained on {fit_df['machine_id'].nunique()} engines; lead time measured on "
             f"{len(hold)} held-out engines; RUL and alerts scored on the official test set "
             f"({test_df['machine_id'].nunique()} engines, {len(test_df)} rows).",
             f"Sensors used: {', '.join(pred.sensors)}.",
             f"Alert threshold {pred.threshold:.3f}, chosen on out-of-fold training data "
             f"(OOF recall {pred.oof_threshold_info['oof_recall']:.2f}, "
             f"precision {pred.oof_threshold_info['oof_precision']:.2f}).", "",
             "| # | Constraint | Result | Pass |", "| --- | --- | --- | --- |"]
    for n, name, res, ok in checks:
        lines.append(f"| {n} | {name} | {res} | {'NOT RUN' if ok is None else ('PASS' if ok else 'FAIL')} |")
    lines += ["", "Extra (not pass/fail):",
              f"- Classifier ROC AUC for fails-within-{H}: {cls_auc:.3f}",
              f"- Anomaly detector ROC AUC for the same target (no labels used): {anomaly_auc:.3f}"]
    report = "\n".join(lines)
    (ARTIFACTS / "eval_report.md").write_text(report + "\n")
    results = {"checks": [{"n": n, "name": name, "result": res, "pass": ok} for n, name, res, ok in checks],
               "rmse": model_rmse, "rmse_uncapped": model_rmse_uncapped, "baseline_rmse": base_rmse,
               "recall": recall, "precision": precision, "median_lead": median_lead, "leads": leads,
               "missed": missed, "classifier_auc": cls_auc, "anomaly_auc": anomaly_auc,
               "threshold": pred.threshold, "llm": llm_result, "sensors": pred.sensors}
    (ARTIFACTS / "eval_results.json").write_text(json.dumps(results, indent=2, default=str))
    print(report)


if __name__ == "__main__":
    main()
