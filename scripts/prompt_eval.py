"""Compare prompt versions on the same facts before switching the live prompt.

For N held-out C-MAPSS engines, builds the facts (with similar past cases from a seeded memory),
asks the configured AI with each prompt version, and reports per version:
  - invented-number rate     (pass: 0)
  - invented case-id rate    (pass: 0)
  - fallback rate            (text replaced by the fixed template)
  - share of replies citing a shown case when one was shown (v2 should be > 0; v1 is not asked to)

Memory seeding: C-MAPSS has no work orders. Each training engine's last cycle becomes a case with
failure mode "HPC degradation", the single fault mode NASA documents for FD001. That tests whether
the AI cites real ids, not whether the cases are useful for diagnosis.

Costs API credits. Usage: python scripts/prompt_eval.py --n 20 --versions v1 v2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MP_SITE_DIR", tempfile.mkdtemp(prefix="prompt_eval_"))

from mpredict import llm, memory  # noqa: E402
from mpredict.pipeline import build_facts, train  # noqa: E402
from mpredict.data import cmapss_spec  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from drift_eval import split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--versions", nargs="+", default=llm.prompt_versions())
    a = ap.parse_args()
    cfg = llm.current_config()
    if cfg["provider"] == "none":
        sys.exit("No AI provider configured (LLM_PROVIDER=none). Nothing to compare.")

    fit_df, hold_df = split()
    pred = train(fit_df, cmapss_spec(), seed=42)
    s_fit = pred.predict(fit_df)
    for mid, g in s_fit.groupby("machine_id"):
        memory.add_case(site_source="eval", machine_id=mid, failure_mode="HPC degradation",
                        source="dataset", drivers=pred.drivers(g.sort_values("t").iloc[-1]), outcome="failure_confirmed")
    s_hold = pred.predict(hold_df)
    machines = sorted(hold_df["machine_id"].unique())[: a.n]
    out = {}
    for v in a.versions:
        stats = {"n": 0, "errors": 0, "invented_numbers": 0, "invented_case_ids": 0, "fallback": 0,
                 "shown_cases": 0, "cited_shown_case": 0}
        for mid in machines:
            row = s_hold[s_hold["machine_id"] == mid].sort_values("t").iloc[-1]
            cases = memory.similar_cases("eval", mid, "", pred.drivers(row))
            facts = build_facts(pred, s_hold, mid, past_cases=cases)
            r = llm.explain(facts, config={**cfg, "prompt_version": v})
            if r["error"]:
                stats["errors"] += 1
                continue
            stats["n"] += 1
            stats["invented_numbers"] += bool(r["unsupported_numbers"])
            stats["invented_case_ids"] += bool(r["unsupported_case_ids"])
            stats["fallback"] += r["fallback_used"]
            if cases:
                stats["shown_cases"] += 1
                raw = r["llm_text_rejected"] or r["text"]
                stats["cited_shown_case"] += any(c["case_id"] in raw for c in cases)
        n = max(stats["n"], 1)
        stats.update({"invented_number_rate": stats["invented_numbers"] / n,
                      "invented_case_id_rate": stats["invented_case_ids"] / n,
                      "pass": stats["n"] > 0 and stats["invented_numbers"] == 0 and stats["invented_case_ids"] == 0})
        out[v] = stats
    print(json.dumps(out, indent=2))
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "prompt_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
