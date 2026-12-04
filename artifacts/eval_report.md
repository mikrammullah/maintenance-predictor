# Evaluation report: NASA C-MAPSS FD001

Trained on 80 engines; lead time measured on 20 held-out engines; RUL and alerts scored on the official test set (100 engines, 13096 rows).
Sensors used: setting_1, setting_2, s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21.
Alert threshold 0.344, chosen on out-of-fold training data (OOF recall 0.95, precision 0.92).

| # | Constraint | Result | Pass |
| --- | --- | --- | --- |
| 1 | Split by machine, never by row | 0 engines shared | PASS |
| 2 | Beat naive baseline by 40%+ | model 11.3 vs baseline 41.9 RMSE (73% lower) | PASS |
| 3 | RUL RMSE <= 20 cycles (FD001 test) | 11.32 cycles (capped truth); 12.68 vs uncapped truth | PASS |
| 4 | Recall >= 85% for fails within 30 | 87.3% | PASS |
| 5 | Precision >= 60% at same threshold | 87.1% | PASS |
| 6 | Median lead time >= 15 cycles | 28 cycles median over 20 engines; 0 missed, 0 alerted >60 cycles early | PASS |
| 7 | 0 invented numbers in LLM explanations | not run (needs API key) | NOT RUN |
| 8 | Works with LLM_PROVIDER=none | predictions + facts produced, LLM skipped | PASS |
| 9 | No secrets in repo files | 0 files flagged | PASS |

Extra (not pass/fail):
- Classifier ROC AUC for fails-within-30: 0.999
- Anomaly detector ROC AUC for the same target (no labels used): 0.988
