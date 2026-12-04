from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mpredict import llm
from mpredict.data import DataSpec, to_canonical
from mpredict.features import build_features
from mpredict.pipeline import build_facts, debounced_first_alert, train
from mpredict.synthetic import make_pump_fleet

ROOT = Path(__file__).resolve().parent.parent
PUMP_SPEC = DataSpec.from_yaml(ROOT / "config" / "example_pumps.yaml")


def test_failed_col_gives_rul_and_censors_unfailed():
    raw = make_pump_fleet(6, seed=3, censored_frac=0.5)
    df = to_canonical(raw, PUMP_SPEC)
    for mid, g in df.groupby("machine_id"):
        if raw.loc[raw.pump_id == mid, "failed"].sum():
            assert g["rul"].iloc[-1] == 0 and g["rul"].iloc[0] == len(g) - 1
        else:
            assert g["rul"].isna().all()


def test_features_have_no_lookahead():
    df = to_canonical(make_pump_fleet(2, seed=0), PUMP_SPEC)
    sensors = PUMP_SPEC.sensor_cols
    cut = df[df["t"] <= 100]
    full = build_features(df, sensors).loc[cut.index]
    part = build_features(cut, sensors)
    pd.testing.assert_frame_equal(full, part)


def test_labeled_and_unlabeled_training():
    raw = make_pump_fleet(20, seed=1)
    df = to_canonical(raw, PUMP_SPEC)
    p = train(df, PUMP_SPEC)
    s = p.predict(df)
    assert p.has_labels and {"fail_prob", "rul_pred"} <= set(s.columns)
    near = s[df["rul"] <= 10]["fail_prob"].mean()
    far = s[df["rul"] >= 100]["fail_prob"].mean()
    assert near > 0.5 > far

    spec = DataSpec(**{**PUMP_SPEC.__dict__, "failed_col": None})
    p2 = train(to_canonical(raw.drop(columns="failed"), spec), spec)
    assert not p2.has_labels
    facts = build_facts(p2, p2.predict(to_canonical(raw, spec)), "P-001")
    assert "note" in facts and "failure_probability_within_horizon" not in facts


def test_number_check():
    facts = {"failure_probability_within_horizon": 0.83, "predicted_remaining_life_steps": 22,
             "top_drivers": [{"sensor": "s11", "change_vs_baseline": -0.4512, "z": 4.1}]}
    ok = "s11 dropped 0.45 (z 4.1). 83% chance; about 22 steps left. 3 checks below."
    assert llm.unsupported_numbers(ok, facts) == []
    bad = "Bearing at 92 C, failure in 14 days, probability 0.83."
    assert llm.unsupported_numbers(bad, facts) == ["92", "14"]


def test_llm_failures_never_raise(monkeypatch):
    facts = {"x": 1}
    assert llm.explain(facts, provider="none")["error"]
    assert "Unknown" in llm.explain(facts, provider="bogus")["error"]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert "not set" in llm.explain(facts, provider="anthropic")["error"]

    def boom(prompt):
        raise ConnectionError("network down")
    monkeypatch.setitem(llm.PROVIDERS, "anthropic", boom)
    assert "network down" in llm.explain(facts, provider="anthropic")["error"]


def test_explain_flags_invented_numbers(monkeypatch):
    monkeypatch.setitem(llm.PROVIDERS, "openai", lambda prompt: "Probability 0.83, temperature 97 C.")
    r = llm.explain({"p": 0.83}, provider="openai")
    assert r["text"] and r["unsupported_numbers"] == ["97"]


def test_debounce():
    s = pd.Series([0, 1, 0, 1, 1, 1, 1], dtype=bool)
    assert debounced_first_alert(s, 3) == 5
    assert debounced_first_alert(pd.Series([True, False]), 3) is None


@pytest.mark.skipif(not (ROOT / "artifacts" / "model_fd001.joblib").exists(), reason="run scripts/evaluate.py first")
def test_dashboard_demo_renders(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LLM_PROVIDER", "none")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any("unavailable" in i.value for i in at.info)
