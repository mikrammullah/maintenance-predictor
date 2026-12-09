"""Upload format v1: the sample fleet is valid, and the validator catches broken packages."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mpredict.data import DataSpec, to_canonical  # noqa: E402
from scripts.validate_upload import validate_package  # noqa: E402

SAMPLE = ROOT / "examples" / "sample_fleet_v1"


def test_sample_fleet_is_valid():
    errors, warnings = validate_package(SAMPLE, with_warnings=True)
    assert errors == []
    assert any("FIRST failure" in w for w in warnings)  # the known model limitation is surfaced


def test_sample_fleet_shape_and_honesty_labels():
    man = json.loads((SAMPLE / "manifest.json").read_text())
    assert man["counts"]["machines"] == 25
    assert man["data_origin"] == "simulated"
    assert man["contains_synthesized_values"] is False
    assert all(len(f["sha256"]) == 64 for s in man["sources"] for f in s["files"])
    m = pd.read_csv(SAMPLE / "machines.csv")
    assert m["machine_id"].nunique() == 25
    assert pd.read_csv(SAMPLE / "sensors.csv")["unit"].eq("unknown").all()  # never guessed


def test_sample_loads_into_current_pipeline():
    spec = DataSpec.from_yaml(ROOT / "config" / "sample_fleet_v1.yaml")
    df = to_canonical(pd.read_csv(SAMPLE / "telemetry.csv"), spec)
    assert df["machine_id"].nunique() == 25
    assert df["rul"].notna().groupby(df["machine_id"]).any().sum() == 23  # two machines never fail


@pytest.fixture
def pkg(tmp_path):
    d = tmp_path / "pkg"
    shutil.copytree(SAMPLE, d)
    tel = pd.read_csv(d / "telemetry.csv")
    two = sorted(tel["machine_id"].unique())[:2]
    keep = tel["machine_id"].isin(two)
    tel[keep].to_csv(d / "telemetry.csv", index=False)
    for n in ["machines.csv", "failures.csv", "maintenance.csv", "errors.csv"]:
        f = pd.read_csv(d / n)
        f[f["machine_id"].isin(two)].to_csv(d / n, index=False)
    (d / "manifest.json").unlink()
    assert validate_package(d) == []
    return d


def _edit(path, fn):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    fn(df).to_csv(path, index=False)


@pytest.mark.parametrize("change, expect", [
    (lambda d: _edit(d / "telemetry.csv", lambda x: x.drop(columns="timestamp")), "missing required columns"),
    (lambda d: _edit(d / "telemetry.csv", lambda x: x.assign(timestamp=x["timestamp"].str.replace("T", " "))), "does not match"),
    (lambda d: _edit(d / "telemetry.csv", lambda x: x.assign(voltage=["abc"] + list(x["voltage"][1:]))), "expected number"),
    (lambda d: _edit(d / "telemetry.csv", lambda x: pd.concat([x, x.head(1)])), "duplicate"),
    (lambda d: _edit(d / "telemetry.csv", lambda x: x.assign(failed="0")), "disagrees with failures.csv"),
    (lambda d: _edit(d / "failures.csv", lambda x: x.assign(outcome="false_alarm")), "must be one of"),
    (lambda d: _edit(d / "failures.csv", lambda x: x.assign(timestamp="2030-01-01T00:00:00Z")), "outside"),
    (lambda d: _edit(d / "machines.csv", lambda x: x.head(1)), "is not listed"),
    (lambda d: _edit(d / "sensors.csv", lambda x: x.head(3)), "is not described"),
    (lambda d: _edit(d / "errors.csv", lambda x: x.assign(machine_id="AZ-999")), "has no telemetry"),
    (lambda d: (d / "telemetry.csv").unlink(), "telemetry.csv is required"),
    (lambda d: _edit(d / "telemetry.csv", lambda x: x.drop(index=100)), "evenly spaced"),
])
def test_validator_rejects(pkg, change, expect):
    change(pkg)
    errors = validate_package(pkg)
    assert errors and any(expect in e for e in errors), errors


def test_manifest_checksum_detects_edits(tmp_path):
    d = tmp_path / "pkg"
    shutil.copytree(SAMPLE, d)
    with (d / "errors.csv").open("a") as fh:
        fh.write("AZ-099,2015-12-01T06:00:00Z,error9\n")
    assert any("SHA-256" in e for e in validate_package(d))


def test_lone_telemetry_file_is_accepted(pkg):
    errors, warnings = validate_package(pkg / "telemetry.csv", with_warnings=True)
    assert errors == []
    assert any("machines.csv missing" in w for w in warnings)


def test_bad_timestamp_is_reported_not_crashed(tmp_path):
    (tmp_path / "telemetry.csv").write_text(
        "machine_id,timestamp,v\nA,2015-01-01T00:00:00Z,1\nA,2015-01-01T01:00:00,2\nA,2015-01-01T02:00:00+02:00,3\n")
    errors = validate_package(tmp_path)
    assert sum("does not match" in e for e in errors) == 2
