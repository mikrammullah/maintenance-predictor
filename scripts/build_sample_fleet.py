"""Build the 25-machine sample fleet (upload format v1) from public data.

    python scripts/build_sample_fleet.py            # writes examples/sample_fleet_v1/

Source: Microsoft's Azure AI "Predictive Maintenance Modelling Guide" dataset
(100 machines, hourly telemetry for 2015, error codes, maintenance and failure
records). Microsoft describes it as *simulated* historical data. The original
Azure blob is not reachable from every network, so the files are fetched from a
public GitHub mirror and checked against fixed SHA-256 hashes. A mismatch stops
the build; nothing is written from an unverified file.

Every reading in the output is a source reading. The only changes are:
renamed columns, new machine ids (the source id is kept in machines.csv),
timestamps written as ISO 8601 with a Z suffix (the source gives no time zone),
sensor values rounded to 4 decimals, and a derived `failed` column.
Nothing is filled in or synthesised. See docs/upload_format.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.validate_upload import SCHEMA_VERSION, validate_package  # noqa: E402

RAW = ROOT / "data" / "raw" / "azure_pdm"
OUT = ROOT / "examples" / "sample_fleet_v1"

MIRROR = ("https://raw.githubusercontent.com/ashishpatel26/"
          "Predictive_Maintenance_using_Machine-Learning_Microsoft_Casestudy/master/data/")
ORIGINAL = "https://azuremlsampleexperiments.blob.core.windows.net/datasets/"
SHA256 = {
    "PdM_telemetry.csv": "e580dec49d9088a3657b11a6f1b5dc99641af360597d0a6f0ea001aed1bcca3b",
    "PdM_errors.csv": "585ce81fe71a71091f554045fd31de5fdfbda959150f2f76b26f8901c3b4e812",
    "PdM_maint.csv": "a1e853a87d4f94badf92597b8665e7059e432272e6c9a1006f8476466ac4c639",
    "PdM_failures.csv": "6715d70a5fdd71196be4c98bbc9075438869270a0893f0b3b3f945dbef9bc59f",
    "PdM_machines.csv": "711f25f2e88ebd77ba1633f347edb0fd8144bfd7a1ff1ba30fe245e7e04dafb0",
}
N_MACHINES = 25
SENSORS = {  # source column -> (upload column, description). Units: the source states none.
    "volt": ("voltage", "Voltage reading, one value per hour. Unit not stated by the source."),
    "rotate": ("rotation", "Rotation reading, one value per hour. Unit not stated by the source."),
    "pressure": ("pressure", "Pressure reading, one value per hour. Unit not stated by the source."),
    "vibration": ("vibration", "Vibration reading, one value per hour. Unit not stated by the source."),
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        f = RAW / name
        if not f.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(MIRROR + name, f)
        if sha256(f) != digest:
            f.unlink()
            raise SystemExit(f"{name}: SHA-256 mismatch, file removed. Nothing was written.")


def iso(ts: pd.Series) -> pd.Series:
    return ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def select_machines(machines: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, stratified by model. Each model gets a share of the 25 in
    proportion to its share of the 100 source machines (largest remainder). Within a
    model, machines are sorted by (failure count, source id) and evenly spaced
    positions are taken, so each model's fewest- and most-failing machines are in."""
    n_fail = failures.groupby("machineID").size()
    m = machines.assign(n_failures=machines["machineID"].map(n_fail).fillna(0).astype(int))
    sizes = m["model"].value_counts().sort_index()
    quota = sizes * N_MACHINES / sizes.sum()
    take = np.floor(quota).astype(int)
    for k in (quota - take).sort_values(ascending=False).index[: N_MACHINES - take.sum()]:
        take[k] += 1
    parts = []
    for model, g in m.groupby("model"):
        g = g.sort_values(["n_failures", "machineID"]).reset_index(drop=True)
        idx = np.unique(np.round(np.linspace(0, len(g) - 1, take[model])).astype(int))
        assert len(idx) == take[model]
        parts.append(g.iloc[idx])
    out = pd.concat(parts).sort_values("machineID").reset_index(drop=True)
    assert len(out) == N_MACHINES
    return out


def build(out: Path = OUT) -> None:
    download()
    rd = lambda n, **kw: pd.read_csv(RAW / n, **kw)  # noqa: E731
    tel = rd("PdM_telemetry.csv", parse_dates=["datetime"])
    err = rd("PdM_errors.csv", parse_dates=["datetime"])
    mnt = rd("PdM_maint.csv", parse_dates=["datetime"])
    fail = rd("PdM_failures.csv", parse_dates=["datetime"])
    mach = rd("PdM_machines.csv")

    sel = select_machines(mach, fail)
    ids = {src: f"AZ-{src:03d}" for src in sel["machineID"]}
    keep = lambda df: df[df["machineID"].isin(ids)].copy()  # noqa: E731
    tel, err, mnt, fail = keep(tel), keep(err), keep(mnt), keep(fail)

    out.mkdir(parents=True, exist_ok=True)

    # telemetry.csv (wide). `failed` = 1 on the reading at the failure timestamp.
    t = pd.DataFrame({"machine_id": tel["machineID"].map(ids), "timestamp": tel["datetime"]})
    for src, (col, _) in SENSORS.items():
        t[col] = tel[src].round(4)
    fail_keys = set(zip(fail["machineID"].map(ids), fail["datetime"]))
    t["failed"] = [int(k in fail_keys) for k in zip(t["machine_id"], t["timestamp"])]
    t = t.sort_values(["machine_id", "timestamp"])
    t["timestamp"] = iso(t["timestamp"])
    t.to_csv(out / "telemetry.csv", index=False)

    pd.DataFrame({
        "machine_id": sel["machineID"].map(ids),
        "machine_type": "azure_pdm_" + sel["model"],
        "model": sel["model"],
        "age_years": sel["age"],
        "source": "azure_pdm",
        "source_machine_id": sel["machineID"].astype(str),
    }).to_csv(out / "machines.csv", index=False)

    pd.DataFrame([{"sensor": c, "unit": "unknown", "description": d, "source_column": s}
                  for s, (c, d) in SENSORS.items()]).to_csv(out / "sensors.csv", index=False)

    f = pd.DataFrame({"machine_id": fail["machineID"].map(ids), "timestamp": fail["datetime"],
                      "component": fail["failure"], "outcome": "failure_confirmed"})
    f = f.sort_values(["machine_id", "timestamp", "component"])
    f["timestamp"] = iso(f["timestamp"])
    f.to_csv(out / "failures.csv", index=False)

    # A maintenance record at the same time and component as a failure is the repair
    # of that failure; every other record is treated as scheduled. The source does not
    # label this; the rule is ours and is stated in the doc.
    fk = set(zip(fail["machineID"], fail["datetime"], fail["failure"]))
    m = pd.DataFrame({"machine_id": mnt["machineID"].map(ids), "timestamp": mnt["datetime"],
                      "component": mnt["comp"],
                      "reason": ["failure_repair" if k in fk else "scheduled"
                                 for k in zip(mnt["machineID"], mnt["datetime"], mnt["comp"])]})
    m = m.sort_values(["machine_id", "timestamp", "component"])
    m["timestamp"] = iso(m["timestamp"])
    m.to_csv(out / "maintenance.csv", index=False)

    e = pd.DataFrame({"machine_id": err["machineID"].map(ids), "timestamp": err["datetime"],
                      "error_code": err["errorID"]}).sort_values(["machine_id", "timestamp", "error_code"])
    e["timestamp"] = iso(e["timestamp"])
    e.to_csv(out / "errors.csv", index=False)

    files = ["telemetry.csv", "machines.csv", "sensors.csv", "failures.csv", "maintenance.csv", "errors.csv"]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "name": "Sample fleet: 25 machines from the Azure predictive maintenance dataset",
        "data_origin": "simulated",
        "data_origin_note": ("Microsoft generated this data to resemble real machines; it is not plant data. "
                             "No values were filled in or synthesised by this build."),
        "contains_synthesized_values": False,
        "timestamp_timezone": "unknown (source has none); written with Z as a convention",
        "sources": [{
            "name": "Microsoft Azure AI Predictive Maintenance Modelling Guide dataset",
            "original_url": ORIGINAL,
            "download_url": MIRROR,
            "license": ("Not stated by Microsoft for the data files; the GitHub mirror has no LICENSE file. "
                        "Treat as demo and testing data only, not for redistribution outside this project."),
            "files": [{"name": n, "sha256": d} for n, d in SHA256.items()],
        }],
        "selection": {
            "rule": ("Stratified by model in proportion to the 100 source machines; within each model, "
                     "machines sorted by (failure count, source id) and evenly spaced positions taken "
                     "(numpy linspace, rounded). Deterministic."),
            "source_machine_ids": [int(x) for x in sel["machineID"]],
        },
        "transformations": [
            "columns renamed (volt->voltage, rotate->rotation)",
            "machine ids AZ-<source id, 3 digits>",
            "timestamps as ISO 8601 with Z",
            "sensor values rounded to 4 decimals",
            "failed = 1 on the telemetry row whose timestamp equals a failure record",
            "maintenance.reason derived: failure_repair if same machine, time and component as a failure",
        ],
        "counts": {
            "machines": int(len(sel)),
            "telemetry_rows": int(len(t)),
            "failure_records": int(len(f)),
            "failure_moments": int(f[["machine_id", "timestamp"]].drop_duplicates().shape[0]),
            "machines_with_failures": int(f["machine_id"].nunique()),
            "maintenance_records": int(len(m)),
            "errors": int(len(e)),
        },
        "files": [{"name": n, "sha256": sha256(out / n)} for n in files],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    errors = validate_package(out)
    if errors:
        raise SystemExit("Validation failed:\n" + "\n".join(errors))
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Wrote {out} and it passed validation.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    build(Path(ap.parse_args().out))
