"""Validate an upload package (format v1) before sending it to the API.

    python scripts/validate_upload.py examples/sample_fleet_v1
    python scripts/validate_upload.py my_plant/telemetry.csv      # a lone telemetry file

Exit code 0 = valid (warnings may still be printed), 1 = invalid.
Standard library only, so the API can import it:

    from scripts.validate_upload import validate_package
    errors = validate_package(path)              # [] means valid
    errors, warnings = validate_package(path, with_warnings=True)

Per-row rules come from schema/upload_v1.schema.json. Cross-file rules are below
and in docs/upload_format.md.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "upload_v1.schema.json"
SCHEMA_VERSION = "1.0"
MAX_REPORTED = 10  # per rule, so one broken column doesn't print 200,000 lines
SUPPORTED_KEYWORDS = {"type", "required", "properties", "additionalProperties", "enum", "pattern",
                      "minimum", "minLength", "$ref", "description"}


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


def _resolve(node: dict, schema: dict) -> dict:
    while "$ref" in node:
        node = schema["$defs"][node["$ref"].split("/")[-1]]
    return node


def _parse(raw: str, types: list[str]):
    """CSV cell -> typed value per the allowed JSON types. Returns (value, ok)."""
    if raw == "":
        return None, "null" in types
    if "integer" in types and re.fullmatch(r"-?\d+", raw):
        return int(raw), True
    if "number" in types:
        try:
            v = float(raw)
            if v != v or v in (float("inf"), float("-inf")):
                return raw, False
            return v, True
        except ValueError:
            pass
    if "string" in types:
        return raw, True
    return raw, False


def _check_value(raw: str, rule: dict, schema: dict) -> str | None:
    rule = _resolve(rule, schema)
    unknown = set(rule) - SUPPORTED_KEYWORDS
    if unknown:
        raise ValueError(f"schema uses unsupported keywords {unknown}")
    types = rule["type"] if isinstance(rule["type"], list) else [rule["type"]]
    v, ok = _parse(raw, types)
    if not ok:
        return f"expected {'/'.join(types)}, got {raw!r}"
    if v is None:
        return None
    if "enum" in rule and v not in rule["enum"]:
        return f"must be one of {rule['enum']}, got {raw!r}"
    if "pattern" in rule and not re.search(rule["pattern"], str(v)):
        return f"does not match {rule['pattern']}: {raw!r}"
    if "minLength" in rule and len(str(v)) < rule["minLength"]:
        return "empty"
    if "minimum" in rule and isinstance(v, (int, float)) and v < rule["minimum"]:
        return f"below minimum {rule['minimum']}: {raw!r}"
    return None


class _Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self._counts: dict[str, int] = defaultdict(int)

    def err(self, rule: str, msg: str) -> None:
        self._counts[rule] += 1
        if self._counts[rule] <= MAX_REPORTED:
            self.errors.append(msg)
        elif self._counts[rule] == MAX_REPORTED + 1:
            self.errors.append(f"... more errors of type '{rule}' not shown")


def _read_file(path: Path, defn: dict, schema: dict, rep: _Report) -> tuple[list[str], list[dict]]:
    name = path.name
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            rep.err(f"{name}:empty", f"{name}: file is empty")
            return [], []
        header = [h.strip() for h in header]
        if len(set(header)) != len(header):
            rep.err(f"{name}:dupcol", f"{name}: duplicate column names {sorted({h for h in header if header.count(h) > 1})}")
        missing = [c for c in defn["required"] if c not in header]
        if missing:
            rep.err(f"{name}:missing", f"{name}: missing required columns {missing}")
            return header, []
        props, extra = defn["properties"], defn["additionalProperties"]
        rules = [props.get(h, extra) for h in header]
        rows = []
        for i, rec in enumerate(reader, start=2):
            if len(rec) != len(header):
                rep.err(f"{name}:width", f"{name} line {i}: {len(rec)} cells, header has {len(header)}")
                continue
            row = {}
            for h, cell, rule in zip(header, rec, rules):
                cell = cell.strip()
                if h in defn["required"] and cell == "":
                    rep.err(f"{name}:{h}:blank", f"{name} line {i}: required column '{h}' is empty")
                    continue
                problem = _check_value(cell, rule, schema)
                if problem:
                    rep.err(f"{name}:{h}", f"{name} line {i}, column '{h}': {problem}")
                row[h] = cell
            row["_line"] = i
            rows.append(row)
    key = defn.get("x-key", [])
    seen: dict[tuple, int] = {}
    for r in rows:
        k = tuple(r.get(c, "") for c in key)
        if k in seen:
            rep.err(f"{name}:dupkey", f"{name} line {r['_line']}: duplicate {key} {k} (first on line {seen[k]})")
        else:
            seen[k] = r["_line"]
    return header, rows


_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")


def _ts(raw: str | None) -> datetime | None:
    """Parse a valid v1 timestamp (UTC, ending in Z). Anything else returns None; the
    per-cell check has already reported it, so cross-file checks just skip it."""
    if not raw or not _TS.match(raw):
        return None
    try:
        return datetime.fromisoformat(raw[:-1] + "+00:00")
    except ValueError:
        return None


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_package(path: str | Path, with_warnings: bool = False):
    path = Path(path)
    schema = load_schema()
    rep = _Report()
    files = {d["x-file"]: d for d in schema["$defs"].values() if isinstance(d, dict) and "x-file" in d}

    if path.is_file():
        base, present = path.parent, {"telemetry.csv": path}
    elif path.is_dir():
        base = path
        present = {n: path / n for n in files if (path / n).exists()}
    else:
        rep.err("path", f"{path}: not found")
        return (rep.errors, rep.warnings) if with_warnings else rep.errors
    if "telemetry.csv" not in present:
        rep.err("telemetry", f"{base}: telemetry.csv is required")
        return (rep.errors, rep.warnings) if with_warnings else rep.errors

    data = {n: _read_file(p, files[n], schema, rep) for n, p in present.items()}
    t_header, t_rows = data["telemetry.csv"]
    fixed = set(files["telemetry.csv"]["properties"])
    sensors = [h for h in t_header if h not in fixed]
    if t_header and not sensors:
        rep.err("telemetry:nosensor", "telemetry.csv: no sensor columns")

    # Per-machine time ranges; spacing must be regular because the model counts
    # remaining life in rows.
    times: dict[str, list[datetime]] = defaultdict(list)
    for r in t_rows:
        ts = _ts(r.get("timestamp"))
        if ts is not None and r.get("machine_id"):
            times[r["machine_id"]].append(ts)
    t_ids = set(times)
    rng = {m: (min(ts), max(ts)) for m, ts in times.items() if ts}
    for m, ts in times.items():
        ts.sort()
        gaps = {(b - a).total_seconds() for a, b in zip(ts, ts[1:])}
        if len(gaps) > 1:
            rep.err("telemetry:spacing", f"telemetry.csv: machine {m} is not evenly spaced ({len(gaps)} different gaps "
                                         f"between readings, from {min(gaps):g}s to {max(gaps):g}s). Remaining life is "
                                         "counted in rows, so a gap makes the warning horizon wrong; resample to a fixed "
                                         "interval and leave missing readings as empty cells")
    for s in sensors:
        vals = {r.get(s) for r in t_rows if r.get(s)}
        if len(vals) <= 1:
            rep.warnings.append(f"telemetry.csv: sensor '{s}' is constant or empty; the model will drop it")

    def ids_known(fname: str) -> None:
        for r in data[fname][1]:
            if r.get("machine_id") and r["machine_id"] not in t_ids:
                rep.err(f"{fname}:unknown_id", f"{fname} line {r['_line']}: machine '{r['machine_id']}' has no telemetry")

    if "machines.csv" in data:
        listed = {r.get("machine_id") for r in data["machines.csv"][1]}
        for m in sorted(t_ids - listed):
            rep.err("machines:missing", f"machines.csv: telemetry machine '{m}' is not listed")
        ids_known("machines.csv")
    else:
        rep.warnings.append("machines.csv missing: machine types unknown, so per-type checks and drift 'shadow' mode cannot work")

    if "sensors.csv" in data:
        listed = {r.get("sensor") for r in data["sensors.csv"][1]}
        for s in sensors:
            if s not in listed:
                rep.err("sensors:missing", f"sensors.csv: sensor column '{s}' is not described")
        for r in data["sensors.csv"][1]:
            if r.get("sensor") not in sensors:
                rep.err("sensors:extra", f"sensors.csv line {r['_line']}: '{r.get('sensor')}' is not a telemetry column")
        unknown = [r["sensor"] for r in data["sensors.csv"][1] if r.get("unit", "").lower() == "unknown"]
        if unknown:
            rep.warnings.append(f"sensors.csv: unit unknown for {unknown}")
    else:
        rep.warnings.append("sensors.csv missing: units unknown")

    fail_keys = set()
    if "failures.csv" in data:
        ids_known("failures.csv")
        for r in data["failures.csv"][1]:
            m = r.get("machine_id")
            ts = _ts(r.get("timestamp"))
            if ts is None:
                continue
            if m in rng and not (rng[m][0] <= ts <= rng[m][1]):
                rep.err("failures:range", f"failures.csv line {r['_line']}: failure at {r['timestamp']} is outside "
                                          f"machine {m}'s telemetry ({rng[m][0]:%Y-%m-%d} to {rng[m][1]:%Y-%m-%d})")
            fail_keys.add((m, r["timestamp"]))
        per_machine = defaultdict(int)
        for m, _ in fail_keys:
            per_machine[m] += 1
        multi = sum(1 for v in per_machine.values() if v > 1)
        if multi:
            rep.warnings.append(f"failures.csv: {multi} machines have more than one failure; the current model "
                                "(mpredict/data.py) learns only from each machine's FIRST failure")
    for fname in ("maintenance.csv", "errors.csv"):
        if fname in data:
            ids_known(fname)

    if "failed" in t_header:
        flagged = {(r["machine_id"], r["timestamp"]) for r in t_rows if r.get("failed") == "1"}
        if "failures.csv" in data and flagged != fail_keys:
            only_t, only_f = flagged - fail_keys, fail_keys - flagged
            rep.err("failed:mismatch", f"telemetry 'failed' column disagrees with failures.csv: {len(only_t)} flagged rows "
                                       f"not in failures.csv, {len(only_f)} failures with no flagged row "
                                       f"(e.g. {sorted(only_t or only_f)[:3]})")

    mf = base / "manifest.json"
    if path.is_dir() and mf.exists():
        try:
            man = json.loads(mf.read_text())
        except json.JSONDecodeError as e:
            rep.err("manifest:json", f"manifest.json: invalid JSON ({e})")
            man = {}
        if man and man.get("schema_version") != SCHEMA_VERSION:
            rep.err("manifest:version", f"manifest.json: schema_version must be '{SCHEMA_VERSION}', got {man.get('schema_version')!r}")
        for f in man.get("files", []):
            p = base / f.get("name", "")
            if not p.exists():
                rep.err("manifest:file", f"manifest.json lists {f.get('name')!r}, which is missing")
            elif f.get("sha256") and _sha256(p) != f["sha256"]:
                rep.err("manifest:sha", f"manifest.json: SHA-256 of {f['name']} does not match (file changed after the manifest was written)")
        if man and man.get("contains_synthesized_values") is not False and man.get("data_origin") != "real":
            rep.warnings.append("manifest.json: 'contains_synthesized_values' is not false; check which values are synthetic before using them")
    elif path.is_dir():
        rep.warnings.append("manifest.json missing: data origin and licence unknown")

    return (rep.errors, rep.warnings) if with_warnings else rep.errors


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    errors, warnings = validate_package(argv[0], with_warnings=True)
    for w in warnings:
        print("WARNING:", w)
    for e in errors:
        print("ERROR:", e)
    print("INVALID" if errors else "VALID", f"({len(errors)} errors, {len(warnings)} warnings)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
