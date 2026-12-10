# Upload format v1

One standard way to hand sensor data to the predictor (and later to `POST /upload`).
A package is a folder of CSV files plus a `manifest.json`. **Only `telemetry.csv` is required.**

- Machine-readable rules: [`schema/upload_v1.schema.json`](../schema/upload_v1.schema.json) (JSON Schema of one row per file)
- Validator: `python scripts/validate_upload.py <folder or telemetry.csv>` (standard library only; exit 0 = valid)
- Worked example: [`examples/sample_fleet_v1/`](../examples/sample_fleet_v1/), 25 machines, rebuilt by `python scripts/build_sample_fleet.py`

## Files

| File | Required | One row per | Columns |
|---|---|---|---|
| `telemetry.csv` | yes | machine per reading | `machine_id`, `timestamp`, one column per sensor (numeric; empty = missing), optional `failed` (0/1) |
| `machines.csv` | no | machine | `machine_id`, `machine_type`, optional `model`, `age_years`, `source`, `source_machine_id` |
| `sensors.csv` | no | sensor column | `sensor`, `unit` (`unknown` if not known; never guess), optional `description`, `source_column` |
| `failures.csv` | no | confirmed failure | `machine_id`, `timestamp`, optional `component`, `outcome` = `failure_confirmed` |
| `maintenance.csv` | no | maintenance action | `machine_id`, `timestamp`, `component`, `reason` in `scheduled`, `failure_repair`, `inspection_finding`, `unknown` |
| `errors.csv` | no | error/alarm code | `machine_id`, `timestamp`, `error_code` |
| `manifest.json` | no (recommended) | package | `schema_version` = `"1.0"`, `data_origin` (`real` / `simulated`), `contains_synthesized_values`, sources with URL, licence and SHA-256, file SHA-256s |

Formats: `machine_id` matches `^[A-Za-z0-9._-]{1,64}$`. `timestamp` is ISO 8601 UTC with a `Z`, e.g. `2015-01-01T06:00:00Z`. Files are UTF-8, comma-separated, with a header row.

**Wide, not long**, because the current model reads wide rows (`mpredict/data.py`). A long format (`machine_id, timestamp, sensor, value`) can be pivoted before validation.

## Pass/fail rules (what the validator enforces)

A package is **INVALID** if any of these hold:

1. `telemetry.csv` is missing, or lacks `machine_id` / `timestamp`, or has no sensor column.
2. Any cell breaks its column's type, pattern or allowed values (e.g. a text value in a sensor column, a timestamp without `Z`).
3. A duplicate key: two telemetry rows for the same `(machine_id, timestamp)`, two `machines.csv` rows for one machine, and so on.
4. A companion file names a machine that has no telemetry, or `machines.csv` omits a telemetry machine.
5. `sensors.csv` misses a sensor column, or describes a column that does not exist.
6. A failure falls outside that machine's telemetry time range.
7. `telemetry.failed` and `failures.csv` disagree (both present).
8. `manifest.json` has the wrong `schema_version`, or a listed file's SHA-256 doesn't match.
9. A machine's readings are not evenly spaced (a missing row, or a changed interval). Remaining life is counted in rows, so a gap silently shifts the warning horizon. Keep the row and leave the sensor cell empty instead.

**Warnings** (valid, but read them): constant sensors, unknown units, no `machines.csv`/`sensors.csv`/manifest, and machines with more than one failure (see limitation 1 below).

Maintenance records may predate telemetry (the sample has records from 2014); that is allowed.

## Uploading to the API (PR 3, `claude/rest-api`)

`POST /upload` takes one CSV per call; it does not read the companion files yet.

1. Map the columns once: `PUT /config` with `data_spec = {"machine_col": "machine_id", "time_col": "timestamp", "sensor_cols": [...], "failed_col": "failed"}`.
2. `POST /upload?purpose=training` (or `purpose=readings`), multipart field `file` = `telemetry.csv`. Errors come back as 422 `{"detail": {"errors": [...]}}`.
3. Companion files, by hand for now: `machines.csv` → `PUT /registry/machines/{id}` `{"machine_type"}`; `sensors.csv` → `PUT /config` `sensor_descriptions` `{sensor: "description, unit"}`; `failures.csv` → already carried by the `failed` column; sensor swaps or recalibrations → `POST /registry/events`, which takes a row number (`step`), not a timestamp. `errors.csv` is not read.

Training needs at least 10 machines with a failure (default gate), or the model runs anomaly-only. The sample has 23. With 25 machines, 5 are frozen as test machines.

## How it maps onto the app

| Package | App |
|---|---|
| `telemetry.csv` | training/scoring CSV; `config/sample_fleet_v1.yaml` is the column mapping |
| `machines.machine_type` | machine registry type (per-type recall gate, drift "shadow" mode) |
| `failures.csv` | operator outcome `failure_confirmed` |
| `maintenance.reason = inspection_finding` | operator outcome `fault_found` (none in the sample) |
| `maintenance.csv` component replacements | **not** a registry change event: those are sensor swaps, recalibrations and firmware updates, which the sample has none of |
| `errors.csv` | not used by the model yet |

## The sample fleet (`examples/sample_fleet_v1`)

**Source:** Microsoft's Azure AI *Predictive Maintenance Modelling Guide* dataset: 100 machines, hourly readings of voltage, rotation, pressure and vibration for 2015, plus error codes, maintenance and failure records. Microsoft describes it as **simulated** historical data. Original location `azuremlsampleexperiments.blob.core.windows.net/datasets/` (blocked from this build environment); downloaded from a [GitHub mirror](https://github.com/ashishpatel26/Predictive_Maintenance_using_Machine-Learning_Microsoft_Casestudy) and checked against the SHA-256 values in `scripts/build_sample_fleet.py` and `manifest.json`.

**Selection:** stratified by model in proportion to the 100 source machines (model1 4, model2 4, model3 9, model4 8). Within each model, machines are sorted by (failure count, source id) and evenly spaced positions are taken, so each model's least- and most-failing machines are in. Result: 25 machines, failure counts from 0 to 19 per machine (2 machines never fail), 219,025 hourly rows, 193 failure records at 179 distinct moments (some failures replace two components at once) on 23 machines, 816 maintenance records, 979 error codes.

**What was changed:** column names, machine ids (`AZ-<source id>`; the source id is kept), timestamp format, sensor values rounded to 4 decimals, a derived `failed` column, and a derived maintenance `reason` (a record at the same machine, time and component as a failure is `failure_repair`; the rest `scheduled`; the source does not label this). **Nothing was filled in or synthesised**; the source has no gaps.

**Licence:** not stated. Microsoft gives no licence for the data files and the mirror has no LICENSE file. Use it for demos and tests in this project; don't republish it.

## Limitations: where this sample differs from real plant data

1. **The model uses only each machine's first failure.** 23 machines have 2 to 19 failures each, but `mpredict/data.py` labels rows up to the first failure and treats the rest as unknown. So 23 of 179 failure moments train the model, about 13%. Fixing that (restart the count after each repair) is a model change, not a format change, and is not in this PR.
2. **The time scale doesn't match the model's defaults.** The model's 30-step warning horizon and 125-step life cap were tuned on C-MAPSS cycles. Here a step is one hour, so the default warning is 30 hours. Set the horizon on the admin page before judging results.
3. **Too clean.** Zero missing values, no duplicate rows, perfectly hourly, no sensor swaps or recalibrations, no stuck sensors. Real plant data has all of these, so this sample cannot test the data-quality checks or the drift handling.
4. **Units unknown.** The source never states them; `sensors.csv` says `unknown` rather than guessing.
5. **Failure time = repair time.** 188 of 193 failure records sit at 06:00 at the same moment as a maintenance record for that component. The real onset is earlier, by an unknown amount.
6. **One plant, one simulator.** All 25 machines come from one generator, so a model that does well here may only have learned that generator.

## Sources considered and not used

| Source | Why not |
|---|---|
| NASA C-MAPSS (already used for the benchmark) | No timestamps (cycles only), no maintenance or error records; turning cycles into dates would invent data |
| AI4I 2020 (UCI) | One row per product made, not a time series per machine; previously rejected in this project |
| NASA IMS bearings | Real data, but 3 run-to-failure tests of 4 bearings each, as 1-second vibration snapshots roughly every 10 minutes, with no machine metadata; not a 25-machine fleet |
