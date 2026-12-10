# Predictor API contract v1 (amended, with 25 test scenarios)

This is the single spec for both sides:
- the **Predictor service** (this repo, `mpredict/api.py`) implements it;
- the **PdM Console** (Floot app) calls it, and its built-in mock server should return exactly these shapes.

If the predictor changes a shape, change this file first, then both sides. `docs/openapi.json` is
generated from the code and has every field; this file is the human-readable version.

## Changes from the console's draft

The console's draft is kept where the predictor could follow it (base path, Bearer auth, error
envelope, Issue rows, hours, alert ids, config shape). These parts were changed or added, as agreed:

| # | Change | Why |
|---|---|---|
| 1 | **Two keys**: `PREDICTOR_OPERATOR_KEY` and `PREDICTOR_ADMIN_KEY`, both sent as `Bearer`. The operator key gets `403 forbidden` on admin endpoints. | Roles are enforced by the API, not only by the console's UI. |
| 2 | **Added endpoints**: `POST /models/train`, `GET /jobs/{id}`, `POST /models/{id}/reject`, `POST /machines/{id}/log`, `PUT /registry/machines/{id}`, `POST /upload/package`. | The admin flow (train, review, reject) and logging a failure the model missed need them. |
| 3 | **Shadow run**: model status `shadow` added. Promoting a candidate while another model is in production starts a 14-day shadow run; a second promote finishes it (`end_shadow_early: true` with a reason to finish now). | A new model is compared against production before it replaces it. |
| 4 | **Hours, but no P10/P90 yet**: `rul_hours` is filled when one reading is a time (hours, minutes...). `rul_p10_hours` / `rul_p90_hours` are always `null`. With cycle data, hours are `null`; use `rul_steps` and `warning_window_steps`. | The model gives a point estimate only. An interval needs extra modelling work, not yet done. |
| 5 | **Explain never returns 503**: when the AI is off, down, or its text fails the number/case-id checks, it returns `200` with a fixed-template text, `fallback_used: true` and the reason in `error`. | An operator always gets an explanation built from the facts. |
| 6 | **Missed failures can be logged**: `POST /machines/{id}/log` records a failure on a machine with no open alert, as an alert with `missed_by_model: true`. | Misses are the most important records for retraining. |
| 7 | **Open-source AI**: `ai_provider.name` can be `openai_compatible` with a `base_url` (Ollama, vLLM, LM Studio, OpenRouter, Groq...). | Any provider, including self-hosted models. |
| 8 | **A fifth drift state** `anomaly_only`: two or more sensors drift; failure risk is withheld (`risk: null`), anomaly score only. | Otherwise the risk would be computed from several bad inputs. |
| 9 | `risk` can be `null` (anomaly-only mode). Extra fields are added to several shapes (marked *added* below). | The console should ignore fields it does not use. |
| 10 | Promote and rollback need a body `{by, reason}`. | Every model change is recorded with who and why. |
| 11 | New error codes: `403 forbidden`, `409 not_set_up`, `409 shadow_running`, `409 shadow_failed`, `409 invalid_state`, `409 training_running`. | States the draft did not cover. |
| 12 | Gate keys: `no_leakage`, `recall`, `false_alarm_rate`, `lead_time`, `type_regression`, `shadow_run`, `admin_signoff`. `calibration_ece` and `no_quarantined_inputs` are not computed, so they are not sent. `shadow_agreement` is `shadow_run` (pass = misses no confirmed failure that production caught). `passed` can be `null` (pending or not measurable). | Only gates the predictor really checks are reported. |

## 1. Conventions

| Rule | Value |
|---|---|
| Base URL | secret `PREDICTOR_URL`, e.g. `https://predictor.example.com/v1` |
| Auth | header `Authorization: Bearer <key>` on every call except `GET /health`. Operator pages use `PREDICTOR_OPERATOR_KEY`; admin pages use `PREDICTOR_ADMIN_KEY`. |
| Format | JSON in and out, except `POST /upload` (multipart CSV) and `POST /upload/package` (multipart zip) |
| Time | ISO-8601 UTC strings, e.g. `2026-12-08T21:14:00Z`. `null` when the data has no timestamps (cycle data, the NASA demo). |
| Risk | probability of failure inside the warning window, `0.0`–`1.0`; `null` in anomaly-only mode |
| Client timeout | the console gives up after **15 s**; over **3 s** it shows "slow" |
| Callers | only the console's server. The predictor sends no CORS headers. |

### Error envelope (every non-2xx response)

```json
{ "error": { "code": "validation_failed", "message": "3 problems in the file; nothing was saved.", "details": [] } }
```

| HTTP | `code` | Meaning |
|---|---|---|
| 401 | `unauthorized` | missing or wrong API key |
| 403 | `forbidden` | operator key on an admin endpoint *(added)* |
| 404 | `not_found` | unknown machine, alert, model, job or path |
| 409 | `already_logged`, `gates_failed`, `no_previous`, `shadow_running`, `shadow_failed`, `invalid_state`, `not_set_up`, `training_running` | action not allowed in the current state |
| 413 | `file_too_large` | CSV over 20 MB, zip over 100 MB |
| 422 | `validation_failed` | bad input; `details` lists the problems as `Issue[]` |
| 503 | `unavailable` | the server's keys are not configured (fails closed) |

## 2. Shared types

```ts
type DriftState = {
  state: "normal" | "quarantined_sensor" | "unverified" | "anomaly_only" | "shadow";
  sensors: string[];        // sensors the state applies to ([] for normal and shadow)
  note: string | null;      // e.g. "bearing_temp_c out of line with the other sensors since 2026-01-05T16:00:00Z; excluded from scoring."
  since: string | null;
  since_step: number | null;                 // added
};
// normal             – inputs look like training data; prediction is trusted
// quarantined_sensor – one sensor drifted and is EXCLUDED from scoring (a model without it is used)
// unverified         – a logged change (e.g. sensor replaced) is being re-baselined over 30 readings; low confidence
// anomaly_only       – (added) two or more sensors drifted; risk is null, anomaly score only
// shadow             – the machine's type was not in the training data; scored and logged, never alerts
// The first time a sensor is quarantined, the model without it is built in the background (1–2 min
// on the test data). Until then risk is null, no alert is raised, and the note says so.

type MachineSummary = {
  id: string; name: string; site: string; equipment_type: string;
  risk: number | null;
  risk_trend: "up" | "flat" | "down";        // vs 24 h ago (24 readings for cycle data), ±0.05
  rul_hours: number | null;                  // null = fewer than 15 readings, no failure model, or cycle data
  rul_p10_hours: null; rul_p90_hours: null;  // always null for now
  rul_steps: number | null;                  // added: remaining life in readings
  anomaly_percentile: number;                // added: 0–100
  drift: DriftState;
  open_alerts: number;
  last_reading_at: string | null;
  last_step: number;                         // added
  model_version: string;                     // e.g. "m0003"; "demo-fd001" for the demo
};

type Alert = {
  id: string;                                // "A-12"
  machine_id: string; machine_name: string;
  title: string;
  severity: "critical" | "warning";          // critical when risk ≥ 0.8; anomaly-only alerts are warnings
  raised_at: string;
  raised_step: number | null;                // added
  risk_at_raise: number | null;
  anomaly_percentile_at_raise: number | null; // added
  model_version: string | null;              // added
  missed_by_model: boolean;                  // added: logged on a machine that had no alert
  status: "open" | "failure_confirmed" | "fault_found" | "false_alarm";
  top_signals: { sensor: string; change: string }[];   // e.g. { sensor: "vibration_mm_s", change: "+212% vs own baseline (+25.9 sd)" }
  log: { outcome: Alert["status"]; note: string; operator: string; logged_at: string;
         failure_mode: string | null; action_taken: string | null } | null;
};

type Issue = {                       // upload / config validation problem
  row: number | null;                // 1-based data row; null = whole file / header
  column: string | null;
  code: "empty_file" | "missing_column" | "bad_timestamp" | "not_numeric"
      | "unknown_machine" | "duplicate_row" | "out_of_range" | "invalid_value";
  message: string;
  value: string | null;
  file: string | null;               // added: which file, for package uploads
};
```

## 3. Endpoints

Operator key: `GET /health` (no key), machines, alerts, registry events. Admin key: everything.

### `GET /health` (no key)
`200 { "status": "ok" | "degraded", "version": "1.1.0", "model_version": "m0003" | null, "time": "...", "source": "site" | "demo-cmapss" | "not_set_up" }`
`degraded` = not set up yet.

### `POST /upload` (admin)
`multipart/form-data`, field `file` (CSV, ≤ 20 MB). Query `purpose=readings` (default) or `training`.
Required columns: the ones in `config.data_spec` (machine, time and sensor columns; for training also the failure column).
- `200 { "job_id": "up-…", "purpose", "rows_received", "rows_accepted", "machines_updated": ["M-0142", …], "sensors", "failures_in_file" (training), "warnings": Issue[], "next_step" }`
  Rows with an empty sensor value are skipped and counted in a warning.
- `422 validation_failed`, `details: Issue[]` (first 200) → **nothing ingested**. Checked: missing columns, bad timestamps, non-numeric values, failure column not 0/1, duplicate machine+time, and (readings only) machines not in the training data or the registry.
- `413 file_too_large` · `409 not_set_up` (no `data_spec` yet)

### `POST /upload/package` (admin) *(added)*
Zip of an [upload format v1](upload_format.md) package, ≤ 100 MB. Query `purpose=training` (default) or `readings`.
Same result as `/upload` plus `machine_types_registered`, `sensor_descriptions_set`, `past_cases_imported`, `data_origin`, `not_used`. Validation problems come back as `Issue[]` with `file`.

### `GET /machines`
`200 { "as_of", "warning_window_hours": number | null, "warning_window_steps", "source", "model_version", "prediction_mode": "failure prediction" | "anomaly only", "mode_reason", "machines": MachineSummary[] }` (sorted by risk, highest first).
`409 not_set_up` before the first model is in production (unless the demo is on).

### `GET /machines/{id}`
`200 MachineSummary & { sensors: Sensor[], alerts: Alert[], risk_history: { t, step, risk }[], drivers, inspection_log, change_events }`
```ts
type Sensor = { key: string; label: string; unit: string; limit_high: number | null; limit_low: number | null;
                quarantined: boolean; points: { t: string | null; step: number; v: number | null }[] };
// points: the last 72 h of readings (72 readings for cycle data). Label, unit and limits come from config.equipment.
// risk_history: last 200 readings; in anomaly-only mode it carries anomaly_percentile / 100.
```
`404 not_found`

### `POST /machines/{id}/log` *(added)*
Same body as `POST /alerts/{id}/log`. Logs the machine's open alert if it has one; otherwise records a
new alert with `missed_by_model: true` and logs it. `200 Alert` · `404` · `422`

### `GET /alerts?status=open|all`
`200 { "alerts": Alert[] }`, newest first. Default `status=all`. An alert opens when a machine's latest reading alerts, and stays open until logged.

### `POST /alerts/{id}/log`
Body `{ "outcome": "failure_confirmed" | "fault_found" | "false_alarm", "note": string (1–2000 chars), "operator": string, "failure_mode": string, "action_taken": string }`.
`failure_mode` is required unless `false_alarm`. A confirmed failure or fault becomes a past case the AI can cite (`CASE-n`).
- `200 Alert` (updated) · `404` · `409 already_logged` (message names who logged it; `details` holds the existing log) · `422 validation_failed`

### `POST /alerts/{id}/explain`
Body optional: `{ "notes": string }` (operator's notes to include).
- `200 { "alert_id", "text", "fallback_used", "provider", "model", "prompt_version", "generated_at", "latency_ms", "error", "unsupported_numbers", "unsupported_case_ids", "facts" }`
- `404`. Never `503`: see change 5. Show `error` (e.g. "AI provider unavailable") next to the template text, with Retry.

### `GET /config` (admin)
```json
{ "site_name": "Plant A",
  "warning_window_hours": 48, "warning_window_steps": 48,
  "sample_interval": 1, "sample_unit": "hours", "equipment_type": "centrifugal_pump", "min_failures": 10,
  "data_spec": { "machine_col": "pump_id", "time_col": "timestamp", "sensor_cols": ["vibration_mm_s"], "failed_col": "failed" },
  "equipment": [ { "type": "centrifugal_pump",
                   "sensors": [ { "key": "vibration_mm_s", "label": "Vibration", "unit": "mm/s", "limit_high": 7.1, "limit_low": null } ] } ],
  "ai_provider": { "name": "anthropic", "model": "claude-opus-5-5", "base_url": null, "prompt_version": "v1",
                   "api_key_set": true, "api_key_source": "secrets file", "api_key_updated_at": "..." },
  "prompt_versions": ["v1", "v2"], "retrain_needed": false, "retrain_reason": null }
```
The provider key is **never** returned, only `api_key_set`, where it is stored, and when it changed.

### `PUT /config` (admin)
Partial body; any of `site_name`, `warning_window_hours` (1–720) **or** `warning_window_steps`, `sample_interval`, `sample_unit` (`seconds|minutes|hours|days|cycles`), `equipment_type`, `min_failures`, `data_spec`, `equipment`,
`ai_provider: { name?: "anthropic"|"openai"|"gemini"|"openai_compatible"|"none", model?, base_url?, prompt_version?, api_key? }` (`api_key: null` or `""` removes it).
`200` same shape as `GET /config` · `422 validation_failed` with an Issue whose `column` is the field (e.g. `warning_window_hours`, code `invalid_value`).
Changing the window needs a retrain: until then `retrain_needed` is true and risk is withheld.
`warning_window_hours` with cycle data is a 422 (use `warning_window_steps`).

### `POST /registry/events` (operator)
Body `{ "kind": "sensor_replaced" | "recalibration" | "firmware_update" | "new_machine" | "maintenance" | "config_change" | "process_change" | "other", "machine_id": string | null, "sensor": string | null, "occurred_at": string, "step"?: number, "note": string, "actor": string }`
(`machine_id: null` = every machine, `sensor: null` = every sensor; give `occurred_at`, or `step` for cycle data.)
`201 { "id": "ev-311", "kind", "machine_id", "sensor", "occurred_at", "step", "note", "actor", "recorded_at", "effect" }` · `422`
Effect: `sensor_replaced`, `recalibration`, `firmware_update` and `new_machine` put that machine's drift into `unverified` for that sensor while a new baseline is learned (30 readings). A change logged after the latest reading applies to the latest reading at once. The other kinds are recorded only.

### `GET /registry/events?machine_id=` (operator)
`200 { "events": RegistryEvent[] }`, newest first.

### `PUT /registry/machines/{id}` (admin) *(added)*
Body `{ "machine_type": string }`. Machines whose type was not in a model's training data are scored in `shadow`.

### `GET /models` (admin)
```ts
{ production: string | null; previous: string | null; shadow: string | null;   // shadow: added
  retrain_suggested: string[];                                                 // added
  models: { id: string; status: "production" | "candidate" | "shadow" | "retired" | "failed";
            status_detail: string; trained_at: string; data_window: string; by: string;
            gates: { key: string; label: string; threshold: string; value: string; passed: boolean | null; state: string }[];
            metrics: object; champion_metrics: object | null; warning: string | null; shadow_until: string | null;
            promotable: boolean; next_step: string }[];
  history: { at, action, model, by, reason }[] }
```

### `POST /models/train` (admin) *(added)*
Body `{ "by": string }` → `202 Job` (`{ job_id: "tr-…", status: "queued"|"running"|"done"|"failed", started_at, finished_at, model, result, error }`). Poll `GET /jobs/{id}`. `409 training_running` if one is already running.

### `GET /jobs/{id}` (admin) *(added)*
`200 Job` · `404` (jobs are kept in memory and lost on restart).

### `POST /models/{id}/promote` (admin)
Body `{ "by": string, "reason": string, "end_shadow_early"?: boolean, "override_failed_gates"?: boolean }`
`200 { "production", "previous", "shadow", "model": Model }`
- candidate, nothing in production → production.
- candidate, a model in production → `shadow` (production unchanged). Promote again after 14 days, or now with `end_shadow_early`.
- `404` · `409 gates_failed` (the predictor re-checks gates itself; `details` lists the failed gates) · `409 shadow_running` · `409 shadow_failed` · `409 invalid_state`
- `override_failed_gates` works only when no model is in production yet.

### `POST /models/{id}/reject` (admin) *(added)*
Body `{ "by", "reason" }` → `200 Model` · `404` · `409 invalid_state`

### `POST /models/rollback` (admin)
Body `{ "by", "reason" }` → `200 { "production": "m0001", "previous": null }` · `409 no_previous`

## 4. The 25 scenarios

`tests/test_console_scenarios.py` runs all 25 against the real API with synthetic pumps (hourly readings). Ids differ from the draft (`P-002`, `A-1`, `m0002`): the predictor makes its own ids.

| # | Scenario | Call | Predictor returns | Console must show |
|---|---|---|---|---|
| 1 | Healthy machine | `GET /machines` | risk low, drift normal | In "Healthy" lane, hollow Normal badge |
| 2 | Bearing wear, act now | `GET /machines/{id}` | risk ≥ 0.8, `rul_hours` set, **P10/P90 null**, trend up, open alert | Top of "Act now", signal colour, RUL in hours; no interval shown |
| 3 | Quarantined sensor | `GET /machines/{id}` | drift `quarantined_sensor`, sensors `["bearing_temp_c"]`, that sensor `quarantined=true`. Just after it is first quarantined: `risk: null` and the note says risk is withheld | Solid red badge; chart dashed and hatched, "excluded from scoring" |
| 4 | Unverified after sensor swap | `GET /machines/{id}` | drift `unverified`, note "new or changed sensor, no baseline yet…" | Dashed amber badge; "low confidence" note |
| 5 | Shadow mode | `GET /machines/{id}` | drift `shadow` | Dotted blue badge; "not used for alerting" note |
| 6 | RUL unknown | `GET /machines/{id}` (8 readings) | `rul_hours: null` | "—" with "not enough data", never 0 |
| 7 | Unknown machine | `GET /machines/M-9999` | 404 `not_found` | "Machine not found" panel |
| 8 | Explain alert | `POST /alerts/{id}/explain` | 200 text, provider, model, latency, `fallback_used: false` | Explanation with provider and latency, "explanation, not a prediction" |
| 9 | AI provider down | `POST /alerts/{id}/explain` | **200**, template text, `fallback_used: true`, `error` set | Template text with "AI unavailable: showing the standard explanation" and Retry |
| 10 | Log fault found | `POST /alerts/{id}/log` fault_found | 200 Alert status fault_found | Status updates, form becomes read-only log |
| 11 | Log false alarm | `POST /alerts/{id}/log` false_alarm | 200 | Status "false alarm" |
| 12 | Log twice | `POST /alerts/{id}/log` again | 409 `already_logged` | "Already logged by …", no duplicate |
| 13 | Valid CSV | `POST /upload` | 200, rows accepted, machines updated, job id | Success panel |
| 14 | Missing column | `POST /upload` without `timestamp` | 422, row null, `missing_column` | Error table, "0 rows ingested" |
| 15 | Bad rows | `POST /upload` with `n/a`, unknown machine, bad date | 422 with 3 row issues | One table row per issue |
| 16 | File too large | `POST /upload` > 20 MB | 413 `file_too_large` | "File is over 20 MB" |
| 17 | Read config | `GET /config` | `api_key_set: true`, no key | "Key set · changed …", no key text |
| 18 | Update config + key | `PUT /config` window 48, new api_key | 200, `api_key_set: true`, new timestamp | Saved toast; key field cleared |
| 19 | Invalid config | `PUT /config` window 0 | 422, Issue `invalid_value` on `warning_window_hours` | Field-level error |
| 20 | Log registry event | `POST /registry/events` sensor_replaced | 201 event; the machine shows `unverified` | Event at top of registry |
| 21 | Promote passing model | `POST /models/{id}/promote`, then again with `end_shadow_early` | first: 200 `shadow`; second: 200 production new, previous old | Confirm dialog, "shadow run" state, then production |
| 22 | Promote blocked | forced promote of a model with a failed gate | 409 `gates_failed`, failed gates in `details` | Button disabled with failing gates named |
| 23 | Roll back | `POST /models/rollback` | 200 production = previous | Confirm dialog, previous back in production |
| 24 | Predictor down or bad key | any call | 401 `unauthorized` (down/timeout is console-side) | "API down" / "API key rejected" panel with Retry. **No sample data in live mode.** |
| 25 | Predictor slow | any call | 200 within 15 s | "Slow" status, skeletons, request completes |
