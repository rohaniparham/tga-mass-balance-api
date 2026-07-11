# tga-mass-balance-api

FastAPI computation backend for a future Google Sheets TGA/TGA-DTG mass-balance deconvolution workflow. The API accepts TA Instruments TRIOS TXT content, processes the signals, runs nonlinear candidate fits, and returns JSON that a spreadsheet can later use for reporting and plots.

This repository contains the Python API only. It does not modify Google Sheets or Apps Script and does not include a spreadsheet-side optimizer.

## Current deployment architecture

The supported default is a single Render Web Service:

- `TGA_WORKER_MODE=web` (also the code default)
- a bounded `ThreadPoolExecutor` performs jobs inside the web process
- in-memory job storage when `REDIS_URL` is absent
- Redis-compatible job storage when `REDIS_URL` is set
- no Celery process and no paid Background Worker required

Web mode is appropriate for testing and pilot use. On a free Render Web Service, in-memory jobs and results can disappear whenever the service sleeps, restarts, is redeployed, or moves to another process. Long optimization jobs can also be interrupted. An external queue plus a paid worker is a better future architecture for large or production workloads.

## API

`GET /health` is deliberately public and returns only liveness, worker mode, and storage mode. Every `/jobs` endpoint requires:

```text
Authorization: Bearer <TGA_API_KEY>
```

Authentication behavior:

- missing header: `401`
- malformed bearer header: `401`
- wrong token: `403`
- missing server-side `TGA_API_KEY`: `500` with a configuration error

Endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Public liveness check |
| `POST` | `/jobs` | Validate and queue a job; returns `202` immediately |
| `GET` | `/jobs/{job_id}` | Read `queued`, `running`, `complete`, `failed`, or `cancelled` |
| `GET` | `/jobs/{job_id}/results` | Fetch completed result; returns `409` before completion |
| `POST` | `/jobs/{job_id}/cancel` | Request cancellation |

Implemented job types are `dtg_source_comparison` and `guided_fit`. `single_fit` remains a reserved placeholder and ends in a clear `failed` job state.

### Job request

```json
{
  "job_type": "dtg_source_comparison",
  "filename": "sample.txt",
  "txt_data": "Sample Name: Demo\n[step]\nTime\tTemperature\tHeat Flow\tWeight\nmin\t°C\tW/g\t%\n0\t25\t0\t100\n...",
  "settings": {
    "fit_mode": "fast",
    "objective_mode": "auto_noise_normalized",
    "savgol_window": 11,
    "savgol_polynomial_order": 3,
    "exclude_isothermal": true,
    "random_seed": 42
  }
}
```

Fit modes are `fast`, `balanced` (default), and `thorough`. Objective modes are `manual`, `auto_noise_normalized` (default), and `hybrid`.

- `fast`: one source-matched initialization, small global search, local refinement; intended for smoke tests
- `balanced`: three initialization paths per DTG source, stronger global search, bounded least-squares refinement; recommended for Render pilot results
- `thorough`: up to five initialization paths and a substantially larger search; intended for occasional or offline validation

`event_start_c`, `analysis_end_c`, and `dtg_sources` are honored before feature detection and optimization. The default calculated-DTG smoothing window is temperature-resolution-aware in balanced/thorough mode.

### Guided multi-pass fitting

`guided_fit` accepts the same `txt_data` request and result candidate schema. Set one `dtg_source` and `requested_passes`; every requested pass is run unless the optimizer fails or the job is cancelled. Secondary passes rerun auto-configuration with shifted/alternate-shape seeds, retain both better and worse candidates, and add top-level `pass_history`.

```json
{
  "job_type": "guided_fit",
  "workbook_version": "v4.5",
  "sample_name": "ET212 - Pitch Sol 10 % HT",
  "txt_data": "...",
  "settings": {
    "event_start_c": 550,
    "analysis_end_c": 1000,
    "dtg_source": "calculated",
    "requested_passes": 3,
    "fit_mode": "balanced",
    "objective_mode": "auto_noise_normalized",
    "o_si_ratio": 1.139
  }
}
```

A `STOP`, `REVIEW`, or `REJECT` decision is recorded for each pass but never causes early stopping by itself. Recommendation occurs after the requested pass history is complete.

## TRIOS parser

The parser finds a `[step]`/`[Step 1]` table, detects its header and optional units row, and supports both minimal four-column exports and full-signal exports. It extracts filename, sample name, sample mass, run date, and procedure when present.

Canonical outputs are:

- `time_min`, `temperature_c`, `weight_pct`, `weight_mg`, `weight_change_pct`
- `dtg_instrument_pct_per_c`, `heat_flow_w_g`, `temperature_rate_c_min`, `step_time_min`
- `sample_flow_ml_min`, `balance_flow_ml_min`, `setpoint_c`, `temperature_difference_c`

Unrecognized numeric diagnostic channels remain available under `raw_columns`. Missing optional channels are `None` and produce warnings. Time, temperature, and Weight % are required for fitting. If instrument Deriv. Weight has `%/min` units, it is converted to `%/°C` using the heating rate on usable ramp rows.

## Signal processing and model

- calculated DTG uses central differences of Weight % versus temperature, with edge values copied from their nearest interior result
- duplicate/nonmonotonic temperature neighborhoods are guarded and warned about
- Savitzky-Golay settings are validated and adjusted when needed
- DDTG is calculated from smoothed DTG, its robust sigma has a default `0.0001` hard floor, and significant extrema are retained only as candidate shoulder features
- isotherms use instrument Temperature Rate when available, otherwise calculated `dT/dt`; the default flag threshold is `|rate| < 0.25 °C/min`
- carbon components contribute negative cumulative mass change
- fitted Si amount is true initial Si mass; oxygen uptake is `dm_Si × 1.139`, and formed SiO2 is `dm_Si × (1 + 1.139)`
- Logistic, Gompertz, and normalized cumulative SplitPseudoVoigt shapes are available to both the model and optimizer; SplitPseudoVoigt independently fits left/right widths and mixing factor `eta`

Set optional `component_shape` to `Logistic`, `Gompertz`, or `SplitPseudoVoigt` to force a requested family for calculated-DTG seeds. Instrument data always retains a V3-compatible Logistic seed as an additional initialization path.

The optimizer uses source-specific calculated-DTG, instrument/V3-compatible, broad-peak, Gompertz, SplitPseudoVoigt, and shifted-hybrid seeds. It applies SciPy differential evolution followed by bounded nonlinear least-squares refinement. Baseline offset and total baseline drift have tight independent bounds so they cannot freely absorb chemistry. Instrument, calculated, and hybrid DTG candidates are fitted when requested and available; calculated DTG alone is used otherwise. Candidate selection uses the same benchmark-scaled weight, available-DTG, bound, and composition-plausibility diagnostics for every source rather than comparing source-specific objective values.

The literature-inspired output includes two candidate carbon-loss components and low-/high-temperature Si oxidation components. These are reported as Type I-like and Type II-like DTGA patterns. DDTG shoulders are candidate features only. Carbon subcomponents are intentionally not called amorphous or graphitic without independent validation.

The native SiO2 estimate assumes the final residue is initial/native SiO2 plus SiO2 formed from fitted oxidized Si. The API reports that assumption, composition closure error, and an incomplete-oxidation warning where appropriate.

## Local development

Python 3.11 is the deployment target.

```bash
cd tga-mass-balance-api
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and replace the sample API key, then run:

```bash
uvicorn app.main:app --reload
```

Run the test suite:

```bash
python -m pytest
```

### Pitch Sol benchmark

The real full-signal TXT is intentionally not committed. Run the benchmark locally with:

```bash
python scripts/benchmark_pitch_sol.py "/path/to/ET212 - Pitch Sol 10 % HT.txt" \
  --fit-mode balanced \
  --event-start-c 550 \
  --analysis-end-c 1000 \
  --dtg-sources instrument calculated hybrid \
  --json-output pitch-sol-balanced-result.json
```

Add `--assert-targets` if the command should return a nonzero status unless at least one candidate achieves Weight RMSE ≤ 1.0, common DTG RMSE ≤ 0.05, fewer than two component-bound hits, and no near-zero component. The reported pre-tuning production values are preserved in `benchmarks/pitch_sol_reported_before.json` for comparison.

## Environment variables

| Variable | Required | Default | Meaning |
| --- | --- | --- | --- |
| `TGA_API_KEY` | Yes | none | Bearer token for job endpoints |
| `TGA_WORKER_MODE` | No | `web` | Must be `web` in this release |
| `JOB_RESULT_TTL_DAYS` | No | `14` | Redis key retention; no effect on process-memory lifetime |
| `MAX_ROWS` | No | `60000` | Maximum uploaded TXT data rows |
| `TGA_WEB_THREADS` | No | `2` | In-process optimization threads |
| `REDIS_URL` | No | none | Enables Redis-compatible storage when present |

`PYTHON_VERSION=3.11.9` is set by `render.yaml` for Render.

## Repository map

```text
app/       FastAPI, authentication, job lifecycle, and storage
tga/       parser, signals, model, objective, optimization, comparison, results
tests/     parser, signal, model, comparison, and web-mode API tests
render.yaml        one free Render Web Service only
DEPLOYMENT_GUIDE.md manual GitHub and Render Dashboard walkthrough
```

## Result payload

The completed payload includes sample metadata, exact settings used, signal availability, the recommended candidate, the full comparison table, all candidate summaries, scientific classifications and caveats, quality flags, warnings, and downsampled plot arrays. See `DEPLOYMENT_GUIDE.md` for a representative JSON shape and manual smoke-test commands.

## Known limitations

- process-memory storage is ephemeral and is not shared between multiple web processes
- cancellation is cooperative; SciPy cannot interrupt every individual optimizer call instantly
- free-service sleep/restart can interrupt running work
- there is no file upload endpoint; the caller sends TXT content as a JSON string
- `single_fit` is still a placeholder; `dtg_source_comparison` and `guided_fit` are implemented
- native SiO2 and Type I-like/Type II-like values are model-based estimates, not direct phase identification
- blank correction is not implemented (`blank_corrected` is always `false`)
- the four-component seed is deliberately constrained and may not describe every material or thermal program
