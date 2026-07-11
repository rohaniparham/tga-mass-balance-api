# Manual GitHub and Render deployment guide

This guide is for a Web-Service-only pilot deployment. You will perform the GitHub and Render actions yourself. No Background Worker is needed, and the supplied `render.yaml` does not create one.

## 1. Prepare the files locally

1. Open Terminal.
2. Go to the repository folder:

   ```bash
   cd "/path/to/tga-mass-balance-api"
   ```

3. Create a Python 3.11 environment and install the packages:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. Run the checks:

   ```bash
   python -m pytest
   ```

5. Confirm that the last line reports all tests passed.

Optional local run:

```bash
cp .env.example .env
```

Open `.env`, replace the example API key, then run:

```bash
uvicorn app.main:app --reload
```

Visit `http://127.0.0.1:8000/health`. Stop the local server with Control-C.

## 2. Upload or push to GitHub

### New repository using Terminal

1. In GitHub, create an empty repository named `tga-mass-balance-api`.
2. Do not add a README, `.gitignore`, or license on GitHub because these files already exist locally.
3. Back in the local project folder, run these exact commands, replacing `YOUR_GITHUB_USERNAME`:

   ```bash
   git init
   git add .
   git commit -m "Prepare TGA mass-balance FastAPI bridge"
   git branch -M main
   git remote add origin https://github.com/YOUR_GITHUB_USERNAME/tga-mass-balance-api.git
   git push -u origin main
   ```

4. Refresh GitHub and verify that `render.yaml`, `README.md`, `DEPLOYMENT_GUIDE.md`, `app/`, `tga/`, and `tests/` appear.
5. Verify that `.env` and `.venv` do **not** appear; `.gitignore` excludes both.

If the repository already exists, use:

```bash
git add .
git commit -m "Prepare TGA mass-balance FastAPI bridge"
git push origin main
```

## 3. Deploy on Render through the website

1. Sign in at [Render Dashboard](https://dashboard.render.com/).
2. Click **New +** and choose **Blueprint**.
3. Connect GitHub if requested and select `tga-mass-balance-api`.
4. Render reads the root `render.yaml`.
5. Confirm that the preview shows exactly one service:
   - type: Web Service
   - name: `tga-mass-balance-api`
   - plan: Free
   - runtime: Python
6. Confirm there is no Background Worker, database, cron job, or paid service.
7. Do not apply yet if `TGA_API_KEY` is still blank; set it in the next step.

If you choose **New Web Service** instead of Blueprint, use these same values manually:

- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Health Check Path: `/health`
- Instance Type: Free

## 4. Set environment variables

In the Render service's **Environment** page, enter:

| Key | Value |
| --- | --- |
| `PYTHON_VERSION` | `3.11.9` |
| `TGA_API_KEY` | a long random secret that you create; do not use `replace_me` |
| `TGA_WORKER_MODE` | `web` |
| `JOB_RESULT_TTL_DAYS` | `14` |
| `MAX_ROWS` | `60000` |

Generate a strong API key locally if helpful:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Store that key securely. The future Google Sheets bridge will need the same value.

`REDIS_URL` is optional. Leave it unset for the simplest pilot. If you later supply a working Redis-compatible URL, the API automatically stores jobs there and applies `JOB_RESULT_TTL_DAYS`. Redis is storage only in this release; it does not create a Celery worker.

Click **Apply** or **Create Web Service**. Watch the logs until Render reports that the service is live. Your URL will resemble:

```text
https://tga-mass-balance-api.onrender.com
```

## 5. Test `/health`

Replace `YOUR_RENDER_URL` with the exact URL shown by Render:

```bash
curl -sS "https://YOUR_RENDER_URL/health"
```

Expected shape:

```json
{
  "status": "ok",
  "service": "tga-mass-balance-api",
  "worker_mode": "web",
  "storage": "memory"
}
```

The health endpoint is public. A free service may need time to wake before responding.

## 6. Submit a smoke-test job

Set temporary Terminal variables. These last only for the current Terminal window:

```bash
export TGA_URL="https://YOUR_RENDER_URL"
export TGA_KEY="YOUR_TGA_API_KEY"
```

Create a small request file named `smoke-request.json`:

```json
{
  "job_type": "dtg_source_comparison",
  "filename": "render-smoke.txt",
  "txt_data": "Sample Name: Render smoke\nSample Mass: 4.384836 mg\n[step]\nTime\tTemperature\tHeat Flow\tWeight\nmin\t°C\tW/g\t%\n0\t25\t0\t100\n1\t75\t0\t99\n2\t125\t0\t97\n3\t175\t0\t94\n4\t225\t0\t90\n5\t275\t0\t86\n6\t325\t0\t82\n7\t375\t0\t80\n8\t425\t0\t80\n9\t475\t0\t80\n10\t525\t0\t81\n11\t575\t0\t83\n12\t625\t0\t85\n13\t675\t0\t87\n14\t725\t0\t88\n15\t775\t0\t88.2\n16\t825\t0\t88.3",
  "settings": {
    "fit_mode": "fast",
    "random_seed": 42
  }
}
```

Submit it:

```bash
curl -sS -X POST "$TGA_URL/jobs" \
  -H "Authorization: Bearer $TGA_KEY" \
  -H "Content-Type: application/json" \
  --data-binary @smoke-request.json
```

Expected response:

```json
{"job_id":"COPY_THIS_VALUE","status":"queued"}
```

Copy the returned job ID and set it:

```bash
export JOB_ID="COPY_THIS_VALUE"
```

Check status until it says `complete`:

```bash
curl -sS "$TGA_URL/jobs/$JOB_ID" \
  -H "Authorization: Bearer $TGA_KEY"
```

Fetch the results:

```bash
curl -sS "$TGA_URL/jobs/$JOB_ID/results" \
  -H "Authorization: Bearer $TGA_KEY" \
  -o result.json
```

Open `result.json`. Its shape will resemble this shortened example:

```json
{
  "job_id": "abc123",
  "status": "complete",
  "sample": {
    "sample_name": "Render smoke",
    "sample_mass_mg": 4.384836,
    "run_date": null,
    "procedure": null
  },
  "settings_used": {
    "fit_mode": "fast",
    "worker_mode": "web",
    "dtg_source_modes_evaluated": ["calculated"]
  },
  "available_signals": {
    "temperature_c": true,
    "weight_pct": true,
    "dtg_instrument_pct_per_c": false
  },
  "recommended_candidate_id": "calculated-1234abcd",
  "comparison_table": [
    {
      "candidate_id": "calculated-1234abcd",
      "source_mode": "calculated",
      "objective": 123.4,
      "weight_rmse": 0.25,
      "dtg_rmse_objective": 0.003,
      "total_carbon_removed_wt_pct": 20.0,
      "total_si_oxidized_wt_pct": 10.0,
      "decision": "recommended"
    }
  ],
  "candidates": [
    {
      "candidate_id": "calculated-1234abcd",
      "source_mode": "calculated",
      "model_params": [],
      "composition": {
        "carbon_removed_wt_pct": 20.0,
        "si_type_i_wt_pct": 6.0,
        "si_type_ii_wt_pct": 4.0,
        "total_si_wt_pct": 10.0,
        "oxygen_uptake_wt_pct": 11.39,
        "sio2_formed_from_si_wt_pct": 21.39,
        "estimated_initial_native_sio2_wt_pct": 66.91,
        "composition_closure_error_wt_pct": -3.09
      },
      "dtga_classification": {
        "type_i_like": true,
        "type_ii_like": true,
        "classification_confidence": "moderate",
        "notes": []
      },
      "quality_flags": {
        "oxidation_complete": false,
        "final_mass_plateau": true,
        "high_temp_component_truncated": true,
        "blank_corrected": false
      },
      "plot_data": {
        "temperature_c": [],
        "weight_observed": [],
        "weight_model": [],
        "dtg_instrument": [],
        "dtg_calculated": [],
        "dtg_model": [],
        "residual_weight": [],
        "residual_dtg": []
      },
      "warnings": []
    }
  ],
  "warnings": []
}
```

The numbers above illustrate field meanings only; actual optimization results will differ.

Optional cancellation command:

```bash
curl -sS -X POST "$TGA_URL/jobs/$JOB_ID/cancel" \
  -H "Authorization: Bearer $TGA_KEY"
```

## 7. Record information for the future Google Sheets V4.5 bridge patch

Save these items somewhere secure:

1. Render base URL, for example `https://tga-mass-balance-api.onrender.com`
2. the `TGA_API_KEY` secret
3. a successful job ID
4. the full successful `result.json`
5. the exact source TXT file used
6. the deployed Git commit identifier, shown by:

   ```bash
   git rev-parse HEAD
   ```

Do not paste the API key into a public GitHub issue, commit, README, or result file. The later Sheets/Apps Script bridge should store and send the secret securely.

## Pilot limitations to expect

- An in-memory job can vanish if the free Web Service sleeps, restarts, or redeploys.
- A running optimization can be interrupted by a service restart or free-tier lifecycle event.
- The web process both serves HTTP and computes fits; very large jobs can reduce responsiveness.
- Cancellation is cooperative and may not take effect during an individual SciPy call.
- `guided_fit` is implemented for multi-pass fitting; `single_fit` remains a placeholder.
- Scientific classifications and native SiO2 values require review and should not be treated as direct phase measurements.
- For larger production scale, move job execution to a durable queue and paid worker architecture.
