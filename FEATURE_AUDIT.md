# TGA API feature audit

Audit date: 2026-07-10

## Frozen API contract

No endpoint or existing JSON field was removed or renamed.

- `GET /health`
- `POST /jobs`
- `GET /jobs/{job_id}`
- `GET /jobs/{job_id}/results`
- `POST /jobs/{job_id}/cancel`
- TXT request field: `txt_data`

`workbook_version` and `sample_name` are optional additive request fields for guided workbook calls. `guided_fit` adds top-level `pass_history`; all existing candidate fields remain unchanged.

## Feature matrix

| Area | Status | Implementation |
| --- | --- | --- |
| Instrument/calculated/hybrid DTG | Complete | Common candidate diagnostics and source-independent recommendation score |
| Logistic | Complete | Model, auto-configuration, and optimizer |
| Gompertz | Complete | Model, seed family, and optimizer |
| SplitPseudoVoigt | Complete | Positive rate peak integrated to normalized cumulative alpha; left/right widths and `eta` are fitted |
| Carbon/Si mass signs | Complete | Carbon negative; Si contribution is positive oxygen uptake from true fitted Si mass |
| Si stoichiometry | Complete | Default O/Si `1.139`; SiO2 formed is `Si × (1 + ratio)` |
| Calculated DTG | Complete | Central differences with copied interior edge derivatives and nonmonotonic guards |
| Savitzky-Golay | Complete | Validated/adaptive smoothing |
| DDTG shoulders | Complete | Sigma-threshold feature extraction with `0.0001` default hard floor; features carry no chemical identity |
| Isotherms | Complete | Instrument Temperature Rate or calculated `dT/dt` |
| Auto-configuration | Complete | V3 Logistic, calculated/Savitzky-Golay, Gompertz, SplitPseudoVoigt, broad and shifted seeds |
| Guided fitting | Complete | Exactly requested passes unless failure/cancellation; every pass retained and recommended after completion |
| Composition/DTGA reporting | Complete | Carbon, Type I-like/II-like Si, oxygen uptake, formed/native SiO2, closure and quality flags |
| Reporting cautions | Complete | Carbon subtype, Type I/II, and native-SiO2 caveats preserved |

## Real ET212 validation

Input: local `payload_real_tga.json`, sample `ET212 - Pitch Sol 10 % HT - All Columns)`, 550–1000 °C, balanced mode, auto-noise-normalized objective, O/Si `1.139`.

### DTG source comparison

Runtime was approximately 11 seconds for 10,699 analysis rows.

| Source | Weight RMSE | Objective DTG RMSE | Instrument DTG RMSE | Calculated DTG RMSE | Component bound hits | Near-zero components |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Calculated (recommended) | 0.35948 | 0.02522 | 0.02525 | 0.02522 | 1 | 0 |
| Hybrid | 0.35896 | 0.02520 | 0.02523 | 0.02520 | 1 | 0 |
| Instrument | 0.02884 | 0.00508 | 0.00508 | 0.00475 | 4 | 0 |

The instrument SplitPseudoVoigt fit has the lowest residuals but four component-bound hits, so the common diagnostic score recommends the calculated Logistic candidate. All candidates flag incomplete oxidation and a slightly negative/provisional native-SiO2 estimate under the residue assumption.

### Guided fit

Source: calculated DTG, three requested balanced passes. All three passes completed in approximately 11 seconds.

| Pass | Shape selected | Weight RMSE | DTG RMSE | Decision |
| --- | --- | ---: | ---: | --- |
| 1 | Logistic | 0.35948 | 0.02522 | STOP |
| 2 | Logistic | 0.38464 | 0.02585 | REJECT |
| 3 (recommended) | SplitPseudoVoigt | 0.07536 | 0.00989 | STOP |

Pass 2 is retained even though it is worse and rejected. Pass 3 is recommended after completion of the entire requested history. The incomplete-oxidation and native-SiO2 caveats remain attached.

## Repeat validation

For a raw full-signal TXT:

```bash
python scripts/benchmark_pitch_sol.py "/path/to/ET212 - Pitch Sol 10 % HT.txt" \
  --fit-mode balanced \
  --event-start-c 550 \
  --analysis-end-c 1000 \
  --dtg-sources instrument calculated hybrid \
  --json-output pitch-sol-balanced-result.json
```

For the Google Sheets V4.5 bridge, use the recommended source from `dtg_source_comparison` as `settings.dtg_source` in a subsequent `guided_fit` request.
