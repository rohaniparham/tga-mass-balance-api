"""Run and compare fits against each available DTG source."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .autoconfig import autoconfigure
from .optimizer import optimize_candidate
from .parser import ParsedTGA
from .signals import calculate_ddtg, calculated_dtg, detect_isothermal_rows, smooth_signal


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def _serializable_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return {key: _json_safe(value) for key, value in settings.items()}


def run_dtg_source_comparison(
    parsed: ParsedTGA,
    settings: dict[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    settings = dict(settings or {})
    time = np.asarray(parsed.signals["time_min"], dtype=float)
    temperature = np.asarray(parsed.signals["temperature_c"], dtype=float)
    weight = np.asarray(parsed.signals["weight_pct"], dtype=float)
    rate_input = parsed.signals.get("temperature_rate_c_min")
    isotherm, heating_rate, isotherm_warnings = detect_isothermal_rows(
        time,
        temperature,
        None if rate_input is None else np.asarray(rate_input, dtype=float),
        float(settings.get("isotherm_threshold_c_min", 0.25)),
    )
    finite = np.isfinite(time) & np.isfinite(temperature) & np.isfinite(weight)
    event_start = settings.get("event_start_c")
    analysis_end = settings.get("analysis_end_c")
    if event_start is not None:
        finite &= temperature >= float(event_start)
    if analysis_end is not None:
        finite &= temperature <= float(analysis_end)
    if event_start is not None and analysis_end is not None and float(event_start) >= float(analysis_end):
        raise ValueError("event_start_c must be lower than analysis_end_c.")
    if bool(settings.get("exclude_isothermal", True)):
        finite &= ~isotherm
    indices = np.flatnonzero(finite)
    if len(indices) < 8:
        raise ValueError("Fewer than eight usable non-isothermal rows remain for fitting.")
    # Keep strictly increasing temperatures; this also removes duplicate ramp rows.
    kept = [int(indices[0])]
    for index in indices[1:]:
        if temperature[index] > temperature[kept[-1]]:
            kept.append(int(index))
    indices = np.asarray(kept, dtype=int)
    if len(indices) < 8:
        raise ValueError("Temperature data are not sufficiently monotonic for fitting.")
    temperature_fit = temperature[indices]
    weight_fit = weight[indices]

    raw_calc = calculated_dtg(temperature_fit, weight_fit)
    fit_mode = str(settings.get("fit_mode", "balanced"))
    requested_window = settings.get("savgol_window")
    if requested_window is None:
        if fit_mode == "fast":
            requested_window = 11
        else:
            step_c = float(np.nanmedian(np.diff(temperature_fit)))
            target_width_c = float(settings.get("savgol_window_c", 15.0 if fit_mode == "balanced" else 25.0))
            requested_window = max(5, min(151, int(round(target_width_c / max(step_c, 1e-9)))))
    smooth = smooth_signal(
        raw_calc.values,
        int(requested_window),
        int(settings.get("savgol_polynomial_order", 3)),
    )
    calc_dtg = smooth.values
    ddtg, ddtg_sigma, ddtg_warnings = calculate_ddtg(
        temperature_fit,
        calc_dtg,
        float(settings.get("ddtg_sigma_floor", 0.0001)),
    )
    instrument = parsed.signals.get("dtg_instrument_pct_per_c")
    instrument_fit = None if instrument is None else np.asarray(instrument, dtype=float)[indices]
    if instrument_fit is not None:
        unit = (parsed.units.get("dtg_instrument_pct_per_c") or "").lower().replace("°", "")
        if "/min" in unit and "/c" not in unit:
            rate = heating_rate[indices]
            valid_rate = np.abs(rate) >= float(settings.get("isotherm_threshold_c_min", 0.25))
            converted = np.full_like(instrument_fit, np.nan)
            converted[valid_rate] = instrument_fit[valid_rate] / rate[valid_rate]
            instrument_fit = converted

    autoconfig_settings = {**settings, "_ddtg_sigma": ddtg_sigma}
    config = autoconfigure(temperature_fit, calc_dtg, instrument_fit, ddtg, autoconfig_settings)
    instrument_available = instrument_fit is not None and np.isfinite(instrument_fit).sum() >= 8
    available_modes = ["calculated"] if not instrument_available else ["instrument", "calculated", "hybrid"]
    requested_modes = settings.get("dtg_sources", available_modes)
    if not isinstance(requested_modes, (list, tuple)):
        requested_modes = [requested_modes]
    modes = [str(mode) for mode in requested_modes if str(mode) in available_modes]
    preprocessing_warnings: list[str] = []
    unavailable = [str(mode) for mode in requested_modes if str(mode) not in available_modes]
    if unavailable:
        preprocessing_warnings.append("Unavailable or unsupported DTG source mode(s) skipped: " + ", ".join(unavailable))
    if not modes:
        modes = ["calculated"]
        preprocessing_warnings.append("No requested DTG source was available; calculated DTG was used.")
    candidates: list[dict[str, Any]] = []
    warnings = list(
        dict.fromkeys(
            parsed.warnings
            + isotherm_warnings
            + raw_calc.warnings
            + smooth.warnings
            + ddtg_warnings
            + preprocessing_warnings
            + config["notes"]
        )
    )
    for mode in modes:
        if cancel_check and cancel_check():
            raise RuntimeError("Job cancelled.")
        candidates.append(
            optimize_candidate(
                temperature_fit,
                weight_fit,
                calc_dtg,
                instrument_fit,
                mode,
                config,
                settings,
                cancel_check,
            )
        )

    def common_score(candidate: dict[str, Any]) -> float:
        """Compare every source against the same physical diagnostics.

        Source-specific objective magnitudes are deliberately not used because
        their noise normalizations differ.  Weight and the available DTG
        diagnostics are scaled to the stated benchmark targets.
        """
        dtg_errors = [candidate["calculated_dtg_rmse"]]
        if candidate["instrument_dtg_rmse"] is not None:
            dtg_errors.append(candidate["instrument_dtg_rmse"])
        diagnostics = candidate["diagnostics"]
        composition = candidate["composition"]
        native_sio2 = composition.get("estimated_initial_native_sio2_wt_pct")
        closure = composition.get("composition_closure_error_wt_pct")
        composition_score = 0.0
        if native_sio2 is not None and float(native_sio2) < 0.0:
            composition_score += abs(float(native_sio2)) / 2.0
        if closure is not None and abs(float(closure)) > 5.0:
            composition_score += (abs(float(closure)) - 5.0) / 5.0
        return (
            candidate["weight_rmse"] / float(settings.get("comparison_weight_target_rmse", 1.0))
            + float(np.mean(dtg_errors)) / float(settings.get("comparison_dtg_target_rmse", 0.05))
            + float(settings.get("comparison_component_bound_penalty", 0.35))
            * diagnostics.get("component_bound_hits", diagnostics["bound_hits"])
            + 0.35 * diagnostics["near_zero_components"]
            + 0.05 * diagnostics.get("baseline_bound_hits", 0)
            + composition_score
        )

    for candidate in candidates:
        candidate["results_summary"]["comparison_score"] = common_score(candidate)
    candidates.sort(key=common_score)
    recommended_id = candidates[0]["candidate_id"]
    comparison_table: list[dict[str, Any]] = []
    for rank, candidate in enumerate(candidates):
        composition = candidate["composition"]
        diagnostic = candidate["diagnostics"]
        recommended = rank == 0
        comparison_table.append(
            {
                "candidate_id": candidate["candidate_id"],
                "source_mode": candidate["source_mode"],
                "objective": candidate["objective"],
                "weight_rmse": candidate["weight_rmse"],
                "dtg_rmse_objective": candidate["dtg_rmse_objective"],
                "instrument_dtg_rmse": candidate["instrument_dtg_rmse"],
                "calculated_dtg_rmse": candidate["calculated_dtg_rmse"],
                "active_component_count": diagnostic["active_component_count"],
                "bound_hits": diagnostic["bound_hits"],
                "near_zero_components": diagnostic["near_zero_components"],
                "total_carbon_removed_wt_pct": composition["carbon_removed_wt_pct"],
                "si_type_i_wt_pct": composition["si_type_i_wt_pct"],
                "si_type_ii_wt_pct": composition["si_type_ii_wt_pct"],
                "total_si_oxidized_wt_pct": composition["total_si_wt_pct"],
                "oxygen_uptake_wt_pct": composition["oxygen_uptake_wt_pct"],
                "sio2_formed_wt_pct": composition["sio2_formed_from_si_wt_pct"],
                "estimated_initial_native_sio2_wt_pct": composition["estimated_initial_native_sio2_wt_pct"],
                "composition_closure_error_wt_pct": composition["composition_closure_error_wt_pct"],
                "baseline_offset": candidate["baseline_offset"],
                "baseline_slope": candidate["baseline_slope"],
                "final_mass_mismatch": candidate["final_mass_mismatch"],
                "decision": "recommended" if recommended else "alternative",
                "recommended_action": "Review plots and quality flags before reporting composition." if recommended else "Use for sensitivity comparison.",
                "warnings": candidate["warnings"],
            }
        )
    settings_used = {
        **_serializable_settings(settings),
        "savgol_window": smooth.settings["window"],
        "savgol_polynomial_order": smooth.settings["polynomial_order"],
        "ddtg_sigma": ddtg_sigma,
        "ddtg_shoulder_feature_count": len(config.get("ddtg_shoulder_features", [])),
        "dtg_source_modes_evaluated": modes,
        "analysis_row_count": len(temperature_fit),
        "analysis_temperature_start_c": float(temperature_fit[0]),
        "analysis_temperature_end_c": float(temperature_fit[-1]),
        "worker_mode": "web",
    }
    return {
        "sample": {
            "sample_name": parsed.metadata.get("sample_name"),
            "sample_mass_mg": parsed.metadata.get("sample_mass_mg"),
            "run_date": parsed.metadata.get("run_date"),
            "procedure": parsed.metadata.get("procedure"),
        },
        "settings_used": settings_used,
        "available_signals": parsed.available_signals(),
        "recommended_candidate_id": recommended_id,
        "comparison_table": comparison_table,
        "candidates": candidates,
        "warnings": warnings,
    }
