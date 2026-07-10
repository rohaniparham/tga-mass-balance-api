"""Run and compare fits against each available DTG source."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .autoconfig import autoconfigure
from .optimizer import optimize_candidate
from .parser import ParsedTGA
from .signals import calculate_ddtg, calculated_dtg, detect_isothermal_rows, smooth_signal


def _serializable_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in settings.items() if isinstance(value, (str, int, float, bool, type(None)))}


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
    smooth = smooth_signal(
        raw_calc.values,
        int(settings.get("savgol_window", 11)),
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

    config = autoconfigure(temperature_fit, calc_dtg, instrument_fit, ddtg, settings)
    modes = ["calculated"]
    if instrument_fit is not None and np.isfinite(instrument_fit).sum() >= 8:
        modes = ["instrument", "calculated", "hybrid"]
    candidates: list[dict[str, Any]] = []
    warnings = list(dict.fromkeys(parsed.warnings + isotherm_warnings + raw_calc.warnings + smooth.warnings + ddtg_warnings + config["notes"]))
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
        instrument_error = candidate["instrument_dtg_rmse"]
        return (
            candidate["weight_rmse"]
            + candidate["calculated_dtg_rmse"]
            + (0.0 if instrument_error is None else instrument_error)
            + 0.05 * candidate["diagnostics"]["bound_hits"]
        )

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
        "dtg_source_modes_evaluated": modes,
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
