"""Global-plus-local nonlinear optimization for candidate TGA fits."""

from __future__ import annotations

import copy
import uuid
from typing import Any, Callable

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .model import DEFAULT_O_SI_RATIO, mass_delta_model, model_dtg
from .objective import constraint_penalty, evaluate_objective
from .results import composition_summary, downsample_arrays, dtga_classification


FIT_MODES = {
    "fast": {"maxiter": 5, "popsize": 4, "local_maxiter": 35},
    "balanced": {"maxiter": 12, "popsize": 6, "local_maxiter": 80},
    "thorough": {"maxiter": 30, "popsize": 9, "local_maxiter": 180},
}


def _pack_bounds(temperature: np.ndarray, carbon_count: int, silicon_count: int) -> list[tuple[float, float]]:
    t_min, t_max = float(temperature[0]), float(temperature[-1])
    span = max(t_max - t_min, 1.0)
    bounds = [(-5.0, 5.0), (-0.02, 0.02)]
    for _ in range(carbon_count + silicon_count):
        bounds.extend([(0.0, 60.0), (t_min, t_max), (max(span / 500.0, 0.5), max(span / 3.0, 2.0))])
    return bounds


def _unpack(
    vector: np.ndarray,
    carbon_seed: list[dict[str, Any]],
    silicon_seed: list[dict[str, Any]],
) -> tuple[float, float, list[dict[str, Any]], list[dict[str, Any]]]:
    baseline_offset, baseline_slope = float(vector[0]), float(vector[1])
    cursor = 2
    carbon = copy.deepcopy(carbon_seed)
    silicon = copy.deepcopy(silicon_seed)
    for component in carbon:
        component["dm_wt_pct"] = float(vector[cursor])
        component["center_c"] = float(vector[cursor + 1])
        component["width_c"] = float(vector[cursor + 2])
        cursor += 3
    for component in silicon:
        component["dm_si_wt_pct"] = float(vector[cursor])
        component["center_c"] = float(vector[cursor + 1])
        component["width_c"] = float(vector[cursor + 2])
        cursor += 3
    carbon.sort(key=lambda item: item["center_c"])
    silicon.sort(key=lambda item: item["center_c"])
    return baseline_offset, baseline_slope, carbon, silicon


def _seed_vector(carbon: list[dict[str, Any]], silicon: list[dict[str, Any]]) -> np.ndarray:
    values = [0.0, 0.0]
    for component in carbon:
        values.extend([component["dm_wt_pct"], component["center_c"], component["width_c"]])
    for component in silicon:
        values.extend([component["dm_si_wt_pct"], component["center_c"], component["width_c"]])
    return np.asarray(values, dtype=float)


def optimize_candidate(
    temperature_c: np.ndarray,
    weight_pct: np.ndarray,
    calculated_dtg: np.ndarray,
    instrument_dtg: np.ndarray | None,
    source_mode: str,
    config: dict[str, Any],
    settings: dict[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    settings = settings or {}
    temperature = np.asarray(temperature_c, dtype=float)
    weight = np.asarray(weight_pct, dtype=float)
    observed_delta = weight - weight[0]
    carbon_seed = config["carbon_components"]
    silicon_seed = config["silicon_components"]
    bounds = _pack_bounds(temperature, len(carbon_seed), len(silicon_seed))
    o_si_ratio = float(settings.get("o_si_ratio", DEFAULT_O_SI_RATIO))
    objective_mode = settings.get("objective_mode", "auto_noise_normalized")

    def score(vector: np.ndarray) -> float:
        if cancel_check and cancel_check():
            return 1e50
        offset, slope, carbon, silicon = _unpack(vector, carbon_seed, silicon_seed)
        delta, _ = mass_delta_model(temperature, offset, slope, carbon, silicon, o_si_ratio)
        dtg = model_dtg(temperature, delta)
        penalty = constraint_penalty(carbon, silicon)
        return evaluate_objective(
            observed_delta,
            delta,
            dtg,
            calculated_dtg,
            instrument_dtg,
            source_mode,
            objective_mode=objective_mode,
            weight_scale=float(settings.get("weight_scale", 1.0)),
            dtg_scale=float(settings.get("dtg_scale", 1.0)),
            penalties=penalty,
            weight_sigma_floor_pct=float(settings.get("weight_sigma_floor_pct", 0.0001)),
            dtg_sigma_floor_pct_per_c=float(settings.get("dtg_sigma_floor_pct_per_c", 0.0005)),
        ).objective

    mode_name = str(settings.get("fit_mode", "balanced"))
    mode = FIT_MODES.get(mode_name, FIT_MODES["balanced"])
    seed = int(settings.get("random_seed", 42))
    global_result = differential_evolution(
        score,
        bounds,
        maxiter=mode["maxiter"],
        popsize=mode["popsize"],
        seed=seed,
        polish=False,
        updating="immediate",
        workers=1,
        x0=np.clip(_seed_vector(carbon_seed, silicon_seed), [b[0] for b in bounds], [b[1] for b in bounds]),
    )
    local = minimize(
        score,
        global_result.x,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": mode["local_maxiter"], "ftol": 1e-10},
    )
    best = local.x if local.fun <= global_result.fun else global_result.x
    offset, slope, carbon, silicon = _unpack(best, carbon_seed, silicon_seed)
    model_delta, details = mass_delta_model(temperature, offset, slope, carbon, silicon, o_si_ratio)
    dtg_fit = model_dtg(temperature, model_delta)
    penalty = constraint_penalty(carbon, silicon)
    evaluation = evaluate_objective(
        observed_delta,
        model_delta,
        dtg_fit,
        calculated_dtg,
        instrument_dtg,
        source_mode,
        objective_mode=objective_mode,
        weight_scale=float(settings.get("weight_scale", 1.0)),
        dtg_scale=float(settings.get("dtg_scale", 1.0)),
        penalties=penalty,
    )
    final_weight = float(weight[-1])
    composition = composition_summary(carbon, silicon, final_weight, o_si_ratio, float(settings.get("si_type_split_c", 650.0)))
    end_slice = slice(max(0, len(temperature) - max(5, len(temperature) // 20)), len(temperature))
    final_plateau = bool(abs(float(np.nanmean(dtg_fit[end_slice]))) < float(settings.get("plateau_dtg_threshold", 0.002)))
    high_temp_truncated = bool(silicon and any(detail["alpha"][-1] < 0.95 for detail in details if detail["kind"] == "silicon"))
    oxidation_complete = bool(final_plateau and not high_temp_truncated)
    warnings: list[str] = []
    if not oxidation_complete:
        warnings.append("Incomplete oxidation warning: the run ends before the fitted oxidation appears complete.")
    if composition["estimated_initial_native_sio2_wt_pct"] is not None:
        warnings.append("Initial/native SiO2 is a mass-balance estimate assuming final residue is native SiO2 plus SiO2 formed from fitted oxidized Si.")
    bound_hits = sum(
        abs(value - low) <= 1e-5 * max(1.0, abs(low)) or abs(value - high) <= 1e-5 * max(1.0, abs(high))
        for value, (low, high) in zip(best, bounds)
    )
    near_zero = sum(float(c.get("dm_wt_pct", c.get("dm_si_wt_pct", 0.0))) < 0.05 for c in carbon + silicon)
    parameter_table = [
        {"name": "baseline_offset", "value": offset, "unit": "wt_pct"},
        {"name": "baseline_slope", "value": slope, "unit": "wt_pct_per_c"},
    ]
    for component in carbon + silicon:
        amount_key = "dm_wt_pct" if component["kind"] == "carbon" else "dm_si_wt_pct"
        parameter_table.append(
            {
                "name": component["name"],
                "kind": component["kind"],
                "shape": component["shape"],
                "amount_wt_pct": component[amount_key],
                "center_c": component["center_c"],
                "width_c": component["width_c"],
                "confidence": component.get("confidence", "low"),
                "reason": component.get("reason", ""),
            }
        )
    return {
        "candidate_id": f"{source_mode}-{uuid.uuid4().hex[:8]}",
        "source_mode": source_mode,
        "objective": evaluation.objective,
        "weight_rmse": evaluation.weight_rmse,
        "dtg_rmse_objective": evaluation.dtg_rmse_objective,
        "instrument_dtg_rmse": evaluation.instrument_dtg_rmse,
        "calculated_dtg_rmse": evaluation.calculated_dtg_rmse,
        "model_params": parameter_table,
        "results_summary": {
            "mean_weight_sse": evaluation.mean_weight_sse,
            "mean_dtg_sse": evaluation.mean_dtg_sse,
            "final_mass_mismatch": evaluation.final_mass_mismatch,
            "constraint_penalties": evaluation.constraint_penalties,
            "sigma_weight": evaluation.sigma_weight,
            "sigma_dtg": evaluation.sigma_dtg,
        },
        "composition": composition,
        "dtga_classification": dtga_classification(composition),
        "quality_flags": {
            "oxidation_complete": oxidation_complete,
            "final_mass_plateau": final_plateau,
            "high_temp_component_truncated": high_temp_truncated,
            "blank_corrected": False,
        },
        "diagnostics": {
            "active_component_count": len(carbon) + len(silicon) - near_zero,
            "bound_hits": int(bound_hits),
            "near_zero_components": int(near_zero),
            "global_success": bool(global_result.success),
            "local_success": bool(local.success),
        },
        "baseline_offset": offset,
        "baseline_slope": slope,
        "final_mass_mismatch": evaluation.final_mass_mismatch,
        "plot_data": downsample_arrays(
            max_points=int(settings.get("plot_max_points", 1200)),
            temperature_c=temperature,
            weight_observed=weight,
            weight_model=weight[0] + model_delta,
            dtg_instrument=instrument_dtg,
            dtg_calculated=calculated_dtg,
            dtg_model=dtg_fit,
            residual_weight=model_delta - observed_delta,
            residual_dtg=dtg_fit - (calculated_dtg if source_mode == "calculated" else (instrument_dtg if source_mode == "instrument" else 0.5 * (calculated_dtg + instrument_dtg))),
        ),
        "warnings": warnings,
    }
