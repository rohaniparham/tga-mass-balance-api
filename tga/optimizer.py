"""Multi-start global-plus-local nonlinear optimization for TGA fits."""

from __future__ import annotations

import copy
import uuid
from typing import Any, Callable

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from .model import DEFAULT_O_SI_RATIO, mass_delta_model, model_dtg
from .objective import constraint_penalty, evaluate_objective, objective_dtg, robust_sigma
from .results import composition_summary, downsample_arrays, dtga_classification


FIT_MODES = {
    # Fast remains intentionally small for API smoke tests.
    "fast": {"maxiter": 7, "popsize": 4, "local_nfev": 80, "seed_count": 1, "max_points": 500},
    # Balanced evaluates multiple independent feature-based starts and is the
    # recommended Render pilot setting for scientific results.
    "balanced": {"maxiter": 22, "popsize": 6, "local_nfev": 240, "seed_count": 3, "max_points": 1400},
    # Thorough is intended for occasional/offline use and may take minutes.
    "thorough": {"maxiter": 55, "popsize": 9, "local_nfev": 650, "seed_count": 5, "max_points": 3000},
}


def _pack_bounds(
    temperature: np.ndarray,
    carbon_seed: list[dict[str, Any]],
    silicon_seed: list[dict[str, Any]],
    settings: dict[str, Any],
) -> list[tuple[float, float]]:
    t_min, t_max = float(temperature[0]), float(temperature[-1])
    span = max(t_max - t_min, 1.0)
    offset_bound = max(0.05, float(settings.get("baseline_offset_bound_pct", 0.75)))
    max_drift = max(0.05, float(settings.get("baseline_max_drift_pct", 0.75)))
    slope_bound = max_drift / span
    amount_upper = max(10.0, float(settings.get("component_amount_upper_wt_pct", 100.0)))
    width_min = max(float(settings.get("component_width_min_c", 1.0)), span / 1000.0)
    width_max = min(float(settings.get("component_width_max_c", span / 3.0)), span / 2.0)
    bounds = [(-offset_bound, offset_bound), (-slope_bound, slope_bound)]
    def add_component_bounds(component: dict[str, Any], center_bounds: tuple[float, float]) -> None:
        bounds.extend([(0.0, amount_upper), (t_min, t_max)])
        bounds[-1] = center_bounds
        if _is_split_pseudo_voigt(component):
            width_bound = (width_min, max(width_min * 1.01, width_max))
            bounds.extend([width_bound, width_bound, (0.0, 1.0)])
        else:
            bounds.append((width_min, max(width_min * 1.01, width_max)))

    for component in carbon_seed:
        add_component_bounds(component, (t_min, t_max))
    type_split = float(settings.get("si_type_split_c", 650.0))
    for component in silicon_seed:
        name = str(component.get("name", "")).lower()
        center_bounds = (t_min, t_max)
        if t_min < type_split < t_max:
            if "type_i_like" in name and "type_ii_like" not in name:
                center_bounds = (t_min, type_split)
            elif "type_ii_like" in name:
                center_bounds = (type_split, t_max)
        add_component_bounds(component, center_bounds)
    return bounds


def _is_split_pseudo_voigt(component: dict[str, Any]) -> bool:
    shape = str(component.get("shape", "Logistic")).lower().replace("_", "").replace("-", "")
    return shape in {"splitpseudovoigt", "pseudovoigt"}


def _unpack(
    vector: np.ndarray,
    carbon_seed: list[dict[str, Any]],
    silicon_seed: list[dict[str, Any]],
) -> tuple[float, float, list[dict[str, Any]], list[dict[str, Any]]]:
    baseline_offset, baseline_slope = float(vector[0]), float(vector[1])
    cursor = 2
    carbon = copy.deepcopy(carbon_seed)
    silicon = copy.deepcopy(silicon_seed)
    for components, amount_key in ((carbon, "dm_wt_pct"), (silicon, "dm_si_wt_pct")):
        for component in components:
            component[amount_key] = float(vector[cursor])
            component["center_c"] = float(vector[cursor + 1])
            if _is_split_pseudo_voigt(component):
                component["width_left_c"] = float(vector[cursor + 2])
                component["width_right_c"] = float(vector[cursor + 3])
                component["eta"] = float(vector[cursor + 4])
                component["width_c"] = 0.5 * (
                    component["width_left_c"] + component["width_right_c"]
                )
                cursor += 5
            else:
                component["width_c"] = float(vector[cursor + 2])
                cursor += 3
    carbon.sort(key=lambda item: item["center_c"])
    silicon.sort(key=lambda item: item["center_c"])
    return baseline_offset, baseline_slope, carbon, silicon


def _seed_vector(carbon: list[dict[str, Any]], silicon: list[dict[str, Any]]) -> np.ndarray:
    values = [0.0, 0.0]
    for components, amount_key in ((carbon, "dm_wt_pct"), (silicon, "dm_si_wt_pct")):
        for component in components:
            values.extend([component[amount_key], component["center_c"]])
            if _is_split_pseudo_voigt(component):
                values.extend(
                    [
                        component.get("width_left_c", component.get("width_c", 20.0)),
                        component.get("width_right_c", component.get("width_c", 20.0)),
                        component.get("eta", 0.5),
                    ]
                )
            else:
                values.append(component["width_c"])
    return np.asarray(values, dtype=float)


def _ordered_seeds(config: dict[str, Any], source_mode: str, count: int) -> list[dict[str, Any]]:
    seeds = list(config.get("seed_configs") or [config])
    priorities = {
        "instrument": {"instrument": 0, "hybrid": 1, "calculated": 2},
        "calculated": {"calculated": 0, "hybrid": 1, "instrument": 2},
        "hybrid": {"hybrid": 0, "calculated": 1, "instrument": 2},
    }[source_mode]
    # Python's stable sort preserves the deliberate primary-before-broad order
    # within each source family.
    seeds.sort(key=lambda item: priorities.get(str(item.get("seed_origin")), 3))
    return seeds[: min(count, len(seeds))]


def _optimization_indices(length: int, max_points: int) -> np.ndarray:
    if length <= max_points:
        return np.arange(length, dtype=int)
    return np.unique(np.linspace(0, length - 1, max_points, dtype=int))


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
    settings = dict(settings or {})
    temperature = np.asarray(temperature_c, dtype=float)
    weight = np.asarray(weight_pct, dtype=float)
    calculated = np.asarray(calculated_dtg, dtype=float)
    instrument = None if instrument_dtg is None else np.asarray(instrument_dtg, dtype=float)
    observed_delta = weight - weight[0]
    mode_name = str(settings.get("fit_mode", "balanced"))
    mode = FIT_MODES.get(mode_name, FIT_MODES["balanced"])
    o_si_ratio = float(settings.get("o_si_ratio", DEFAULT_O_SI_RATIO))
    objective_mode = str(settings.get("objective_mode", "auto_noise_normalized"))
    optimizer_max_points = int(settings.get("optimizer_max_points", mode["max_points"]))
    opt_indices = _optimization_indices(len(temperature), optimizer_max_points)
    t_opt = temperature[opt_indices]
    w_opt = weight[opt_indices]
    observed_opt = w_opt - w_opt[0]
    calc_opt = calculated[opt_indices]
    inst_opt = None if instrument is None else instrument[opt_indices]
    source_opt = objective_dtg(source_mode, inst_opt, calc_opt)
    final_observed_weight = float(weight[-1])
    baseline_count = max(5, min(len(observed_opt) // 6, len(observed_opt)))
    sigma_weight = robust_sigma(np.diff(observed_opt[:baseline_count]), float(settings.get("weight_sigma_floor_pct", 0.0001)))
    sigma_dtg = robust_sigma(source_opt[:baseline_count], float(settings.get("dtg_sigma_floor_pct_per_c", 0.0005)))
    anchor_sigma = max(sigma_weight, float(settings.get("baseline_anchor_sigma_floor_pct", 0.02)))
    anchor_weight = max(0.0, float(settings.get("baseline_anchor_weight", 2.0)))
    seed_configs = _ordered_seeds(config, source_mode, int(mode["seed_count"]))
    base_random_seed = int(settings.get("random_seed", 42))
    trial_results: list[dict[str, Any]] = []

    for trial_index, seed_config in enumerate(seed_configs):
        if cancel_check and cancel_check():
            raise RuntimeError("Job cancelled.")
        carbon_seed = seed_config["carbon_components"]
        silicon_seed = seed_config["silicon_components"]
        bounds = _pack_bounds(temperature, carbon_seed, silicon_seed, settings)
        lower = np.asarray([item[0] for item in bounds], dtype=float)
        upper = np.asarray([item[1] for item in bounds], dtype=float)
        x0 = np.clip(_seed_vector(carbon_seed, silicon_seed), lower, upper)

        def model_for(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
            offset, slope, carbon, silicon = _unpack(vector, carbon_seed, silicon_seed)
            delta, _ = mass_delta_model(t_opt, offset, slope, carbon, silicon, o_si_ratio)
            return delta, model_dtg(t_opt, delta), carbon, silicon

        def scientific_penalty(carbon: list[dict[str, Any]], silicon: list[dict[str, Any]]) -> float:
            carbon_total = sum(float(component.get("dm_wt_pct", 0.0)) for component in carbon)
            silicon_total = sum(float(component.get("dm_si_wt_pct", 0.0)) for component in silicon)
            native_sio2 = final_observed_weight - silicon_total * (1.0 + o_si_ratio)
            native_tolerance = float(settings.get("native_sio2_tolerance_wt_pct", 0.25))
            total_tolerance = float(settings.get("composition_total_tolerance_wt_pct", 0.5))
            negative_native = max(0.0, -native_sio2 - native_tolerance)
            initial_overfill = max(0.0, carbon_total + silicon_total - 100.0 - total_tolerance)
            weight_factor = float(settings.get("composition_plausibility_penalty", 100.0))
            return weight_factor * (negative_native**2 + initial_overfill**2)

        def total_penalty(delta: np.ndarray, carbon: list[dict[str, Any]], silicon: list[dict[str, Any]]) -> float:
            chemistry = constraint_penalty(carbon, silicon)
            anchor = anchor_weight * (float(delta[0]) / anchor_sigma) ** 2
            return chemistry + scientific_penalty(carbon, silicon) + anchor

        def score(vector: np.ndarray) -> float:
            if cancel_check and cancel_check():
                return 1e50
            delta, dtg, carbon, silicon = model_for(vector)
            penalty = total_penalty(delta, carbon, silicon)
            return evaluate_objective(
                observed_opt,
                delta,
                dtg,
                calc_opt,
                inst_opt,
                source_mode,
                objective_mode=objective_mode,
                weight_scale=float(settings.get("weight_scale", 1.0)),
                dtg_scale=float(settings.get("dtg_scale", 1.0)),
                penalties=penalty,
                weight_sigma_floor_pct=float(settings.get("weight_sigma_floor_pct", 0.0001)),
                dtg_sigma_floor_pct_per_c=float(settings.get("dtg_sigma_floor_pct_per_c", 0.0005)),
            ).objective

        def residual_vector(vector: np.ndarray) -> np.ndarray:
            delta, dtg, carbon, silicon = model_for(vector)
            weight_mask = np.isfinite(observed_opt) & np.isfinite(delta)
            dtg_mask = np.isfinite(source_opt) & np.isfinite(dtg)
            weight_residual = delta[weight_mask] - observed_opt[weight_mask]
            dtg_residual = dtg[dtg_mask] - source_opt[dtg_mask]
            if objective_mode == "manual":
                weight_part = np.sqrt(float(settings.get("weight_scale", 1.0))) * weight_residual
                dtg_part = np.sqrt(float(settings.get("dtg_scale", 1.0))) * dtg_residual
            else:
                weight_part = weight_residual / sigma_weight
                dtg_part = dtg_residual / sigma_dtg
                if objective_mode == "hybrid":
                    weight_part *= np.sqrt(0.5)
                    dtg_part *= np.sqrt(0.5)
            # Equalize the influence of weight and DTG regardless of row count.
            weight_part = weight_part / np.sqrt(max(1, len(weight_part)))
            dtg_part = dtg_part / np.sqrt(max(1, len(dtg_part)))
            penalty = total_penalty(delta, carbon, silicon)
            return np.concatenate((weight_part, dtg_part, [np.sqrt(max(penalty, 0.0))]))

        global_result = differential_evolution(
            score,
            bounds,
            maxiter=int(mode["maxiter"]),
            popsize=int(mode["popsize"]),
            seed=base_random_seed + trial_index * 104729,
            polish=False,
            updating="immediate",
            workers=1,
            x0=x0,
            tol=0.002 if mode_name == "thorough" else 0.01,
        )
        local_result = least_squares(
            residual_vector,
            global_result.x,
            bounds=(lower, upper),
            method="trf",
            max_nfev=int(mode["local_nfev"]),
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            x_scale="jac",
        )
        global_score = score(global_result.x)
        local_score = score(local_result.x)
        best_vector = local_result.x if local_score <= global_score else global_result.x
        trial_results.append(
            {
                "seed_name": str(seed_config.get("seed_name", f"seed_{trial_index + 1}")),
                "seed_origin": str(seed_config.get("seed_origin", "unknown")),
                "vector": best_vector,
                "score": min(global_score, local_score),
                "global_success": bool(global_result.success),
                "local_success": bool(local_result.success),
                "local_nfev": int(local_result.nfev),
                "bounds": bounds,
                "carbon_seed": carbon_seed,
                "silicon_seed": silicon_seed,
            }
        )

    best_trial = min(trial_results, key=lambda item: item["score"])
    best = np.asarray(best_trial["vector"], dtype=float)
    bounds = best_trial["bounds"]
    offset, slope, carbon, silicon = _unpack(best, best_trial["carbon_seed"], best_trial["silicon_seed"])
    model_delta, details = mass_delta_model(temperature, offset, slope, carbon, silicon, o_si_ratio)
    dtg_fit = model_dtg(temperature, model_delta)
    carbon_total = sum(float(component.get("dm_wt_pct", 0.0)) for component in carbon)
    silicon_total = sum(float(component.get("dm_si_wt_pct", 0.0)) for component in silicon)
    native_sio2 = final_observed_weight - silicon_total * (1.0 + o_si_ratio)
    negative_native = max(
        0.0,
        -native_sio2 - float(settings.get("native_sio2_tolerance_wt_pct", 0.25)),
    )
    initial_overfill = max(
        0.0,
        carbon_total
        + silicon_total
        - 100.0
        - float(settings.get("composition_total_tolerance_wt_pct", 0.5)),
    )
    full_penalty = (
        constraint_penalty(carbon, silicon)
        + float(settings.get("composition_plausibility_penalty", 100.0))
        * (negative_native**2 + initial_overfill**2)
        + anchor_weight * (float(model_delta[0]) / anchor_sigma) ** 2
    )
    evaluation = evaluate_objective(
        observed_delta,
        model_delta,
        dtg_fit,
        calculated,
        instrument,
        source_mode,
        objective_mode=objective_mode,
        weight_scale=float(settings.get("weight_scale", 1.0)),
        dtg_scale=float(settings.get("dtg_scale", 1.0)),
        penalties=full_penalty,
        weight_sigma_floor_pct=float(settings.get("weight_sigma_floor_pct", 0.0001)),
        dtg_sigma_floor_pct_per_c=float(settings.get("dtg_sigma_floor_pct_per_c", 0.0005)),
    )
    composition = composition_summary(
        carbon,
        silicon,
        float(weight[-1]),
        o_si_ratio,
        float(settings.get("si_type_split_c", 650.0)),
    )
    end_slice = slice(max(0, len(temperature) - max(5, len(temperature) // 20)), len(temperature))
    final_plateau = bool(abs(float(np.nanmean(dtg_fit[end_slice]))) < float(settings.get("plateau_dtg_threshold", 0.002)))
    high_temp_truncated = bool(
        silicon and any(detail["alpha"][-1] < 0.95 for detail in details if detail["kind"] == "silicon")
    )
    oxidation_complete = bool(final_plateau and not high_temp_truncated)
    hit_flags = [
        abs(value - low) <= 1e-4 * max(1.0, abs(low)) or abs(value - high) <= 1e-4 * max(1.0, abs(high))
        for value, (low, high) in zip(best, bounds)
    ]
    baseline_bound_hits = sum(hit_flags[:2])
    component_bound_hits = sum(hit_flags[2:])
    bound_hits = baseline_bound_hits + component_bound_hits
    near_zero = sum(float(c.get("dm_wt_pct", c.get("dm_si_wt_pct", 0.0))) < 0.05 for c in carbon + silicon)
    warnings: list[str] = []
    if not oxidation_complete:
        warnings.append("Incomplete oxidation warning: the run ends before the fitted oxidation appears complete.")
    if component_bound_hits >= 2:
        warnings.append("Multiple component parameters reached optimization bounds; review this candidate before reporting composition.")
    if near_zero:
        warnings.append("One or more fitted components are near zero; the four-component interpretation may be over-parameterized.")
    if (
        composition["estimated_initial_native_sio2_wt_pct"] is not None
        and float(composition["estimated_initial_native_sio2_wt_pct"]) < 0.0
    ):
        warnings.append(
            "Estimated initial/native SiO2 is negative; this candidate is not physically closed under the stated residue assumption."
        )
    if composition["estimated_initial_native_sio2_wt_pct"] is not None:
        warnings.append(
            "Initial/native SiO2 is a mass-balance estimate assuming final residue is native SiO2 plus SiO2 formed from fitted oxidized Si."
        )
    parameter_table = [
        {"name": "baseline_offset", "value": offset, "unit": "wt_pct"},
        {"name": "baseline_slope", "value": slope, "unit": "wt_pct_per_c"},
    ]
    for component in carbon + silicon:
        amount_key = "dm_wt_pct" if component["kind"] == "carbon" else "dm_si_wt_pct"
        parameter = {
                "name": component["name"],
                "kind": component["kind"],
                "shape": component["shape"],
                "amount_wt_pct": component[amount_key],
                "center_c": component["center_c"],
                "width_c": component["width_c"],
                "confidence": component.get("confidence", "low"),
                "reason": component.get("reason", ""),
            }
        if _is_split_pseudo_voigt(component):
            parameter.update(
                {
                    "width_left_c": component["width_left_c"],
                    "width_right_c": component["width_right_c"],
                    "eta": component["eta"],
                }
            )
        parameter_table.append(parameter)
    target_full = objective_dtg(source_mode, instrument, calculated)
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
            "component_bound_hits": int(component_bound_hits),
            "baseline_bound_hits": int(baseline_bound_hits),
            "near_zero_components": int(near_zero),
            "global_success": bool(best_trial["global_success"]),
            "local_success": bool(best_trial["local_success"]),
            "selected_seed": best_trial["seed_name"],
            "initialization_count": len(trial_results),
            "optimizer_point_count": len(opt_indices),
            "ddtg_shoulder_features": config.get("ddtg_shoulder_features", []),
            "seed_trials": [
                {
                    "seed_name": trial["seed_name"],
                    "seed_origin": trial["seed_origin"],
                    "objective": float(trial["score"]),
                    "global_success": trial["global_success"],
                    "local_success": trial["local_success"],
                    "local_nfev": trial["local_nfev"],
                }
                for trial in trial_results
            ],
        },
        "baseline_offset": offset,
        "baseline_slope": slope,
        "final_mass_mismatch": evaluation.final_mass_mismatch,
        "plot_data": downsample_arrays(
            max_points=int(settings.get("plot_max_points", 1200)),
            temperature_c=temperature,
            weight_observed=weight,
            weight_model=weight[0] + model_delta,
            dtg_instrument=instrument,
            dtg_calculated=calculated,
            dtg_model=dtg_fit,
            residual_weight=model_delta - observed_delta,
            residual_dtg=dtg_fit - target_full,
        ),
        "warnings": warnings,
    }
