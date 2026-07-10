"""Objective construction and common fit diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


WEIGHT_SIGMA_FLOOR_PCT = 0.0001
DTG_SIGMA_FLOOR_PCT_PER_C = 0.0005


@dataclass
class ObjectiveEvaluation:
    objective: float
    weight_rmse: float
    dtg_rmse_objective: float
    instrument_dtg_rmse: float | None
    calculated_dtg_rmse: float
    mean_weight_sse: float
    mean_dtg_sse: float
    final_mass_mismatch: float
    constraint_penalties: float
    sigma_weight: float
    sigma_dtg: float


def robust_sigma(values: np.ndarray, floor: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return float(floor)
    median = np.median(values)
    sigma = 1.4826 * np.median(np.abs(values - median))
    return max(float(sigma) if np.isfinite(sigma) else 0.0, float(floor))


def objective_dtg(
    source_mode: str,
    instrument_dtg: np.ndarray | None,
    calculated_dtg: np.ndarray,
) -> np.ndarray:
    if source_mode == "instrument":
        if instrument_dtg is None:
            raise ValueError("Instrument DTG source requested but Deriv. Weight is unavailable.")
        return np.asarray(instrument_dtg, dtype=float)
    if source_mode == "calculated":
        return np.asarray(calculated_dtg, dtype=float)
    if source_mode == "hybrid":
        if instrument_dtg is None:
            raise ValueError("Hybrid DTG source requested but Deriv. Weight is unavailable.")
        return 0.5 * (np.asarray(instrument_dtg, dtype=float) + np.asarray(calculated_dtg, dtype=float))
    raise ValueError(f"Unsupported DTG source mode: {source_mode}")


def evaluate_objective(
    weight_observed_delta: np.ndarray,
    weight_model_delta: np.ndarray,
    dtg_model: np.ndarray,
    calculated_dtg: np.ndarray,
    instrument_dtg: np.ndarray | None,
    source_mode: str,
    objective_mode: str = "auto_noise_normalized",
    weight_scale: float = 1.0,
    dtg_scale: float = 1.0,
    penalties: float = 0.0,
    weight_sigma_floor_pct: float = WEIGHT_SIGMA_FLOOR_PCT,
    dtg_sigma_floor_pct_per_c: float = DTG_SIGMA_FLOOR_PCT_PER_C,
) -> ObjectiveEvaluation:
    weight_observed = np.asarray(weight_observed_delta, dtype=float)
    weight_model = np.asarray(weight_model_delta, dtype=float)
    dtg_model = np.asarray(dtg_model, dtype=float)
    calc = np.asarray(calculated_dtg, dtype=float)
    inst = None if instrument_dtg is None else np.asarray(instrument_dtg, dtype=float)
    source = objective_dtg(source_mode, inst, calc)

    weight_mask = np.isfinite(weight_observed) & np.isfinite(weight_model)
    dtg_mask = np.isfinite(source) & np.isfinite(dtg_model)
    if not weight_mask.any() or not dtg_mask.any():
        raise ValueError("No finite observations remain for objective evaluation.")
    weight_residual = weight_model[weight_mask] - weight_observed[weight_mask]
    dtg_residual = dtg_model[dtg_mask] - source[dtg_mask]
    weight_sse = float(np.mean(weight_residual**2))
    dtg_sse = float(np.mean(dtg_residual**2))
    baseline_count = max(5, min(len(weight_observed) // 5, len(weight_observed)))
    sigma_weight = robust_sigma(np.diff(weight_observed[:baseline_count]), weight_sigma_floor_pct)
    sigma_dtg = robust_sigma(source[:baseline_count], dtg_sigma_floor_pct_per_c)

    manual = weight_sse * float(weight_scale) + dtg_sse * float(dtg_scale)
    automatic = 0.5 * weight_sse / sigma_weight**2 + 0.5 * dtg_sse / sigma_dtg**2
    if objective_mode == "manual":
        objective = manual + penalties
    elif objective_mode == "auto_noise_normalized":
        objective = automatic + penalties
    elif objective_mode == "hybrid":
        objective = 0.5 * manual + 0.5 * automatic + penalties
    else:
        raise ValueError(f"Unsupported objective mode: {objective_mode}")

    instrument_rmse = None
    if inst is not None:
        mask = np.isfinite(inst) & np.isfinite(dtg_model)
        if mask.any():
            instrument_rmse = float(np.sqrt(np.mean((dtg_model[mask] - inst[mask]) ** 2)))
    calc_mask = np.isfinite(calc) & np.isfinite(dtg_model)
    final_mismatch = float(weight_model[weight_mask][-1] - weight_observed[weight_mask][-1])
    return ObjectiveEvaluation(
        objective=float(objective),
        weight_rmse=float(np.sqrt(weight_sse)),
        dtg_rmse_objective=float(np.sqrt(dtg_sse)),
        instrument_dtg_rmse=instrument_rmse,
        calculated_dtg_rmse=float(np.sqrt(np.mean((dtg_model[calc_mask] - calc[calc_mask]) ** 2))),
        mean_weight_sse=weight_sse,
        mean_dtg_sse=dtg_sse,
        final_mass_mismatch=final_mismatch,
        constraint_penalties=float(penalties),
        sigma_weight=sigma_weight,
        sigma_dtg=sigma_dtg,
    )


def constraint_penalty(
    carbon_components: list[dict[str, Any]], silicon_components: list[dict[str, Any]]
) -> float:
    carbon_total = sum(float(c.get("dm_wt_pct", 0.0)) for c in carbon_components)
    silicon_total = sum(float(c.get("dm_si_wt_pct", 0.0)) for c in silicon_components)
    penalty = 0.0
    if carbon_total + silicon_total > 105.0:
        penalty += (carbon_total + silicon_total - 105.0) ** 2 * 100.0
    for components in (carbon_components, silicon_components):
        centers = [float(c["center_c"]) for c in components]
        for earlier, later in zip(centers, centers[1:]):
            if later < earlier:
                penalty += (earlier - later) ** 2
    return penalty
