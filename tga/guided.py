"""Guided multi-pass fitting built on the stable comparison candidate schema."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .compare import run_dtg_source_comparison
from .parser import ParsedTGA


def _pass_decision(candidate: dict[str, Any]) -> tuple[str, str]:
    diagnostics = candidate["diagnostics"]
    component_hits = int(diagnostics.get("component_bound_hits", diagnostics.get("bound_hits", 0)))
    near_zero = int(diagnostics.get("near_zero_components", 0))
    weight_rmse = float(candidate["weight_rmse"])
    dtg_rmse = float(candidate["dtg_rmse_objective"])
    composition = candidate["composition"]
    native_sio2 = composition.get("estimated_initial_native_sio2_wt_pct")
    closure = composition.get("composition_closure_error_wt_pct")
    composition_plausible = (
        (native_sio2 is None or float(native_sio2) >= -0.5)
        and (closure is None or abs(float(closure)) <= 6.0)
    )
    if (
        weight_rmse <= 1.0
        and dtg_rmse <= 0.05
        and component_hits < 2
        and near_zero == 0
        and composition_plausible
    ):
        return "STOP", "Acceptance targets are met; retain this pass while completing the requested pass history."
    if np.isfinite(weight_rmse) and np.isfinite(dtg_rmse) and component_hits < 3 and composition_plausible:
        return "REVIEW", "Review residuals, component bounds, and scientific plausibility before reporting."
    return "REJECT", "Keep this pass in history, but do not use it for reporting without model or composition review."


def _changes(previous: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    if previous is None:
        return {
            "summary": "Initial auto-configuration and optimization pass.",
            "selected_seed": current["diagnostics"].get("selected_seed"),
        }
    return {
        "objective_delta": float(current["objective"] - previous["objective"]),
        "weight_rmse_delta": float(current["weight_rmse"] - previous["weight_rmse"]),
        "dtg_rmse_objective_delta": float(
            current["dtg_rmse_objective"] - previous["dtg_rmse_objective"]
        ),
        "selected_seed_from": previous["diagnostics"].get("selected_seed"),
        "selected_seed_to": current["diagnostics"].get("selected_seed"),
        "secondary_autoconfiguration": True,
    }


def run_guided_fit(
    parsed: ParsedTGA,
    settings: dict[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run every requested pass and preserve both better and worse candidates."""
    settings = dict(settings or {})
    requested_passes = int(settings.get("requested_passes", 3))
    if requested_passes < 1:
        raise ValueError("requested_passes must be at least 1.")
    source_mode = str(settings.get("dtg_source", "instrument" if parsed.has_instrument_dtg else "calculated"))
    if source_mode not in {"instrument", "calculated", "hybrid"}:
        raise ValueError("dtg_source must be instrument, calculated, or hybrid.")
    base_random_seed = int(settings.get("random_seed", 42))
    candidates: list[dict[str, Any]] = []
    comparison_table: list[dict[str, Any]] = []
    pass_history: list[dict[str, Any]] = []
    warnings: list[str] = []
    first_result: dict[str, Any] | None = None
    previous: dict[str, Any] | None = None

    for pass_number in range(1, requested_passes + 1):
        if cancel_check and cancel_check():
            raise RuntimeError("Job cancelled.")
        pass_settings = {
            **settings,
            "dtg_sources": [source_mode],
            "guided_pass_number": pass_number,
            "random_seed": base_random_seed + (pass_number - 1) * 7919,
        }
        try:
            result = run_dtg_source_comparison(parsed, pass_settings, cancel_check)
        except Exception as exc:
            if cancel_check and cancel_check():
                raise RuntimeError("Job cancelled.") from exc
            warnings.append(f"Guided pass {pass_number} failed; remaining passes were not run: {exc}")
            break
        if first_result is None:
            first_result = result
        candidate = result["candidates"][0]
        candidate["diagnostics"]["guided_pass_number"] = pass_number
        decision, action = _pass_decision(candidate)
        history = {
            "pass_number": pass_number,
            "candidate_id": candidate["candidate_id"],
            "objective": candidate["objective"],
            "weight_rmse": candidate["weight_rmse"],
            "dtg_rmse_objective": candidate["dtg_rmse_objective"],
            "decision": decision,
            "recommended_action": action,
            "changes_from_previous": _changes(previous, candidate),
            "warnings": list(candidate["warnings"]),
        }
        row = dict(result["comparison_table"][0])
        row["decision"] = decision
        row["recommended_action"] = action
        candidates.append(candidate)
        comparison_table.append(row)
        pass_history.append(history)
        warnings.extend(result["warnings"])
        previous = candidate

    if not candidates or first_result is None:
        raise RuntimeError(warnings[-1] if warnings else "Guided fit produced no candidates.")
    recommended = min(
        candidates,
        key=lambda candidate: float(
            candidate["results_summary"].get("comparison_score", candidate["objective"])
        ),
    )
    for row in comparison_table:
        if row["candidate_id"] == recommended["candidate_id"]:
            row["recommended_action"] = "Recommended guided pass; review its plots and scientific cautions before reporting."
    settings_used = {
        **first_result["settings_used"],
        "dtg_source_requested": source_mode,
        "dtg_source": recommended["source_mode"],
        "requested_passes": requested_passes,
        "completed_passes": len(candidates),
    }
    return {
        "sample": first_result["sample"],
        "settings_used": settings_used,
        "available_signals": first_result["available_signals"],
        "recommended_candidate_id": recommended["candidate_id"],
        "comparison_table": comparison_table,
        "candidates": candidates,
        "warnings": list(dict.fromkeys(warnings)),
        "pass_history": pass_history,
    }
