"""Scientific result summaries and plot downsampling."""

from __future__ import annotations

from typing import Any

import numpy as np

from .model import DEFAULT_O_SI_RATIO


def composition_summary(
    carbon_components: list[dict[str, Any]],
    silicon_components: list[dict[str, Any]],
    final_observed_weight_pct: float | None,
    o_si_ratio: float = DEFAULT_O_SI_RATIO,
    type_split_c: float = 650.0,
) -> dict[str, float | None]:
    carbon = sum(max(0.0, float(c.get("dm_wt_pct", c.get("amount_wt_pct", 0.0)))) for c in carbon_components)
    type_i = sum(
        max(0.0, float(c.get("dm_si_wt_pct", c.get("amount_wt_pct", 0.0))))
        for c in silicon_components
        if float(c.get("center_c", 0.0)) < type_split_c
    )
    type_ii = sum(
        max(0.0, float(c.get("dm_si_wt_pct", c.get("amount_wt_pct", 0.0))))
        for c in silicon_components
        if float(c.get("center_c", 0.0)) >= type_split_c
    )
    total_si = type_i + type_ii
    oxygen = total_si * o_si_ratio
    sio2_formed = total_si * (1.0 + o_si_ratio)
    native_sio2: float | None = None
    closure: float | None = None
    if final_observed_weight_pct is not None and np.isfinite(final_observed_weight_pct):
        native_sio2 = float(final_observed_weight_pct) - sio2_formed
        closure = carbon + total_si + native_sio2 - 100.0
    return {
        "carbon_removed_wt_pct": carbon,
        "si_type_i_wt_pct": type_i,
        "si_type_ii_wt_pct": type_ii,
        "total_si_wt_pct": total_si,
        "oxygen_uptake_wt_pct": oxygen,
        "sio2_formed_from_si_wt_pct": sio2_formed,
        "estimated_initial_native_sio2_wt_pct": native_sio2,
        "composition_closure_error_wt_pct": closure,
    }


def dtga_classification(composition: dict[str, float | None]) -> dict[str, Any]:
    low = float(composition.get("si_type_i_wt_pct") or 0.0)
    high = float(composition.get("si_type_ii_wt_pct") or 0.0)
    total = low + high
    confidence = "low" if total < 0.1 else "moderate"
    notes = [
        "Type I-like/Type II-like labels describe low-/high-temperature fitted Si oxidation components.",
        "These labels are DTGA pattern comparisons, not proof of a specific silicon environment.",
    ]
    return {
        "type_i_like": low > 0.05,
        "type_ii_like": high > 0.05,
        "classification_confidence": confidence,
        "notes": notes,
    }


def downsample_arrays(max_points: int = 1200, **arrays: np.ndarray | None) -> dict[str, list[float | None]]:
    lengths = [len(value) for value in arrays.values() if value is not None]
    if not lengths:
        return {key: [] for key in arrays}
    length = min(lengths)
    indices = np.linspace(0, length - 1, min(length, max_points), dtype=int)
    output: dict[str, list[float | None]] = {}
    for key, value in arrays.items():
        if value is None:
            output[key] = []
            continue
        selected = np.asarray(value, dtype=float)[:length][indices]
        output[key] = [float(item) if np.isfinite(item) else None for item in selected]
    return output
