"""Feature-guided initial component configuration."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import find_peaks


def _peak_centers(temperature: np.ndarray, values: np.ndarray, positive: bool, count: int) -> list[float]:
    signal = values if positive else -values
    finite_signal = np.nan_to_num(signal, nan=0.0)
    prominence = max(float(np.nanstd(finite_signal)) * 0.25, 1e-7)
    indices, properties = find_peaks(finite_signal, prominence=prominence, distance=max(2, len(signal) // 20))
    if len(indices):
        order = np.argsort(properties["prominences"])[::-1][:count]
        return sorted(float(temperature[indices[index]]) for index in order)
    return []


def autoconfigure(
    temperature_c: np.ndarray,
    calculated_dtg: np.ndarray,
    instrument_dtg: np.ndarray | None = None,
    ddtg: np.ndarray | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = settings or {}
    temperature = np.asarray(temperature_c, dtype=float)
    dtg = np.asarray(instrument_dtg if instrument_dtg is not None else calculated_dtg, dtype=float)
    t_min, t_max = float(np.nanmin(temperature)), float(np.nanmax(temperature))
    span = max(t_max - t_min, 1.0)
    carbon_centers = _peak_centers(temperature, dtg, positive=False, count=2)
    silicon_centers = _peak_centers(temperature, dtg, positive=True, count=2)
    carbon_fallback = [t_min + 0.35 * span, t_min + 0.52 * span]
    silicon_fallback = [t_min + 0.68 * span, t_min + 0.84 * span]
    carbon_centers = (carbon_centers + carbon_fallback)[:2]
    silicon_centers = (silicon_centers + silicon_fallback)[:2]

    carbon_components = []
    for index, center in enumerate(sorted(carbon_centers)):
        carbon_components.append(
            {
                "name": f"carbon_{index + 1}",
                "kind": "carbon",
                "shape": "logistic",
                "dm_wt_pct": 8.0,
                "center_c": center,
                "width_c": max(span * 0.035, 4.0),
                "confidence": "moderate" if center in carbon_centers[: len(_peak_centers(temperature, dtg, False, 2))] else "low",
                "reason": "Negative DTG/mass-loss feature; chemical carbon subtype is not assigned without external validation.",
            }
        )
    silicon_components = []
    for index, center in enumerate(sorted(silicon_centers)):
        silicon_components.append(
            {
                "name": "si_type_i_like" if index == 0 else "si_type_ii_like",
                "kind": "silicon",
                "shape": "logistic",
                "dm_si_wt_pct": 8.0,
                "center_c": center,
                "width_c": max(span * 0.04, 5.0),
                "confidence": "moderate" if len(silicon_centers) > index else "low",
                "reason": "Positive DTG/mass-gain feature interpreted as a candidate Si oxidation component.",
            }
        )

    notes = [
        "Literature-inspired DTGA structure: two negative carbon components plus low- and high-temperature Si oxidation components.",
        "DDTG shoulders are used only as candidate features and are not treated as definitive chemical identities.",
        "Carbon components must not be labeled amorphous or graphitic without external validation.",
    ]
    if instrument_dtg is not None:
        notes.append("Instrument Deriv. Weight is available; an instrument-DTG/V3-compatible Logistic seed is included.")
        preferred_source = "instrument"
    else:
        notes.append("Instrument Deriv. Weight is absent; the calculated-DTG/Savitzky-Golay workflow is used.")
        preferred_source = "calculated"
    return {
        "carbon_components": carbon_components,
        "silicon_components": silicon_components,
        "preferred_source_mode": preferred_source,
        "literature_inspired_dtga": True,
        "notes": notes,
    }
