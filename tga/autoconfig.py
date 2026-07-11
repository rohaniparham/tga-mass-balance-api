"""Feature-guided, multi-path initial component configuration."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from .model import DEFAULT_O_SI_RATIO
from .signals import detect_ddtg_shoulders


def _canonical_shape(value: str) -> str:
    normalized = str(value).lower().replace("_", "").replace("-", "")
    if normalized == "logistic":
        return "Logistic"
    if normalized == "gompertz":
        return "Gompertz"
    if normalized in {"splitpseudovoigt", "pseudovoigt"}:
        return "SplitPseudoVoigt"
    raise ValueError(f"Unsupported component shape: {value}")


def _peak_centers(
    temperature: np.ndarray,
    values: np.ndarray,
    positive: bool,
    count: int,
) -> list[tuple[float, float]]:
    signal = np.asarray(values if positive else -values, dtype=float)
    finite_signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    prominence = max(float(np.nanstd(finite_signal)) * 0.18, float(np.nanmax(finite_signal)) * 0.025, 1e-8)
    indices, properties = find_peaks(
        finite_signal,
        prominence=prominence,
        distance=max(2, len(signal) // 35),
    )
    if not len(indices):
        return []
    ranked = np.argsort(properties["prominences"])[::-1][:count]
    peaks = [
        (float(temperature[indices[index]]), float(properties["prominences"][index]))
        for index in ranked
    ]
    return sorted(peaks)


def _complete_centers(found: list[tuple[float, float]], fallback: list[float], count: int = 2) -> tuple[list[float], int]:
    centers = [center for center, _ in found[:count]]
    detected = len(centers)
    for center in fallback:
        if len(centers) >= count:
            break
        if all(abs(center - existing) > 1e-6 for existing in centers):
            centers.append(center)
    return sorted(centers[:count]), detected


def _integrated_amounts(
    temperature: np.ndarray,
    dtg: np.ndarray,
    o_si_ratio: float,
) -> tuple[float, float]:
    negative = np.minimum(np.nan_to_num(dtg, nan=0.0), 0.0)
    positive = np.maximum(np.nan_to_num(dtg, nan=0.0), 0.0)
    carbon_total = float(-np.trapezoid(negative, temperature))
    si_total = float(np.trapezoid(positive, temperature) / max(o_si_ratio, 1e-9))
    return float(np.clip(carbon_total, 0.5, 90.0)), float(np.clip(si_total, 0.25, 90.0))


def _component_config(
    name: str,
    origin: str,
    temperature: np.ndarray,
    dtg: np.ndarray,
    o_si_ratio: float,
    width_scale: float = 1.0,
    center_shift_fraction: float = 0.0,
    shape: str = "Logistic",
    shoulder_temperatures: list[float] | None = None,
) -> dict[str, Any]:
    t_min, t_max = float(temperature[0]), float(temperature[-1])
    span = max(t_max - t_min, 1.0)
    carbon_found = _peak_centers(temperature, dtg, positive=False, count=2)
    silicon_found = _peak_centers(temperature, dtg, positive=True, count=2)
    shoulder_temperatures = shoulder_temperatures or []
    carbon_centers, carbon_detected = _complete_centers(
        carbon_found,
        shoulder_temperatures + [t_min + 0.18 * span, t_min + 0.38 * span],
    )
    silicon_centers, silicon_detected = _complete_centers(
        silicon_found,
        list(reversed(shoulder_temperatures)) + [t_min + 0.55 * span, t_min + 0.80 * span],
    )
    shift = center_shift_fraction * span
    carbon_centers = [float(np.clip(center + shift, t_min, t_max)) for center in carbon_centers]
    silicon_centers = [float(np.clip(center + shift, t_min, t_max)) for center in silicon_centers]
    carbon_total, silicon_total = _integrated_amounts(temperature, dtg, o_si_ratio)
    carbon_weights = (0.58, 0.42)
    silicon_weights = (0.55, 0.45)
    base_width = max(span * 0.035 * width_scale, 3.0)

    shape = _canonical_shape(shape)
    shoulder_note = (
        " DDTG shoulder geometry was available as secondary seed guidance; no chemical identity is inferred."
        if shoulder_temperatures
        else ""
    )
    carbon_components = [
        {
            "name": f"carbon_{index + 1}",
            "kind": "carbon",
            "shape": shape,
            "dm_wt_pct": max(0.1, carbon_total * carbon_weights[index]),
            "center_c": center,
            "width_c": base_width * (1.0 if index == 0 else 1.6),
            "confidence": "moderate" if index < carbon_detected else "low",
            "reason": "Negative DTG/mass-loss feature; chemical carbon subtype is not assigned without external validation."
            + shoulder_note,
        }
        for index, center in enumerate(sorted(carbon_centers))
    ]
    silicon_components = [
        {
            "name": "si_type_i_like" if index == 0 else "si_type_ii_like",
            "kind": "silicon",
            "shape": shape,
            "dm_si_wt_pct": max(0.1, silicon_total * silicon_weights[index]),
            "center_c": center,
            "width_c": base_width * (1.2 if index == 0 else 2.0),
            "confidence": "moderate" if index < silicon_detected else "low",
            "reason": "Positive DTG/mass-gain feature interpreted as a candidate Si oxidation component."
            + shoulder_note,
        }
        for index, center in enumerate(sorted(silicon_centers))
    ]
    if shape == "SplitPseudoVoigt":
        for component in carbon_components + silicon_components:
            width = float(component["width_c"])
            component["width_left_c"] = width * 0.8
            component["width_right_c"] = width * 1.35
            component["eta"] = 0.5
    return {
        "seed_name": name,
        "seed_origin": origin,
        "carbon_components": carbon_components,
        "silicon_components": silicon_components,
    }


def autoconfigure(
    temperature_c: np.ndarray,
    calculated_dtg: np.ndarray,
    instrument_dtg: np.ndarray | None = None,
    ddtg: np.ndarray | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create several chemically consistent initialization paths.

    Every seed retains two negative carbon-loss terms and two positive Si
    oxidation terms.  The optimizer selects the strongest seeds for each DTG
    source instead of relying on a single initial guess.
    """
    settings = settings or {}
    temperature = np.asarray(temperature_c, dtype=float)
    calculated = np.asarray(calculated_dtg, dtype=float)
    instrument = None if instrument_dtg is None else np.asarray(instrument_dtg, dtype=float)
    o_si_ratio = float(settings.get("o_si_ratio", DEFAULT_O_SI_RATIO))
    shoulder_features: list[dict[str, float | str]] = []
    if ddtg is not None and np.isfinite(ddtg).sum() >= 5:
        shoulder_features = detect_ddtg_shoulders(
            temperature,
            np.asarray(ddtg, dtype=float),
            float(settings.get("_ddtg_sigma", settings.get("ddtg_sigma_floor", 0.0001))),
            float(settings.get("ddtg_shoulder_threshold_sigma", 3.0)),
            int(settings.get("ddtg_max_shoulder_features", 8)),
        )
    shoulder_temperatures = sorted(float(feature["temperature_c"]) for feature in shoulder_features)
    forced_shape = settings.get("component_shape")
    calculated_shape = _canonical_shape(forced_shape) if forced_shape else "Logistic"

    seed_configs: list[dict[str, Any]] = [
        _component_config(
            "calculated_savgol", "calculated", temperature, calculated, o_si_ratio,
            shape=calculated_shape, shoulder_temperatures=shoulder_temperatures,
        ),
        _component_config(
            "calculated_broad", "calculated", temperature, calculated, o_si_ratio,
            width_scale=1.8, shape=calculated_shape, shoulder_temperatures=shoulder_temperatures,
        ),
    ]
    if not forced_shape:
        seed_configs.extend(
            [
                _component_config(
                    "calculated_gompertz", "calculated", temperature, calculated, o_si_ratio,
                    shape="Gompertz", shoulder_temperatures=shoulder_temperatures,
                ),
                _component_config(
                    "calculated_split_pseudo_voigt", "calculated", temperature, calculated, o_si_ratio,
                    shape="SplitPseudoVoigt", shoulder_temperatures=shoulder_temperatures,
                ),
            ]
        )
    if instrument is not None and np.isfinite(instrument).sum() >= 8:
        seed_configs.insert(
            0,
            _component_config(
                "instrument_v3_logistic", "instrument", temperature, instrument, o_si_ratio,
                shape="Logistic", shoulder_temperatures=shoulder_temperatures,
            ),
        )
        if forced_shape and calculated_shape != "Logistic":
            seed_configs.insert(
                0,
                _component_config(
                    "instrument_requested_shape", "instrument", temperature, instrument, o_si_ratio,
                    shape=calculated_shape, shoulder_temperatures=shoulder_temperatures,
                ),
            )
        seed_configs.append(
            _component_config(
                "instrument_broad", "instrument", temperature, instrument, o_si_ratio,
                width_scale=1.8, shape=calculated_shape, shoulder_temperatures=shoulder_temperatures,
            ),
        )
        if not forced_shape:
            seed_configs.append(
                _component_config(
                    "instrument_split_pseudo_voigt", "instrument", temperature, instrument, o_si_ratio,
                    shape="SplitPseudoVoigt", shoulder_temperatures=shoulder_temperatures,
                )
            )

    # A deliberately different deterministic start helps escape peak-picking
    # errors when carbon loss and Si oxidation overlap strongly.
    mixed_target = calculated if instrument is None else 0.5 * (calculated + instrument)
    seed_configs.append(
        _component_config(
            "hybrid_shifted",
            "hybrid",
            temperature,
            mixed_target,
            o_si_ratio,
            width_scale=1.3,
            center_shift_fraction=0.035,
            shape=calculated_shape,
            shoulder_temperatures=shoulder_temperatures,
        )
    )

    guided_pass = max(1, int(settings.get("guided_pass_number", 1)))
    if guided_pass > 1:
        guided_source = str(settings.get("dtg_source", "instrument" if instrument is not None else "calculated"))
        guided_target = calculated if guided_source == "calculated" or instrument is None else instrument
        guided_shapes = ("Gompertz", "SplitPseudoVoigt", "Logistic")
        guided_shape = calculated_shape if forced_shape else guided_shapes[(guided_pass - 2) % len(guided_shapes)]
        direction = -1.0 if guided_pass % 2 else 1.0
        seed_configs.insert(
            0,
            _component_config(
                f"guided_secondary_pass_{guided_pass}",
                guided_source,
                temperature,
                guided_target,
                o_si_ratio,
                width_scale=1.0 + 0.25 * (guided_pass - 1),
                center_shift_fraction=direction * min(0.02 * (guided_pass - 1), 0.08),
                shape=guided_shape,
                shoulder_temperatures=shoulder_temperatures,
            ),
        )

    notes = [
        "Literature-inspired DTGA structure: two negative carbon components plus low- and high-temperature Si oxidation components.",
        "Multiple source-specific Logistic, Gompertz, and SplitPseudoVoigt initialization paths are available.",
        "DDTG shoulders are used only as candidate features and are not treated as definitive chemical identities.",
        "Carbon components must not be labeled amorphous or graphitic without external validation.",
    ]
    if instrument is not None:
        notes.append("Instrument Deriv. Weight is available; an instrument-DTG/V3-compatible Logistic seed is included.")
        preferred_source = "instrument"
    else:
        notes.append("Instrument Deriv. Weight is absent; calculated-DTG/Savitzky-Golay initialization paths are used.")
        preferred_source = "calculated"

    primary = copy.deepcopy(seed_configs[0])
    return {
        **primary,
        "seed_configs": seed_configs,
        "ddtg_shoulder_features": shoulder_features,
        "preferred_source_mode": preferred_source,
        "literature_inspired_dtga": True,
        "notes": notes,
    }
