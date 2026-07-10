"""Cumulative mass-balance model and component shapes."""

from __future__ import annotations

from typing import Any

import numpy as np


DEFAULT_O_SI_RATIO = 1.139


def logistic_alpha(temperature: np.ndarray, center: float, width: float) -> np.ndarray:
    width = max(abs(float(width)), 1e-9)
    z = np.clip((np.asarray(temperature, dtype=float) - center) / width, -60, 60)
    return 1.0 / (1.0 + np.exp(-z))


def gompertz_alpha(temperature: np.ndarray, center: float, width: float) -> np.ndarray:
    width = max(abs(float(width)), 1e-9)
    z = np.clip((np.asarray(temperature, dtype=float) - center) / width, -20, 20)
    return np.exp(-np.exp(-z))


def split_pseudo_voigt_rate(
    temperature: np.ndarray,
    center: float,
    width_left: float,
    width_right: float,
    eta: float = 0.5,
) -> np.ndarray:
    t = np.asarray(temperature, dtype=float)
    widths = np.where(t < center, max(abs(width_left), 1e-9), max(abs(width_right), 1e-9))
    x = (t - center) / widths
    gaussian = np.exp(-0.5 * x * x)
    lorentzian = 1.0 / (1.0 + x * x)
    eta = float(np.clip(eta, 0.0, 1.0))
    return np.maximum(eta * lorentzian + (1.0 - eta) * gaussian, 0.0)


def split_pseudo_voigt_alpha(
    temperature: np.ndarray,
    center: float,
    width_left: float,
    width_right: float,
    eta: float = 0.5,
) -> np.ndarray:
    """Numerically integrate a positive peak and normalize cumulative alpha."""
    t = np.asarray(temperature, dtype=float)
    if len(t) < 2 or np.any(~np.isfinite(t)):
        raise ValueError("SplitPseudoVoigt requires at least two finite temperatures.")
    order = np.argsort(t, kind="stable")
    ts = t[order]
    rate = split_pseudo_voigt_rate(ts, center, width_left, width_right, eta)
    increments = 0.5 * (rate[1:] + rate[:-1]) * np.maximum(np.diff(ts), 0.0)
    cumulative = np.concatenate(([0.0], np.cumsum(increments)))
    total = cumulative[-1]
    if not np.isfinite(total) or total <= 0:
        normalized = np.linspace(0.0, 1.0, len(ts))
    else:
        normalized = cumulative / total
    normalized = np.maximum.accumulate(np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0))
    result = np.empty_like(normalized)
    result[order] = normalized
    return result


def component_alpha(temperature: np.ndarray, component: dict[str, Any]) -> np.ndarray:
    shape = str(component.get("shape", "logistic")).lower().replace("_", "")
    if shape == "logistic":
        return logistic_alpha(temperature, component["center_c"], component["width_c"])
    if shape == "gompertz":
        return gompertz_alpha(temperature, component["center_c"], component["width_c"])
    if shape in {"splitpseudovoigt", "pseudovoigt"}:
        return split_pseudo_voigt_alpha(
            temperature,
            component["center_c"],
            component.get("width_left_c", component.get("width_c", 20.0)),
            component.get("width_right_c", component.get("width_c", 20.0)),
            component.get("eta", 0.5),
        )
    raise ValueError(f"Unsupported component shape: {component.get('shape')}")


def mass_delta_model(
    temperature_c: np.ndarray,
    baseline_offset: float,
    baseline_slope: float,
    carbon_components: list[dict[str, Any]],
    silicon_components: list[dict[str, Any]],
    o_si_ratio: float = DEFAULT_O_SI_RATIO,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Model cumulative mass change in weight-percent units."""
    temperature = np.asarray(temperature_c, dtype=float)
    delta = baseline_offset + baseline_slope * (temperature - temperature[0])
    details: list[dict[str, Any]] = []
    for component in carbon_components:
        alpha = component_alpha(temperature, component)
        amount = max(0.0, float(component.get("dm_wt_pct", component.get("amount_wt_pct", 0.0))))
        contribution = -amount * alpha
        delta = delta + contribution
        details.append({**component, "kind": "carbon", "alpha": alpha, "contribution": contribution})
    for component in silicon_components:
        alpha = component_alpha(temperature, component)
        true_si = max(0.0, float(component.get("dm_si_wt_pct", component.get("amount_wt_pct", 0.0))))
        contribution = true_si * float(o_si_ratio) * alpha
        delta = delta + contribution
        details.append({**component, "kind": "silicon", "alpha": alpha, "contribution": contribution})
    return delta, details


def model_dtg(temperature_c: np.ndarray, delta_mass: np.ndarray) -> np.ndarray:
    return np.gradient(np.asarray(delta_mass, dtype=float), np.asarray(temperature_c, dtype=float))
