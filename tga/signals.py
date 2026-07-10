"""Signal processing helpers for TGA/DTG analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter


@dataclass
class SignalResult:
    values: np.ndarray
    warnings: list[str]
    settings: dict[str, float | int]


def _finite_interpolate(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).copy()
    index = np.arange(len(values))
    finite = np.isfinite(values)
    if finite.sum() < 2:
        raise ValueError("At least two finite signal points are required.")
    values[~finite] = np.interp(index[~finite], index[finite], values[finite])
    return values


def calculated_dtg(temperature_c: np.ndarray, weight_pct: np.ndarray) -> SignalResult:
    """Calculate d(weight %)/dT using specified central differences."""
    temperature = _finite_interpolate(np.asarray(temperature_c, dtype=float))
    weight = _finite_interpolate(np.asarray(weight_pct, dtype=float))
    if len(temperature) < 3 or len(weight) != len(temperature):
        raise ValueError("Calculated DTG requires equally sized arrays with at least three points.")
    dtg = np.full_like(weight, np.nan)
    warnings: list[str] = []
    adjacent_invalid = int((np.diff(temperature) <= 0).sum())
    if adjacent_invalid:
        warnings.append(
            f"Detected {adjacent_invalid} duplicate or nonmonotonic adjacent temperature step(s); "
            "affected derivative neighborhoods were guarded or interpolated."
        )
    denominator = temperature[2:] - temperature[:-2]
    valid = denominator > 0
    dtg[1:-1][valid] = (weight[2:][valid] - weight[:-2][valid]) / denominator[valid]
    invalid_count = int((~valid).sum())
    if invalid_count:
        warnings.append(f"Ignored {invalid_count} non-increasing central-difference neighborhood(s) while calculating DTG.")
        valid_idx = np.flatnonzero(np.isfinite(dtg))
        if len(valid_idx) < 1:
            raise ValueError("Temperature is not sufficiently increasing to calculate DTG.")
        missing = ~np.isfinite(dtg)
        dtg[missing] = np.interp(np.flatnonzero(missing), valid_idx, dtg[valid_idx])
    dtg[0] = dtg[1]
    dtg[-1] = dtg[-2]
    return SignalResult(dtg, warnings, {})


def validate_savgol(length: int, window: int = 11, polynomial_order: int = 3) -> tuple[int, int, list[str]]:
    warnings: list[str] = []
    if length < 5:
        raise ValueError("Savitzky-Golay smoothing requires at least five data points.")
    original = (window, polynomial_order)
    window = int(window)
    polynomial_order = int(polynomial_order)
    if window < 5:
        window = 5
    if window % 2 == 0:
        window += 1
    largest_odd = length if length % 2 == 1 else length - 1
    window = min(window, largest_odd)
    polynomial_order = max(1, min(polynomial_order, window - 1))
    if (window, polynomial_order) != original:
        warnings.append(
            f"Adjusted Savitzky-Golay settings from window={original[0]}, order={original[1]} "
            f"to window={window}, order={polynomial_order}."
        )
    return window, polynomial_order, warnings


def smooth_signal(values: np.ndarray, window: int = 11, polynomial_order: int = 3) -> SignalResult:
    values = _finite_interpolate(np.asarray(values, dtype=float))
    window, polynomial_order, warnings = validate_savgol(len(values), window, polynomial_order)
    smoothed = savgol_filter(values, window_length=window, polyorder=polynomial_order, mode="interp")
    return SignalResult(smoothed, warnings, {"window": window, "polynomial_order": polynomial_order})


def calculate_ddtg(
    temperature_c: np.ndarray,
    dtg_smoothed: np.ndarray,
    sigma_floor: float = 0.0001,
) -> tuple[np.ndarray, float, list[str]]:
    temperature = _finite_interpolate(np.asarray(temperature_c, dtype=float))
    dtg = _finite_interpolate(np.asarray(dtg_smoothed, dtype=float))
    ddtg = np.gradient(dtg, temperature)
    median = np.median(ddtg)
    robust_sigma = 1.4826 * np.median(np.abs(ddtg - median))
    sigma = max(float(robust_sigma) if np.isfinite(robust_sigma) else 0.0, sigma_floor)
    warnings = []
    if robust_sigma < sigma_floor:
        warnings.append(f"DDTG sigma raised to hard floor {sigma_floor:g}.")
    return ddtg, sigma, warnings


def detect_isothermal_rows(
    time_min: np.ndarray,
    temperature_c: np.ndarray,
    temperature_rate_c_min: np.ndarray | None = None,
    threshold_c_min: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    warnings: list[str] = []
    if temperature_rate_c_min is not None and np.isfinite(temperature_rate_c_min).sum() >= 2:
        rate = _finite_interpolate(np.asarray(temperature_rate_c_min, dtype=float))
    else:
        time = _finite_interpolate(np.asarray(time_min, dtype=float))
        temperature = _finite_interpolate(np.asarray(temperature_c, dtype=float))
        rate = np.gradient(temperature, time)
        warnings.append("Temperature Rate was absent; heating rate was calculated from time and temperature.")
    flags = np.abs(rate) < float(threshold_c_min)
    return flags, rate, warnings
