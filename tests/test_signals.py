import numpy as np

from tga.signals import (
    calculate_ddtg,
    calculated_dtg,
    detect_ddtg_shoulders,
    detect_isothermal_rows,
    smooth_signal,
)


def test_calculated_dtg_central_difference_and_edges():
    temperature = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    weight = temperature**2
    result = calculated_dtg(temperature, weight)
    assert np.allclose(result.values, [2.0, 2.0, 4.0, 6.0, 6.0])


def test_calculated_dtg_guards_duplicate_temperature():
    result = calculated_dtg(np.array([0, 1, 1, 2, 3], dtype=float), np.array([100, 99, 99, 98, 97], dtype=float))
    assert np.isfinite(result.values).all()
    assert result.warnings


def test_savgol_validation_adjusts_invalid_settings():
    values = np.linspace(0, 1, 9)
    result = smooth_signal(values, window=4, polynomial_order=9)
    assert result.settings["window"] >= 5
    assert result.settings["window"] % 2 == 1
    assert result.settings["polynomial_order"] < result.settings["window"]
    assert result.warnings


def test_isotherm_flagging_from_instrument_and_fallback_rate():
    time = np.arange(5, dtype=float)
    temperature = np.array([20, 30, 40, 40.1, 40.2])
    flags, rate, _ = detect_isothermal_rows(time, temperature, np.array([10, 10, 10, 0.1, 0.1]))
    assert flags.tolist() == [False, False, False, True, True]
    fallback_flags, _, warnings = detect_isothermal_rows(time, temperature)
    assert fallback_flags[-1]
    assert warnings


def test_ddtg_sigma_floor():
    temperature = np.linspace(20, 100, 20)
    ddtg, sigma, warnings = calculate_ddtg(temperature, np.ones(20), sigma_floor=0.0001)
    assert np.allclose(ddtg, 0)
    assert sigma == 0.0001
    assert warnings


def test_ddtg_shoulder_detection_uses_sigma_threshold():
    temperature = np.linspace(500, 900, 200)
    ddtg = 0.01 * np.exp(-((temperature - 650) / 10) ** 2) - 0.008 * np.exp(
        -((temperature - 760) / 12) ** 2
    )
    features = detect_ddtg_shoulders(temperature, ddtg, sigma=0.001, threshold_sigma=3.0)
    assert len(features) >= 2
    assert {feature["direction"] for feature in features} == {"positive", "negative"}
    assert all(feature["prominence_sigma"] >= 3 for feature in features)
