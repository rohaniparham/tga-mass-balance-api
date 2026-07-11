import numpy as np

from tga.compare import run_dtg_source_comparison
from tga.autoconfig import autoconfigure
from tga.model import mass_delta_model
from tga.optimizer import FIT_MODES
from tga.parser import ParsedTGA


def test_dtg_source_comparison_smoke_on_synthetic_data():
    temperature = np.linspace(50, 950, 90)
    time = (temperature - 50) / 10
    carbon = [
        {"name": "c1", "kind": "carbon", "shape": "logistic", "dm_wt_pct": 12, "center_c": 350, "width_c": 20},
        {"name": "c2", "kind": "carbon", "shape": "logistic", "dm_wt_pct": 8, "center_c": 500, "width_c": 25},
    ]
    silicon = [
        {"name": "s1", "kind": "silicon", "shape": "logistic", "dm_si_wt_pct": 7, "center_c": 680, "width_c": 25},
        {"name": "s2", "kind": "silicon", "shape": "logistic", "dm_si_wt_pct": 5, "center_c": 800, "width_c": 35},
    ]
    delta, _ = mass_delta_model(temperature, 0, 0, carbon, silicon)
    signals = {
        "time_min": time,
        "temperature_c": temperature,
        "weight_pct": 100 + delta,
        "weight_mg": None,
        "weight_change_pct": None,
        "dtg_instrument_pct_per_c": None,
        "heat_flow_w_g": None,
        "temperature_rate_c_min": np.full_like(time, 10),
        "step_time_min": None,
        "sample_flow_ml_min": None,
        "balance_flow_ml_min": None,
        "setpoint_c": None,
        "temperature_difference_c": None,
    }
    parsed = ParsedTGA(
        metadata={"sample_name": "synthetic", "sample_mass_mg": 4.0, "run_date": None, "procedure": "ramp"},
        signals=signals,
        units={key: None for key in signals},
    )
    result = run_dtg_source_comparison(parsed, {"fit_mode": "fast", "random_seed": 2})
    assert result["recommended_candidate_id"]
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["source_mode"] == "calculated"
    assert "composition" in candidate
    assert "dtga_classification" in candidate
    assert result["comparison_table"][0]["decision"] == "recommended"
    assert result["settings_used"]["dtg_source_modes_evaluated"] == ["calculated"]


def test_analysis_window_and_requested_dtg_sources_are_honored():
    temperature = np.linspace(400, 1050, 80)
    time = np.arange(len(temperature), dtype=float)
    weight = 100 - 15 / (1 + np.exp(-(temperature - 650) / 25))
    instrument = np.gradient(weight, temperature)
    signals = {
        "time_min": time,
        "temperature_c": temperature,
        "weight_pct": weight,
        "weight_mg": None,
        "weight_change_pct": None,
        "dtg_instrument_pct_per_c": instrument,
        "heat_flow_w_g": None,
        "temperature_rate_c_min": np.full_like(time, 10),
        "step_time_min": None,
        "sample_flow_ml_min": None,
        "balance_flow_ml_min": None,
        "setpoint_c": None,
        "temperature_difference_c": None,
    }
    parsed = ParsedTGA(
        metadata={"sample_name": "window-test"},
        signals=signals,
        units={key: ("%/°C" if key == "dtg_instrument_pct_per_c" else None) for key in signals},
    )
    result = run_dtg_source_comparison(
        parsed,
        {
            "fit_mode": "fast",
            "event_start_c": 550,
            "analysis_end_c": 900,
            "dtg_sources": ["calculated"],
            "random_seed": 4,
        },
    )
    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["source_mode"] == "calculated"
    assert result["settings_used"]["analysis_temperature_start_c"] >= 550
    assert result["settings_used"]["analysis_temperature_end_c"] <= 900


def test_balanced_and_thorough_presets_use_multiple_seed_paths():
    temperature = np.linspace(550, 1000, 100)
    calculated = -0.08 * np.exp(-((temperature - 650) / 30) ** 2) + 0.04 * np.exp(
        -((temperature - 820) / 50) ** 2
    )
    instrument = calculated * 0.98
    config = autoconfigure(temperature, calculated, instrument)
    names = {seed["seed_name"] for seed in config["seed_configs"]}
    assert "instrument_v3_logistic" in names
    assert "calculated_savgol" in names
    assert FIT_MODES["fast"]["seed_count"] == 1
    assert FIT_MODES["balanced"]["seed_count"] >= 3
    assert FIT_MODES["thorough"]["seed_count"] > FIT_MODES["balanced"]["seed_count"]
    assert config["ddtg_shoulder_features"] == []


def test_split_pseudo_voigt_shape_is_optimized_with_asymmetry_fields():
    temperature = np.linspace(550, 950, 55)
    time = np.arange(len(temperature), dtype=float)
    weight = 100 - 12 / (1 + np.exp(-(temperature - 650) / 25)) + 5 / (
        1 + np.exp(-(temperature - 800) / 35)
    )
    signals = {
        "time_min": time,
        "temperature_c": temperature,
        "weight_pct": weight,
        "weight_mg": None,
        "weight_change_pct": None,
        "dtg_instrument_pct_per_c": None,
        "heat_flow_w_g": None,
        "temperature_rate_c_min": np.full_like(time, 10),
        "step_time_min": None,
        "sample_flow_ml_min": None,
        "balance_flow_ml_min": None,
        "setpoint_c": None,
        "temperature_difference_c": None,
    }
    parsed = ParsedTGA(
        metadata={"sample_name": "split-shape"},
        signals=signals,
        units={key: None for key in signals},
    )
    result = run_dtg_source_comparison(
        parsed,
        {"fit_mode": "fast", "component_shape": "SplitPseudoVoigt", "random_seed": 6},
    )
    components = [parameter for parameter in result["candidates"][0]["model_params"] if "kind" in parameter]
    assert components
    assert all(parameter["shape"] == "SplitPseudoVoigt" for parameter in components)
    assert all({"width_left_c", "width_right_c", "eta"} <= parameter.keys() for parameter in components)
