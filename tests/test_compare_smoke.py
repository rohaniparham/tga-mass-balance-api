import numpy as np

from tga.compare import run_dtg_source_comparison
from tga.model import mass_delta_model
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
