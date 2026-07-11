import numpy as np

from tga.model import (
    DEFAULT_O_SI_RATIO,
    gompertz_alpha,
    logistic_alpha,
    mass_delta_model,
    split_pseudo_voigt_alpha,
)
from tga.results import composition_summary


def test_mass_balance_sign_convention():
    temperature = np.linspace(0, 100, 201)
    carbon = [{"shape": "logistic", "dm_wt_pct": 10, "center_c": 30, "width_c": 2}]
    silicon = [{"shape": "logistic", "dm_si_wt_pct": 5, "center_c": 70, "width_c": 2}]
    delta, _ = mass_delta_model(temperature, 0, 0, carbon, silicon)
    assert delta[80] < 0  # carbon loss dominates before Si oxidation
    assert np.isclose(delta[-1], -10 + 5 * DEFAULT_O_SI_RATIO, atol=0.01)


def test_si_oxidation_stoichiometry_and_native_sio2_closure():
    composition = composition_summary(
        [{"dm_wt_pct": 20}],
        [
            {"dm_si_wt_pct": 10, "center_c": 500},
            {"dm_si_wt_pct": 20, "center_c": 800},
        ],
        final_observed_weight_pct=90,
    )
    assert np.isclose(composition["oxygen_uptake_wt_pct"], 30 * DEFAULT_O_SI_RATIO)
    assert np.isclose(composition["sio2_formed_from_si_wt_pct"], 30 * (1 + DEFAULT_O_SI_RATIO))
    expected_native = 90 - 30 * (1 + DEFAULT_O_SI_RATIO)
    assert np.isclose(composition["estimated_initial_native_sio2_wt_pct"], expected_native)
    assert np.isclose(composition["composition_closure_error_wt_pct"], 20 + 30 + expected_native - 100)


def test_split_pseudo_voigt_alpha_is_finite_normalized_and_monotonic():
    temperature = np.linspace(20, 1000, 500)
    alpha = split_pseudo_voigt_alpha(temperature, 600, 30, 80, 0.4)
    assert np.isfinite(alpha).all()
    assert np.all(np.diff(alpha) >= 0)
    assert alpha[0] == 0
    assert np.isclose(alpha[-1], 1)


def test_logistic_and_gompertz_shapes_are_finite_and_monotonic():
    temperature = np.linspace(20, 1000, 500)
    for alpha in (
        logistic_alpha(temperature, center=600, width=30),
        gompertz_alpha(temperature, center=600, width=30),
    ):
        assert np.isfinite(alpha).all()
        assert np.all(np.diff(alpha) >= 0)
        assert alpha[0] < 0.01
        assert alpha[-1] > 0.99


def test_split_pseudo_voigt_asymmetry_is_tunable():
    temperature = np.linspace(20, 1000, 500)
    left_broad = split_pseudo_voigt_alpha(temperature, 600, 100, 20, 0.4)
    right_broad = split_pseudo_voigt_alpha(temperature, 600, 20, 100, 0.4)
    assert not np.allclose(left_broad, right_broad)
