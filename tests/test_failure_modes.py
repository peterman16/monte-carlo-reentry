"""Tests for failure_modes.py: mode samplers, weights and the total-risk combination."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from reentry_mc import risk
from reentry_mc.failure_modes import (
    ATTITUDE_CONE,
    OVERBURN_FRACTION,
    OutcomeResult,
    UNDERBURN_FRACTION,
    mode_weights,
    sample_attitude_failure,
    sample_overburn,
    sample_underburn,
    total_expected_casualties,
    total_risk,
)
from reentry_mc.monte_carlo import footprint_offsets
from reentry_mc.population import PopulationGrid
from reentry_mc.reentry import Params, simulate


def draw(sampler, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    nominal = Params()
    return [sampler(rng, nominal) for _ in range(n)]


# --- weights and total risk ------------------------------------------------------
def test_mode_weights_put_the_rest_of_the_probability_on_nominal():
    np.testing.assert_allclose(mode_weights(np.array([0.01, 0.005, 0.005])), [0.98, 0.01, 0.005, 0.005])


def test_total_with_zero_probability_failures_is_the_nominal():
    total, total_se = total_expected_casualties(np.array([0.0, 0.0]), np.array([3e-5, 1.0, 2.0]),
                                                np.array([1e-6, 0.5, 0.5]))
    assert total == pytest.approx(3e-5, rel=1e-12)
    assert total_se == pytest.approx(1e-6, rel=1e-12)


def test_total_known_answer():
    # weights 0.97, 0.01, 0.02
    total, total_se = total_expected_casualties(np.array([0.01, 0.02]), np.array([1e-5, 1e-3, 2e-3]),
                                                np.array([1e-6, 1e-4, 2e-4]))
    assert total == pytest.approx(0.97e-5 + 1e-5 + 4e-5, rel=1e-12)
    assert total_se == pytest.approx(math.sqrt(0.97**2 + 1.0 + 16.0) * 1e-6, rel=1e-12)


def test_total_of_equal_conditional_risks_is_that_risk():
    total, _ = total_expected_casualties(np.array([0.1, 0.3]), np.full(3, 7e-4), np.zeros(3))
    assert total == pytest.approx(7e-4, rel=1e-12)



def test_total_individual_risk_weights_each_outcome_by_its_probability():
    deg = math.radians(1.0)
    grid = PopulationGrid(np.array([[0.0, 10.0], [10.0, 10.0]]), 0.0, 0.0, deg)

    def outcome(probability, p_casualty_cell, expected_casualties):
        report = SimpleNamespace(expected_casualties=expected_casualties, expected_casualties_se=0.0,
                                 kde=risk.kde_risk_from_cells(np.array(p_casualty_cell), grid))
        return OutcomeResult("", probability, [], None, report)  # only the fields total_risk reads

    results = [outcome(0.0, [[0.0, 1e-6], [0.0, 0.0]], 1e-5),  # nominal: the probability is not read
               outcome(0.01, [[0.0, 0.0], [1e-3, 0.0]], 1e-3)]
    total = total_risk(results, grid)

    np.testing.assert_allclose(total.individual.p_casualty_cell, [[0.0, 0.99e-6], [1e-5, 0.0]])
    assert total.individual.p_casualty_max == pytest.approx(1e-5)
    assert (total.individual.lat_max, total.individual.lon_max) == pytest.approx((1.5 * deg, 0.5 * deg))
    assert total.expected_casualties == pytest.approx(0.99 * 1e-5 + 0.01 * 1e-3)

# --- samplers ----------------------------------------------------------------------
def test_underburn_and_overburn_scale_the_burn_within_their_ranges():
    for sampler, (low, high) in ((sample_underburn, UNDERBURN_FRACTION), (sample_overburn, OVERBURN_FRACTION)):
        fraction = np.array([p.dvmag_burn for p in draw(sampler)]) / Params().dvmag_burn
        assert fraction.min() >= low and fraction.max() <= high
        assert fraction.mean() == pytest.approx((low + high) / 2, abs=0.01)


def test_samplers_keep_the_other_dispersions():
    for sampler in (sample_underburn, sample_overburn, sample_attitude_failure):
        betas = np.array([p.beta for p in draw(sampler, n=500)])
        assert betas.std() > 0.05 * Params().beta


def test_attitude_failure_points_uniformly_within_the_cone():
    sample = draw(sample_attitude_failure)
    burn_angle = np.array([p.burn_angle for p in sample])
    burn_angle_oop = np.array([p.burn_angle_oop for p in sample])
    # Angle from retrograde: u_burn_H . (0, -1, 0) = cos(burn_angle) cos(burn_angle_oop).
    cos_off = np.cos(burn_angle) * np.cos(burn_angle_oop)
    assert cos_off.min() >= math.cos(ATTITUDE_CONE) - 1e-12
    # Uniform over the cone's cap: cos(angle) uniform on [cos(cone), 1].
    assert cos_off.mean() == pytest.approx((1 + math.cos(ATTITUDE_CONE)) / 2, abs=0.003)
    assert np.mean(burn_angle_oop > 0) == pytest.approx(0.5, abs=0.04)


def test_underburn_lands_downrange_of_nominal():
    nominal = simulate(Params())
    short = simulate(replace(Params(), dvmag_burn=0.9 * Params().dvmag_burn))
    _, _, along_track, _ = footprint_offsets(short.r_impact_BE_E, nominal)
    assert short.impacted
    assert along_track > 300e3
