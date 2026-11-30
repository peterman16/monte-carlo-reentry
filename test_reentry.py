"""Tests for reentry.py, written against its two public seams:
simulate(params) and main(argv) (the --check entry point).

These tests stay red until you fill in f(t, y, params) in reentry.py.
"""
import math

import pytest

from reentry import Params, main, simulate

MU = 3.986004418e14
R_EARTH = 6371e3


def no_drag(**overrides):
    """Params with drag effectively switched off (huge ballistic coefficient)."""
    return Params(beta=1e30, **overrides)


def test_circular_orbit_holds_altitude_without_drag_or_burn():
    alt = 400e3
    period = 2 * math.pi * math.sqrt((R_EARTH + alt) ** 3 / MU)
    result = simulate(no_drag(altitude=alt, dv=0.0, t_max=period))

    assert not result.impacted
    assert result.altitude.max() == pytest.approx(alt, abs=1.0)
    assert result.altitude.min() == pytest.approx(alt, abs=1.0)


def test_one_full_orbit_returns_to_start_without_drag():
    alt = 400e3
    period = 2 * math.pi * math.sqrt((R_EARTH + alt) ** 3 / MU)
    result = simulate(no_drag(altitude=alt, dv=0.0, t_max=period))

    # One period of a circular orbit covers exactly one revolution of ground arc.
    assert result.downrange_m == pytest.approx(2 * math.pi * R_EARTH, rel=1e-6)


def test_retrograde_burn_lowers_perigee_to_vis_viva_prediction_without_drag():
    # Independent truth: two-body orbit after an impulsive burn at apoapsis.
    alt, dv = 400e3, 20.0  # small burn so perigee stays above ground
    r_a = R_EARTH + alt
    v_a = math.sqrt(MU / r_a) - dv
    a = 1 / (2 / r_a - v_a**2 / MU)  # vis-viva
    r_p = 2 * a - r_a
    half_period = math.pi * math.sqrt(a**3 / MU)

    result = simulate(no_drag(altitude=alt, dv=dv, t_max=half_period * 1.01))

    assert not result.impacted
    assert result.altitude.min() == pytest.approx(r_p - R_EARTH, abs=5.0)


def test_nominal_reentry_hits_the_ground_with_plausible_numbers():
    result = simulate(Params())  # 400 km, 100 m/s burn, beta = 300 kg/m^2

    assert result.impacted
    assert result.altitude[-1] == pytest.approx(0.0, abs=1.0)
    # Deorbit-to-impact for a 100 m/s burn from LEO: roughly half an orbit or more.
    assert 1500 < result.flight_time_s < 6000
    assert 0.4 * math.pi * R_EARTH < result.downrange_m < 1.5 * math.pi * R_EARTH
    # Ballistic capsules from LEO typically peak somewhere around 4-12 g.
    assert 2.0 < result.peak_g < 15.0


def test_denser_vehicle_flies_farther_downrange():
    light = simulate(Params(beta=100.0))
    dense = simulate(Params(beta=1000.0))

    assert light.impacted and dense.impacted
    assert dense.downrange_m > light.downrange_m


def test_check_command_passes_and_returns_zero():
    assert main(["--check"]) == 0
