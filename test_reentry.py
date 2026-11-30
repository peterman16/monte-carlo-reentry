"""Tests for reentry.py, written against its two public seams:
simulate(params) and main(argv) (the --check entry point).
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
    altitude = 400e3
    dt_period = 2 * math.pi * math.sqrt((R_EARTH + altitude) ** 3 / MU)
    result = simulate(no_drag(altitude=altitude, dvmag_burn=0.0, dt_max=dt_period))

    assert not result.impacted
    assert result.altitude_hist.max() == pytest.approx(altitude, abs=1.0)
    assert result.altitude_hist.min() == pytest.approx(altitude, abs=1.0)


def test_one_full_orbit_returns_to_start_without_drag():
    altitude = 400e3
    dt_period = 2 * math.pi * math.sqrt((R_EARTH + altitude) ** 3 / MU)
    result = simulate(no_drag(altitude=altitude, dvmag_burn=0.0, dt_max=dt_period))

    # One period of a circular orbit covers exactly one revolution of ground arc.
    assert result.downrange == pytest.approx(2 * math.pi * R_EARTH, rel=1e-6)


def test_retrograde_burn_lowers_perigee_to_vis_viva_prediction_without_drag():
    # Independent truth: two-body orbit after an impulsive burn at apoapsis.
    altitude, dvmag_burn = 400e3, 20.0  # small burn so perigee stays above ground
    rmag_apo = R_EARTH + altitude
    vmag_apo = math.sqrt(MU / rmag_apo) - dvmag_burn
    a = 1 / (2 / rmag_apo - vmag_apo**2 / MU)  # vis-viva semi-major axis
    rmag_peri = 2 * a - rmag_apo
    dt_half_period = math.pi * math.sqrt(a**3 / MU)

    result = simulate(no_drag(altitude=altitude, dvmag_burn=dvmag_burn, dt_max=dt_half_period * 1.01))

    assert not result.impacted
    assert result.altitude_hist.min() == pytest.approx(rmag_peri - R_EARTH, abs=5.0)


def test_nominal_reentry_hits_the_ground_with_plausible_numbers():
    result = simulate(Params())  # 400 km, 100 m/s burn, beta = 300 kg/m^2

    assert result.impacted
    assert result.altitude_hist[-1] == pytest.approx(0.0, abs=1.0)
    # Deorbit-to-impact for a 100 m/s burn from LEO: roughly half an orbit or more.
    assert 1500 < result.dt_flight < 6000
    assert 0.4 * math.pi * R_EARTH < result.downrange < 1.5 * math.pi * R_EARTH
    # Ballistic capsules from LEO typically peak somewhere around 4-12 g.
    assert 2.0 < result.peak_decel_g0 < 15.0


def test_denser_vehicle_flies_farther_downrange():
    light = simulate(Params(beta=100.0))
    dense = simulate(Params(beta=1000.0))

    assert light.impacted and dense.impacted
    assert dense.downrange > light.downrange


def test_check_command_passes_and_returns_zero():
    assert main(["--check"]) == 0
