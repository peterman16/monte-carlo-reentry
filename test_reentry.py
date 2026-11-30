"""Tests for reentry.py, written against its two public seams:
simulate(params) and main(argv) (the --check entry point).
"""
import math

import numpy as np
import pytest

from reentry import REENTRY_X, Params, f, main, simulate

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

    # Measure perigee from the integrated orbit (its energy and eccentricity at
    # the last sample), not from the lowest sample, which depends on step size.
    r_BN_N = result.x_reentry_hist[REENTRY_X.r_BN_N, -1]
    v_BN_N = result.x_reentry_hist[REENTRY_X.v_BN_N, -1]
    rmag_BN, vmag_BN = np.linalg.norm(r_BN_N), np.linalg.norm(v_BN_N)
    a_sim = 1 / (2 / rmag_BN - vmag_BN**2 / MU)
    h_sim = r_BN_N[0] * v_BN_N[1] - r_BN_N[1] * v_BN_N[0]  # angular momentum per unit mass
    e_sim = math.sqrt(1 - h_sim**2 / (MU * a_sim))
    rmag_peri_sim = a_sim * (1 - e_sim)

    assert not result.impacted
    assert rmag_peri_sim - R_EARTH == pytest.approx(rmag_peri - R_EARTH, abs=5.0)
    # And the trajectory really did pass close to it.
    assert result.altitude_hist.min() == pytest.approx(rmag_peri - R_EARTH, abs=50.0)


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


def test_default_burn_angle_and_density_factor_reproduce_nominal():
    explicit = simulate(Params(burn_angle=0.0, density_factor=1.0))
    nominal = simulate(Params())

    assert explicit.downrange == nominal.downrange
    assert explicit.peak_decel_g0 == nominal.peak_decel_g0


@pytest.mark.parametrize("burn_angle", [0.0, math.radians(30), math.radians(-45), math.radians(90)])
def test_burn_angle_tilts_the_burn_toward_radially_outward(burn_angle):
    # Independent truth: the vehicle starts on N's +x axis moving along +y.
    # Retrograde is -y and radially outward is +x, so a burn tilted by
    # burn_angle from retrograde adds dv * (sin(angle), -cos(angle)).
    altitude, dvmag_burn = 400e3, 100.0
    vmag_circ = math.sqrt(MU / (R_EARTH + altitude))
    result = simulate(
        no_drag(altitude=altitude, dvmag_burn=dvmag_burn, burn_angle=burn_angle, dt_max=1e-3)
    )

    v_BN_N = result.x_reentry_hist[REENTRY_X.v_BN_N, 0]
    assert v_BN_N[0] == pytest.approx(dvmag_burn * math.sin(burn_angle), abs=1e-9)
    assert v_BN_N[1] == pytest.approx(vmag_circ - dvmag_burn * math.cos(burn_angle), abs=1e-9)


def test_density_factor_scales_sea_level_density():
    scaled = simulate(Params(density_factor=2.0))
    denser_air = simulate(Params(rho0=2 * 1.225))

    assert scaled.downrange == pytest.approx(denser_air.downrange, rel=1e-12)
    assert scaled.peak_decel_g0 == pytest.approx(denser_air.peak_decel_g0, rel=1e-12)


def test_f_accepts_many_states_at_once():
    # Calling f on a (4, n) array must equal calling it on each column.
    x_reentry_many = np.array(
        [
            [6771e3, 6500e3, 0.0],
            [0.0, 1200e3, 6450e3],
            [0.0, -500.0, -7600.0],
            [7570.0, 7400.0, 300.0],
        ]
    )
    params = Params()

    together = f(0.0, x_reentry_many, params)
    one_by_one = np.column_stack([f(0.0, column, params) for column in x_reentry_many.T])

    assert together.shape == (4, 3)
    np.testing.assert_allclose(together, one_by_one, rtol=1e-14)


def test_default_tolerances_match_tight_tolerances():
    # The default solver settings are looser for speed; they must still
    # agree with a very tight solution far below the Monte Carlo spread.
    default = simulate(Params())
    tight = simulate(Params(rtol=1e-11, atol=1e-7))

    assert default.downrange == pytest.approx(tight.downrange, abs=10.0)  # m
    assert default.dt_flight == pytest.approx(tight.dt_flight, abs=0.1)  # s
    assert default.peak_decel_g0 == pytest.approx(tight.peak_decel_g0, abs=1e-3)


def test_check_command_passes_and_returns_zero():
    assert main(["--check"]) == 0
