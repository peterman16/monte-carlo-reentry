"""Tests for reentry.py, written against its public seams:
simulate(params), fly_from(...), f(...) and main(argv) (the --check entry point).
"""
import math

import numpy as np
import pytest

from reentry import REENTRY_X, Params, earth_at_burn, f, fly_from, initial_state, main, simulate

MU = 3.986004418e14
R_EARTH = 6371e3
W_EARTH = 7.292115e-5
POINT_NEMO_LAT, POINT_NEMO_LON = math.radians(-48.8767), math.radians(-123.3933)


def planar(**overrides):
    """Equatorial orbit with Earth rotation off: the old 2D model, in 3D code."""
    return Params(i=0.0, raan=0.0, arglat_burn=0.0, earth_rotation=False, **overrides)


def no_drag(**overrides):
    """Params with drag effectively switched off (huge ballistic coefficient)."""
    return Params(beta=1e30, **overrides)


def angular_momentum(x_reentry):
    return np.cross(x_reentry[REENTRY_X.r_BN_N], x_reentry[REENTRY_X.v_BN_N])


def angle_between(a, b):
    return math.atan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))


# --- Regression: the 3D code reproduces the verified 2D results ---------------
def test_planar_case_reproduces_the_2d_model():
    # Literal results of the verified 2D model (step 1, commit 34f8036).
    result = simulate(planar())

    assert result.impacted
    assert result.downrange == pytest.approx(18_122_549.8, abs=10.0)
    assert result.dt_flight == pytest.approx(2667.07, abs=0.1)
    assert result.peak_decel_g0 == pytest.approx(7.9924, abs=1e-3)


# --- Orbit mechanics ------------------------------------------------------------
def test_inclined_circular_orbit_holds_altitude_without_drag_or_burn():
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

    r_start = result.x_reentry_hist[REENTRY_X.r_BN_N, 0]
    r_end = result.x_reentry_hist[REENTRY_X.r_BN_N, -1]
    assert np.linalg.norm(r_end - r_start) < 1.0  # m


def test_orbit_plane_stays_fixed_without_drag():
    result = simulate(no_drag(dvmag_burn=0.0, dt_max=3000.0))
    h_start = angular_momentum(result.x_reentry_hist[:, 0])
    h_end = angular_momentum(result.x_reentry_hist[:, -1])

    assert angle_between(h_start, h_end) < 1e-9


def test_retrograde_burn_lowers_perigee_to_vis_viva_prediction_without_drag():
    # Independent truth: two-body orbit after an impulsive burn at apoapsis.
    altitude, dvmag_burn = 400e3, 20.0  # small burn so perigee stays above ground
    rmag_apo = R_EARTH + altitude
    vmag_apo = math.sqrt(MU / rmag_apo) - dvmag_burn
    a = 1 / (2 / rmag_apo - vmag_apo**2 / MU)  # vis-viva semi-major axis
    rmag_peri = 2 * a - rmag_apo
    dt_half_period = math.pi * math.sqrt(a**3 / MU)

    result = simulate(no_drag(altitude=altitude, dvmag_burn=dvmag_burn, dt_max=dt_half_period * 1.01))

    # Perigee from the integrated orbit's energy and angular momentum at the last sample.
    r_BN_N = result.x_reentry_hist[REENTRY_X.r_BN_N, -1]
    v_BN_N = result.x_reentry_hist[REENTRY_X.v_BN_N, -1]
    rmag_BN, vmag_BN = np.linalg.norm(r_BN_N), np.linalg.norm(v_BN_N)
    a_sim = 1 / (2 / rmag_BN - vmag_BN**2 / MU)
    hmag_sim = np.linalg.norm(np.cross(r_BN_N, v_BN_N))
    e_sim = math.sqrt(1 - hmag_sim**2 / (MU * a_sim))

    assert not result.impacted
    assert a_sim * (1 - e_sim) - R_EARTH == pytest.approx(rmag_peri - R_EARTH, abs=5.0)
    assert result.altitude_hist.min() == pytest.approx(rmag_peri - R_EARTH, abs=50.0)


# --- Burn geometry --------------------------------------------------------------
@pytest.mark.parametrize("burn_angle", [0.0, math.radians(30), math.radians(-45), math.radians(90)])
def test_burn_angle_tilts_the_burn_toward_radially_outward(burn_angle):
    # Equatorial, burn at N's +x axis: radially outward is +x, retrograde is -y.
    altitude, dvmag_burn = 400e3, 100.0
    vmag_circ = math.sqrt(MU / (R_EARTH + altitude))
    result = simulate(planar(beta=1e30, dvmag_burn=dvmag_burn, burn_angle=burn_angle, dt_max=1e-3))

    v_BN_N = result.x_reentry_hist[REENTRY_X.v_BN_N, 0]
    np.testing.assert_allclose(
        v_BN_N, [dvmag_burn * math.sin(burn_angle), vmag_circ - dvmag_burn * math.cos(burn_angle), 0.0], atol=1e-9
    )


def test_out_of_plane_burn_tilts_the_orbit_plane():
    # Independent truth: the burn adds dv*sin(b) along the orbit normal and removes
    # dv*cos(b) in-track, so the plane turns by atan(dv sin b / (v_circ - dv cos b)).
    altitude, dvmag_burn, b = 400e3, 100.0, math.radians(20)
    vmag_circ = math.sqrt(MU / (R_EARTH + altitude))
    before = simulate(no_drag(dvmag_burn=0.0, dt_max=1e-3))
    after = simulate(no_drag(dvmag_burn=dvmag_burn, burn_angle_oop=b, dt_max=1e-3))

    tilt = angle_between(angular_momentum(before.x_reentry_hist[:, 0]), angular_momentum(after.x_reentry_hist[:, 0]))
    assert tilt == pytest.approx(math.atan2(dvmag_burn * math.sin(b), vmag_circ - dvmag_burn * math.cos(b)), abs=1e-12)


def test_default_burn_angles_and_density_factor_reproduce_nominal():
    explicit = simulate(Params(burn_angle=0.0, burn_angle_oop=0.0, density_factor=1.0, dt_burn_offset=0.0))
    nominal = simulate(Params())

    assert explicit.downrange == nominal.downrange
    assert explicit.peak_decel_g0 == nominal.peak_decel_g0


def test_late_burn_moves_the_impact_along_track():
    # A burn 10 s late happens ~76 km further along the orbit (7.67 km/s), and the
    # ground under the impact has rotated a little in the meantime.
    nominal = simulate(Params())
    late = simulate(Params(dt_burn_offset=10.0))

    shift = R_EARTH * angle_between(nominal.r_impact_BE_E, late.r_impact_BE_E)
    assert 60e3 < shift < 90e3


# --- Earth rotation -------------------------------------------------------------
def test_air_moving_with_the_earth_causes_no_drag():
    # Independent truth: a body at rest relative to the co-rotating atmosphere
    # (v = w x r) feels only gravity.
    w_EN_N = np.array([0.0, 0.0, W_EARTH])
    r_BN_N = np.array([R_EARTH + 30e3, 0.0, 0.0])
    x_reentry = np.concatenate((r_BN_N, np.cross(w_EN_N, r_BN_N)))

    a_N = f(0.0, x_reentry, Params(), w_EN_N)[REENTRY_X.v_BN_N]
    np.testing.assert_allclose(a_N, -MU * r_BN_N / np.linalg.norm(r_BN_N) ** 3, rtol=1e-14)


def test_earth_rotation_does_not_change_the_inertial_orbit_without_drag():
    still = simulate(planar(beta=1e30, dvmag_burn=0.0, dt_max=2000.0))
    spinning = simulate(Params(i=0.0, raan=0.0, arglat_burn=0.0, beta=1e30, dvmag_burn=0.0, dt_max=2000.0))

    np.testing.assert_allclose(spinning.x_reentry_hist, still.x_reentry_hist, rtol=0, atol=1e-6)


def test_earth_rotation_shortens_ground_distance_for_an_eastbound_reentry():
    # Over the ~44 min flight the equator moves east by about 465 m/s * 2667 s = 1240 km
    # under an eastbound vehicle, so the Earth-fixed downrange is roughly that much shorter.
    still = simulate(planar())
    spinning = simulate(Params(i=0.0, raan=0.0, arglat_burn=0.0))

    assert 800e3 < still.downrange - spinning.downrange < 1600e3


def test_orbit_in_N_equator_stays_within_precession_tilt_of_earth_equator():
    # N's equator (GCRF) and Earth's equator (ITRF) differ by precession since
    # J2000: about 0.151 deg at the 2026-12-02 epoch. An orbit in N's equator
    # therefore wanders within that tilt of Earth's equator, heading (almost) east.
    tilt = math.radians(0.16)
    result = simulate(planar())

    assert np.all(np.abs(result.lat_hist) < tilt)
    assert result.azimuth_impact == pytest.approx(math.pi / 2, abs=tilt)
    # With rotation off, longitude advances by downrange / R (to second order in the tilt).
    dlon = math.remainder(result.lon_impact - result.lon_hist[0], 2 * math.pi)
    assert dlon == pytest.approx(math.remainder(result.downrange / R_EARTH, 2 * math.pi), abs=1e-4)


def test_nominal_impact_is_at_point_nemo():
    result = simulate(Params())

    distance = R_EARTH * angle_between(
        result.r_impact_BE_E,
        [
            math.cos(POINT_NEMO_LAT) * math.cos(POINT_NEMO_LON),
            math.cos(POINT_NEMO_LAT) * math.sin(POINT_NEMO_LON),
            math.sin(POINT_NEMO_LAT),
        ],
    )
    assert distance < 1e3  # m


# --- Physics parameters, tolerances, vectorized f --------------------------------
def test_nominal_reentry_hits_the_ground_with_plausible_numbers():
    result = simulate(Params())

    assert result.impacted
    assert result.altitude_hist[-1] == pytest.approx(0.0, abs=1.0)
    assert 1500 < result.dt_flight < 6000
    assert 2.0 < result.peak_decel_g0 < 15.0


def test_denser_vehicle_flies_farther_downrange():
    light = simulate(Params(beta=100.0))
    dense = simulate(Params(beta=1000.0))

    assert light.impacted and dense.impacted
    assert dense.downrange > light.downrange


def test_density_factor_scales_sea_level_density():
    scaled = simulate(Params(density_factor=2.0))
    denser_air = simulate(Params(rho0=2 * 1.225))

    assert scaled.downrange == pytest.approx(denser_air.downrange, rel=1e-12)
    assert scaled.peak_decel_g0 == pytest.approx(denser_air.peak_decel_g0, rel=1e-12)


def test_default_tolerances_match_tight_tolerances():
    default = simulate(Params())
    tight = simulate(Params(rtol=1e-11, atol=1e-7))

    assert default.downrange == pytest.approx(tight.downrange, abs=10.0)  # m
    assert default.dt_flight == pytest.approx(tight.dt_flight, abs=0.1)  # s
    assert default.peak_decel_g0 == pytest.approx(tight.peak_decel_g0, abs=1e-3)


def test_f_accepts_many_states_at_once():
    x_reentry_many = np.array(
        [
            [6771e3, 6500e3, 0.0],
            [0.0, 1200e3, 4000e3],
            [0.0, 100e3, 5000e3],
            [0.0, -500.0, -7600.0],
            [7570.0, 7400.0, 300.0],
            [0.0, 900.0, -200.0],
        ]
    )
    w_EN_N = np.array([0.0, 1e-7, W_EARTH])

    together = f(0.0, x_reentry_many, Params(), w_EN_N)
    one_by_one = np.column_stack([f(0.0, column, Params(), w_EN_N) for column in x_reentry_many.T])

    assert together.shape == (6, 3)
    np.testing.assert_allclose(together, one_by_one, rtol=1e-14)


def test_check_command_passes_and_returns_zero():
    assert main(["--check"]) == 0


# --- fly_from: restarting a flight from any state (debris starts at breakup) ---
def test_altitude_stop_ends_the_flight_at_that_altitude():
    params = Params()
    earth = earth_at_burn(params)
    result = fly_from(params, earth, earth.t_tt_burn, initial_state(params), altitude_stop=80e3)

    assert result.reached_altitude_stop
    assert not result.impacted
    assert result.altitude_hist[-1] == pytest.approx(80e3, abs=1.0)


def test_continuing_from_a_stop_lands_where_the_whole_flight_lands():
    params = Params()
    earth = earth_at_burn(params)
    upper = fly_from(params, earth, earth.t_tt_burn, initial_state(params), altitude_stop=80e3)
    lower = fly_from(params, earth, upper.t_tt_hist[-1], upper.x_reentry_hist[:, -1])
    whole = simulate(params)

    assert lower.impacted
    assert np.linalg.norm(lower.r_impact_BE_E - whole.r_impact_BE_E) < 50.0  # m
    assert upper.dt_flight + lower.dt_flight == pytest.approx(whole.dt_flight, abs=0.1)


def test_requested_times_are_in_the_history():
    params = Params()
    earth = earth_at_burn(params)
    t_tt_extra = earth.t_tt_burn + np.array([12.345, 600.5, 1e9])  # the last is after the flight ends
    result = fly_from(params, earth, earth.t_tt_burn, initial_state(params), t_tt_extra=t_tt_extra)

    assert np.isin(t_tt_extra[:2], result.t_tt_hist).all()
    assert result.t_tt_hist[-1] < t_tt_extra[2]


def test_impact_speed_is_the_sea_level_terminal_velocity():
    # Falling steadily: drag = gravity, rho0 v^2 / (2 beta) = g, so v = sqrt(2 beta g / rho0).
    params = Params()
    result = simulate(params)
    g_surface = MU / R_EARTH**2
    assert result.vmag_impact_BE__dE == pytest.approx(math.sqrt(2 * params.beta * g_surface / params.rho0), rel=0.05)


# --- the compiled kernel (reentry_kernel.py) against scipy's RK45 ---------------
@pytest.mark.parametrize("overrides", [
    {},  # nominal
    {"beta": 8.0},  # light: many short steps at terminal velocity
    {"i": 0.0, "raan": 0.0, "arglat_burn": 0.0, "earth_rotation": False},
    {"dvmag_burn": 0.0, "dt_max": 3000.0},  # stays in orbit, ends at dt_max
])
def test_compiled_kernel_matches_scipy_rk45(overrides):
    compiled = simulate(Params(solver="numba", **overrides))
    scipy_rk45 = simulate(Params(solver="RK45", **overrides))
    assert compiled.impacted == scipy_rk45.impacted
    assert np.linalg.norm(compiled.r_impact_BE_E - scipy_rk45.r_impact_BE_E) < 1e-2  # m
    assert compiled.dt_flight == pytest.approx(scipy_rk45.dt_flight, abs=1e-5)  # s
    assert compiled.peak_decel_g0 == pytest.approx(scipy_rk45.peak_decel_g0, rel=1e-9)
    np.testing.assert_array_equal(compiled.t_tt_hist.size, scipy_rk45.t_tt_hist.size)  # same steps


def test_compiled_kernel_stops_at_the_altitude_like_scipy():
    results = []
    for solver in ("numba", "RK45"):
        params = Params(solver=solver)
        earth = earth_at_burn(params)
        results.append(fly_from(params, earth, earth.t_tt_burn, initial_state(params), altitude_stop=78e3))
    compiled, scipy_rk45 = results
    assert compiled.reached_altitude_stop and scipy_rk45.reached_altitude_stop
    np.testing.assert_allclose(compiled.x_reentry_hist[:, -1], scipy_rk45.x_reentry_hist[:, -1], rtol=0, atol=1e-2)  # event time agrees to ~1e-7 s
