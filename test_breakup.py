"""Tests for breakup.py: debris risk with known answers, ellipse outlines and the breakup times."""
import math

import numpy as np
import pytest

import risk
from breakup import assess_debris_risk, ellipse_outline_lat_lon, sweep_times
from debris import FRAGMENT_CLASSES, Debris
from geo import great_circle_distance
from monte_carlo import Ellipse
from population import PopulationGrid
from reentry import Params, simulate

DEG = math.radians(1.0)
ENGINE, INSULATION = 0, 6  # catalog indices


@pytest.fixture(scope="module")
def nominal():
    return simulate(Params())


def uniform_grid(people_per_cell=1e5):
    """Whole world, 1 deg cells, the same count in every cell."""
    return PopulationGrid(np.full((180, 360), people_per_cell), -90 * DEG, -180 * DEG, DEG)


def make_debris(run, fragment_class, lat, lon, impacted=None, hazardous=None, n_runs=None):
    n = len(run)
    impacted = np.ones(n, dtype=bool) if impacted is None else np.asarray(impacted)
    hazardous = np.ones(n, dtype=bool) if hazardous is None else np.asarray(hazardous)
    return Debris(np.asarray(run), np.asarray(fragment_class), impacted, np.asarray(lat, dtype=float),
                  np.asarray(lon, dtype=float), np.full(n, 1e3), hazardous,
                  int(max(run)) + 1 if n_runs is None else n_runs)


def test_collective_risk_counts_only_hazardous_pieces(nominal):
    grid = uniform_grid()
    lat, lon = 10.5 * DEG, 20.5 * DEG
    debris = make_debris(run=[0, 0, 1], fragment_class=[ENGINE, INSULATION, ENGINE], lat=[lat] * 3, lon=[lon] * 3,
                         hazardous=[True, False, True])
    result = assess_debris_risk(debris, grid, nominal, Params().i, individual=False, region=False)
    expected = grid.density_at(lat, lon) * risk.casualty_area(FRAGMENT_CLASSES[ENGINE].area)
    assert result.expected_casualties == pytest.approx(float(expected))
    assert result.expected_casualties_se == pytest.approx(0.0, abs=1e-20)


def test_pieces_still_in_orbit_land_somewhere_in_the_orbits_latitude_band(nominal):
    grid = uniform_grid()
    inclination = Params().i
    debris = make_debris(run=[0, 1], fragment_class=[ENGINE, ENGINE], lat=[np.nan, np.nan], lon=[np.nan, np.nan],
                         impacted=[False, False])
    result = assess_debris_risk(debris, grid, nominal, inclination, individual=False, region=False)
    density_uncontrolled = np.sum(risk.uncontrolled_impact_density(grid, inclination) * grid.count)
    assert result.expected_casualties == pytest.approx(
        density_uncontrolled * risk.casualty_area(FRAGMENT_CLASSES[ENGINE].area))


def test_individual_risk_adds_up_to_the_collective_risk(nominal):
    # Sum over cells of people * P_c is E_c smoothed by the kernels: on a uniform
    # population it must match the sample average. Near the nominal impact, where the
    # Ls projection keeps areas (c / sin c area stretch at angular distance c from it).
    grid = uniform_grid()
    rng = np.random.default_rng(0)
    n_runs = 300
    lat = nominal.lat_impact + rng.normal(0, 0.3 * DEG, 2 * n_runs)
    lon = nominal.lon_impact + rng.normal(0, 0.3 * DEG, 2 * n_runs)
    debris = make_debris(run=np.repeat(np.arange(n_runs), 2), fragment_class=[ENGINE, INSULATION] * n_runs,
                         lat=lat, lon=lon)
    result = assess_debris_risk(debris, grid, nominal, Params().i, region=False)
    assert result.kde.expected_casualties == pytest.approx(result.expected_casualties, rel=0.03)


def test_ellipse_outline_is_the_right_size_on_the_ground(nominal):
    ellipse = Ellipse(center_along=0.0, center_cross=0.0, semi_major=100e3, semi_minor=50e3, angle=0.0,
                      p_nominal=0.97, p_empirical=0.97)
    lat, lon = ellipse_outline_lat_lon(ellipse, nominal)
    distance = great_circle_distance(lat, lon, nominal.lat_impact, nominal.lon_impact)
    assert distance.max() == pytest.approx(100e3, rel=1e-3)
    assert distance.min() == pytest.approx(50e3, rel=1e-3)


def test_breakup_times_are_midpoints_of_the_flight_down_to_78_km():
    dt_breakups, track = sweep_times(Params(), 4)
    dt_to_78_km = track.dt_flight
    np.testing.assert_allclose(dt_breakups, np.array([0.5, 1.5, 2.5, 3.5]) / 4 * dt_to_78_km)
    assert np.isin(track.t_tt_hist[0] + dt_breakups, track.t_tt_hist).all()
    assert track.altitude_hist[-1] == pytest.approx(78e3, abs=1.0)
