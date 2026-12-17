"""Tests for geo.py: Ls offsets (azimuthal equidistant) and coastline loading."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from reentry_mc.geo import (
    R_EARTH,
    along_cross_from_ls,
    great_circle_distance,
    lat_lon_from_ls,
    load_coastlines,
    ls_from_along_cross,
    ls_offsets,
)
from reentry_mc.monte_carlo import footprint_offsets


def test_point_one_degree_north_is_due_north():
    east, north = ls_offsets(math.radians(1.0), 0.0, 0.0, 0.0)
    assert east == pytest.approx(0.0, abs=1e-6)
    assert north == pytest.approx(R_EARTH * math.radians(1.0), rel=1e-12)


def test_point_on_equator_east_is_due_east_at_great_circle_distance():
    east, north = ls_offsets(0.0, math.radians(2.0), 0.0, 0.0)
    assert east == pytest.approx(R_EARTH * math.radians(2.0), rel=1e-12)
    assert north == pytest.approx(0.0, abs=1e-6)


def test_inverse_round_trips_far_from_the_origin():
    rng = np.random.default_rng(0)
    lat0, lon0 = math.radians(-48.9), math.radians(-123.4)
    east = rng.uniform(-2000e3, 2000e3, 50)
    north = rng.uniform(-2000e3, 2000e3, 50)
    lat, lon = lat_lon_from_ls(east, north, lat0, lon0)
    east_back, north_back = ls_offsets(lat, lon, lat0, lon0)
    np.testing.assert_allclose(east_back, east, atol=1e-3)
    np.testing.assert_allclose(north_back, north, atol=1e-3)


def test_matches_monte_carlo_footprint_offsets():
    lat0, lon0 = math.radians(-48.9), math.radians(-123.4)
    nominal = SimpleNamespace(lat_impact=lat0, lon_impact=lon0, azimuth_impact=math.radians(110.0))
    lat, lon = math.radians(-50.0), math.radians(-118.0)
    r_impact_BE_E = R_EARTH * np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    east_mc, north_mc, _, _ = footprint_offsets(r_impact_BE_E, nominal)
    east, north = ls_offsets(lat, lon, lat0, lon0)
    assert east == pytest.approx(east_mc, abs=1e-3)
    assert north == pytest.approx(north_mc, abs=1e-3)


def test_coastlines_load_as_lon_lat_degree_lines():
    lines = load_coastlines()
    assert len(lines) > 100
    for line in lines:
        assert line.shape[1] == 2
        assert np.all(np.abs(line[:, 0]) <= 180.0) and np.all(np.abs(line[:, 1]) <= 90.0)


def test_great_circle_distance_quarter_turn():
    assert great_circle_distance(math.pi / 2, 0.0, 0.0, 1.0) == pytest.approx(R_EARTH * math.pi / 2, rel=1e-12)


def test_along_cross_round_trip_and_heading_east():
    # Heading due east: along-track is east, cross-track (to the right) is south.
    along, cross = along_cross_from_ls(1.0, 0.0, math.pi / 2)
    assert (along, cross) == pytest.approx((1.0, 0.0), abs=1e-12)
    along, cross = along_cross_from_ls(0.0, -1.0, math.pi / 2)
    assert (along, cross) == pytest.approx((0.0, 1.0), abs=1e-12)
    east, north = ls_from_along_cross(3.0, -2.0, 0.7)
    assert along_cross_from_ls(east, north, 0.7) == pytest.approx((3.0, -2.0), abs=1e-12)
