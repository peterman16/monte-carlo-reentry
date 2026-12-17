"""Tests for the Earth-orientation adapter (gnc-conventions §11: §7.3 test
vector plus known-answer cases for frames and time)."""
import math

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from reentry_mc.adapters.earth_orientation import (
    W_EARTH,
    C_EN_at,
    R3,
    earth_orientation,
    t_tt_from_time,
)

EPOCH = Time("2026-12-02 00:00:00", scale="utc")


def test_R3_matches_the_spec_test_vector():
    # CONVENTIONS.md §7.3: B rotated +theta about N's z axis gives this C_BN.
    theta = 0.3
    expected = np.array(
        [[math.cos(theta), math.sin(theta), 0], [-math.sin(theta), math.cos(theta), 0], [0, 0, 1]]
    )
    np.testing.assert_allclose(R3(theta), expected, atol=1e-15)


def test_t_tt_is_seconds_past_j2000_tt():
    assert t_tt_from_time(Time("2000-01-01 12:00:00", scale="tt")) == pytest.approx(0.0, abs=1e-6)
    assert t_tt_from_time(Time("2000-01-02 12:00:00", scale="tt")) == pytest.approx(86400.0, abs=1e-6)
    # Known answer: TT - UTC = 69.184 s since 2017 (32.184 s + 37 leap seconds).
    t_tt_utc_noon = t_tt_from_time(Time("2026-01-01 12:00:00", scale="utc"))
    t_tt_tt_noon = t_tt_from_time(Time("2026-01-01 12:00:00", scale="tt"))
    assert t_tt_utc_noon - t_tt_tt_noon == pytest.approx(69.184, abs=1e-6)


def test_C_EN_is_a_proper_rotation():
    C_EN, w_EN_N = earth_orientation(EPOCH)

    np.testing.assert_allclose(C_EN @ C_EN.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(C_EN) == pytest.approx(1.0, abs=1e-14)
    assert np.linalg.norm(w_EN_N) == pytest.approx(W_EARTH, rel=1e-12)


def test_earth_rotation_angle_known_answer_at_j2000():
    # Known answer: Earth rotation angle at 2000-01-01 12:00 UT1 is
    # 2 pi * 0.7790572732640 rad = 280.46061837504 deg (IERS Conventions 2010, eq. 5.15).
    # Near J2000, GCRF and ITRF differ almost only by this angle about z, so
    # N's x axis should sit at longitude -ERA in E (within nutation, ~20 arcsec).
    epoch_j2000_ut1 = Time("2000-01-01 12:00:00", scale="ut1")
    C_EN, _ = earth_orientation(epoch_j2000_ut1)
    u_nx_E = C_EN[:, 0]  # N's x axis, expressed in E
    lon_nx = math.atan2(u_nx_E[1], u_nx_E[0])
    era = 2 * math.pi * 0.7790572732640

    assert math.remainder(lon_nx + era, 2 * math.pi) == pytest.approx(0.0, abs=1e-4)


def test_spin_axis_is_nearly_the_N_z_axis():
    # Precession since J2000 tilts the pole by ~0.15 deg by 2026.
    _, w_EN_N = earth_orientation(EPOCH)
    tilt = math.acos(w_EN_N[2] / np.linalg.norm(w_EN_N))
    assert 0.05 < math.degrees(tilt) < 0.3


def test_constant_rate_shortcut_matches_full_transform_one_hour_later():
    # The fast propagation (rotate E about its own z axis at W_EARTH) must agree
    # with a full astropy transform an hour later to within a few metres at the surface.
    C_start_EN, _ = earth_orientation(EPOCH)
    dt = 3600.0
    C_fast_EN = C_EN_at(C_start_EN, dt)
    C_full_EN, _ = earth_orientation(EPOCH + TimeDelta(dt, format="sec"))

    angle_error = np.linalg.norm(C_fast_EN - C_full_EN, ord=2)
    assert angle_error * 6371e3 < 5.0  # metres at Earth's surface
