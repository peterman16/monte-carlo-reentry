"""Tests for debris.py: the fragment catalog, breakup dispersions and flying fragments."""
import math
from dataclasses import replace

import numpy as np
import pytest

from debris import (
    ALTITUDE_BREAKUP,
    DVMAG_BREAKUP_MAX,
    FRAGMENT_CLASSES,
    KINETIC_ENERGY_HAZARD,
    VEHICLE_MASS,
    FragmentClass,
    Fragments,
    debris_from_runs,
    fly_breakup,
    fly_breakup_sweep,
    fly_fragments,
    fragment_list,
    hazardous,
    sample_fragment_dispersions,
)
from reentry import Params, earth_at_burn, fly_from, initial_state, simulate

ONE_CLASS = (FragmentClass("whole vehicle", 1, VEHICLE_MASS, Params().beta, 5.0),)


# --- catalog -----------------------------------------------------------------------
def test_surviving_fragments_weigh_less_than_the_vehicle():
    assert sum(c.count * c.mass for c in FRAGMENT_CLASSES) < VEHICLE_MASS


def test_fragment_list_repeats_each_class_by_its_count():
    classes = (FragmentClass("a", 2, 1.0, 10.0, 0.1), FragmentClass("b", 3, 1.0, 10.0, 0.1))
    np.testing.assert_array_equal(fragment_list(classes), [0, 0, 1, 1, 1])


def test_catalog_has_a_class_too_light_to_hurt_anyone():
    # Falling at sea-level terminal velocity sqrt(2 beta g / rho0), some class must land below 15 J.
    g, rho0 = 9.82, Params().rho0
    kinetic_energy = [0.5 * c.mass * 2 * c.beta * g / rho0 for c in FRAGMENT_CLASSES]
    assert min(kinetic_energy) < KINETIC_ENERGY_HAZARD < max(kinetic_energy)


# --- dispersions ---------------------------------------------------------------------
def test_separation_velocities_are_bounded_and_isotropic():
    fragment_class = np.zeros(20000, dtype=int)
    beta, dv_breakup_N = sample_fragment_dispersions(np.random.default_rng(1), fragment_class, ONE_CLASS, 10.0)
    dvmag = np.linalg.norm(dv_breakup_N, axis=0)
    assert dvmag.max() <= 10.0
    assert dvmag.mean() == pytest.approx(5.0, rel=0.02)  # uniform on [0, 10]
    np.testing.assert_allclose((dv_breakup_N / dvmag).mean(axis=1), 0.0, atol=0.02)  # no preferred direction
    assert np.median(beta) == pytest.approx(ONE_CLASS[0].beta, rel=0.02)


# --- flying fragments ------------------------------------------------------------------
def _parent_at(altitude_breakup):
    params = Params()
    earth = earth_at_burn(params)
    parent = fly_from(params, earth, earth.t_tt_burn, initial_state(params), altitude_stop=altitude_breakup)
    return params, earth, parent


def test_one_fragment_like_the_vehicle_lands_where_the_vehicle_lands():
    params, earth, parent = _parent_at(78e3)
    fragments = fly_fragments(params, earth, parent.t_tt_hist[-1], parent.x_reentry_hist[:, -1],
                              np.array([params.beta]), np.zeros((3, 1)), np.array([0]), ONE_CLASS)
    intact = simulate(params)
    assert fragments.impacted[0]
    assert np.hypot(fragments.lat[0] - intact.lat_impact, (fragments.lon[0] - intact.lon_impact)
                    * math.cos(intact.lat_impact)) * 6371e3 < 50.0  # m
    assert fragments.kinetic_energy[0] == pytest.approx(0.5 * VEHICLE_MASS * intact.vmag_impact_BE__dE**2, rel=1e-3)


def test_lighter_fragments_fall_short_of_heavier_ones():
    params, earth, parent = _parent_at(78e3)
    classes = (FragmentClass("light", 1, 1.0, 20.0, 0.05), FragmentClass("heavy", 1, 100.0, 600.0, 0.17))
    fragments = fly_fragments(params, earth, parent.t_tt_hist[-1], parent.x_reentry_hist[:, -1],
                              np.array([20.0, 600.0]), np.zeros((3, 2)), np.array([0, 1]), classes)
    intact = simulate(params)
    distance = np.arccos(np.sin(fragments.lat) * math.sin(parent.lat_impact)
                         + np.cos(fragments.lat) * math.cos(parent.lat_impact)
                         * np.cos(fragments.lon - parent.lon_impact))
    assert distance[0] < distance[1]  # light one lands closer to the breakup point
    assert intact.impacted


def test_hazardous_means_enough_energy_or_still_in_orbit():
    fragments = Fragments(fragment_class=np.zeros(3, dtype=int), impacted=np.array([True, True, False]),
                          lat=np.array([0.0, 0.0, np.nan]), lon=np.array([0.0, 0.0, np.nan]),
                          kinetic_energy=np.array([KINETIC_ENERGY_HAZARD - 1, KINETIC_ENERGY_HAZARD, np.nan]))
    np.testing.assert_array_equal(hazardous(fragments), [False, True, True])


# --- whole breakups ----------------------------------------------------------------------
def test_breakup_happens_in_the_sampled_altitude_band_and_every_fragment_lands():
    run = fly_breakup(np.random.default_rng(3), Params())
    assert run.broke_up
    assert ALTITUDE_BREAKUP[0] <= run.altitude_breakup <= ALTITUDE_BREAKUP[1]
    assert len(run.fragments.lat) == sum(c.count for c in FRAGMENT_CLASSES)
    assert run.fragments.impacted.all()


def test_breakup_is_reproducible_from_its_seed():
    a = fly_breakup(np.random.default_rng(5), Params())
    b = fly_breakup(np.random.default_rng(5), Params())
    np.testing.assert_array_equal(a.fragments.lat, b.fragments.lat)


def test_sweep_breaks_up_early_before_the_natural_breakup_and_naturally_after():
    nominal = Params()
    dt_breakups = np.array([1500.0, 1e6])  # well before reaching 72-84 km, and long after
    early, late = fly_breakup_sweep(np.random.default_rng(2), nominal, dt_breakups)
    assert not early.natural and early.dt_breakup == pytest.approx(1500.0)
    assert early.altitude_breakup > ALTITUDE_BREAKUP[1]
    assert late.natural
    assert ALTITUDE_BREAKUP[0] <= late.altitude_breakup <= ALTITUDE_BREAKUP[1]


def test_sweep_uses_the_explosive_separation_speed_only_for_early_breakups():
    nominal = replace(Params(), dt_max=4 * 3600.0)
    early, = fly_breakup_sweep(np.random.default_rng(4), nominal, np.array([1500.0]))
    assert early.dvmag_breakup_max > DVMAG_BREAKUP_MAX


def test_debris_flattens_runs_and_numbers_them():
    runs = [fly_breakup(np.random.default_rng(k), Params()) for k in range(2)]
    debris = debris_from_runs(runs)
    n_fragments = sum(c.count for c in FRAGMENT_CLASSES)
    assert debris.n_runs == 2
    np.testing.assert_array_equal(debris.run, np.repeat([0, 1], n_fragments))
    np.testing.assert_array_equal(debris.lat[n_fragments:], runs[1].fragments.lat)
