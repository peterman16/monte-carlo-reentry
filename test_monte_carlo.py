"""Tests for monte_carlo.py, at its seams:
run_batch(n, seed, sampler), summarize(records), sample_params(rng),
footprint_offsets(...) and containment_ellipse(...).
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from monte_carlo import (
    SIGMA_BURN_ANGLE,
    SIGMA_BURN_ANGLE_OOP,
    SIGMA_DT_BURN_OFFSET,
    SIGMA_DVMAG_BURN,
    Record,
    containment_ellipse,
    footprint_offsets,
    run_batch,
    sample_params,
    summarize,
)
from reentry import R_EARTH, Params, simulate


def nominal_sampler(rng):
    return Params()


def dv_only_sampler(rng):
    """A small stand-in sampler so the harness tests don't depend on sample_params."""
    return Params(dvmag_burn=100.0 + rng.normal(0.0, 1.0))


# --- run_batch ---------------------------------------------------------------
def test_constant_sampler_gives_n_identical_nominal_records():
    records = run_batch(3, seed=0, sampler=nominal_sampler)
    nominal = simulate(Params())

    assert len(records) == 3
    for record in records:
        assert record.impacted
        assert record.dvmag_burn == 100.0
        assert record.downrange == nominal.downrange
        assert record.dt_flight == nominal.dt_flight
        assert record.peak_decel_g0 == nominal.peak_decel_g0
        assert record.lat_impact == nominal.lat_impact
        # The nominal run lands exactly on the footprint origin.
        assert math.hypot(record.east, record.north) < 1e-6
        assert math.hypot(record.along_track, record.cross_track) < 1e-6


def test_same_seed_gives_identical_batches():
    assert run_batch(4, seed=7, sampler=dv_only_sampler) == run_batch(4, seed=7, sampler=dv_only_sampler)


def test_different_seeds_give_different_batches():
    a = run_batch(4, seed=1, sampler=dv_only_sampler)
    b = run_batch(4, seed=2, sampler=dv_only_sampler)

    assert [r.downrange for r in a] != [r.downrange for r in b]


def test_records_carry_the_sampled_inputs():
    records = run_batch(3, seed=3, sampler=dv_only_sampler)
    streams = np.random.SeedSequence(3).spawn(3)  # one random stream per run
    expected_dv = [dv_only_sampler(np.random.default_rng(stream)).dvmag_burn for stream in streams]

    assert [r.dvmag_burn for r in records] == expected_dv


def test_parallel_batch_matches_serial_batch_run_for_run():
    serial = run_batch(5, seed=9, sampler=sample_params, workers=1)
    parallel = run_batch(5, seed=9, sampler=sample_params, workers=2)
    assert parallel == serial


def test_burn_magnitude_error_moves_impact_along_track_not_across():
    records = run_batch(6, seed=11, sampler=dv_only_sampler)

    for record in records:
        assert abs(record.cross_track) < 0.05 * abs(record.along_track) + 1e3


# --- footprint_offsets ---------------------------------------------------------
def destination(lat, lon, bearing, distance):
    """Point reached from (lat, lon) along a great circle (standard spherical formula)."""
    d = distance / R_EARTH
    lat2 = math.asin(math.sin(lat) * math.cos(d) + math.cos(lat) * math.sin(d) * math.cos(bearing))
    lon2 = lon + math.atan2(math.sin(bearing) * math.sin(d) * math.cos(lat), math.cos(d) - math.sin(lat) * math.sin(lat2))
    return R_EARTH * np.array([math.cos(lat2) * math.cos(lon2), math.cos(lat2) * math.sin(lon2), math.sin(lat2)])


@pytest.mark.parametrize("bearing_deg", [0.0, 90.0, 200.0, -45.0])
def test_footprint_offsets_measure_ground_distance_and_bearing(bearing_deg):
    nominal = simulate(Params())
    bearing, distance = math.radians(bearing_deg), 300e3
    r_impact_BE_E = destination(nominal.lat_impact, nominal.lon_impact, bearing, distance)

    east, north, along, cross = footprint_offsets(r_impact_BE_E, nominal)

    assert east == pytest.approx(distance * math.sin(bearing), abs=1.0)
    assert north == pytest.approx(distance * math.cos(bearing), abs=1.0)
    assert along == pytest.approx(distance * math.cos(bearing - nominal.azimuth_impact), abs=1.0)
    assert cross == pytest.approx(distance * math.sin(bearing - nominal.azimuth_impact), abs=1.0)


# --- containment_ellipse --------------------------------------------------------
def test_containment_ellipse_for_known_normal_samples():
    # Known answer: for a 2D normal with sigmas (400 km, 20 km) along the axes,
    # the 97% ellipse has semi-axes sigma * sqrt(-2 ln 0.03) = sigma * 2.648.
    rng = np.random.default_rng(0)
    along = rng.normal(5e3, 400e3, 20000)
    cross = rng.normal(-2e3, 20e3, 20000)

    ell = containment_ellipse(along, cross, p=0.97)

    k = math.sqrt(-2 * math.log(0.03))
    assert ell.center_along == pytest.approx(5e3, abs=10e3)
    assert ell.semi_major == pytest.approx(k * 400e3, rel=0.03)
    assert ell.semi_minor == pytest.approx(k * 20e3, rel=0.03)
    assert abs(math.sin(ell.angle)) < 0.01  # major axis along-track
    assert ell.p_empirical == pytest.approx(0.97, abs=0.005)


# --- summarize ---------------------------------------------------------------
def make_record(downrange, peak_decel_g0=8.0, impacted=True, along_track=None, cross_track=0.0):
    return Record(
        dvmag_burn=100.0,
        burn_angle=0.0,
        burn_angle_oop=0.0,
        dt_burn_offset=0.0,
        beta=300.0,
        density_factor=1.0,
        impacted=impacted,
        downrange=downrange,
        dt_flight=2600.0,
        peak_decel_g0=peak_decel_g0,
        lat_impact=0.0,
        lon_impact=0.0,
        east=0.0,
        north=0.0,
        along_track=downrange if along_track is None else along_track,
        cross_track=cross_track,
    )


def records_1_to_100():
    # Cross-track spread so the containment ellipse is well defined.
    return [make_record(float(k), cross_track=float(k % 7)) for k in range(1, 101)]


def test_summarize_known_answers_for_1_to_100():
    summary = summarize(records_1_to_100())
    stats = summary.downrange

    assert summary.n_runs == 100
    assert summary.n_impacted == 100
    assert stats.mean == pytest.approx(50.5)
    # Sample standard deviation of 1..100: sqrt(100 * 101 / 12) = 29.0115
    assert stats.std == pytest.approx(math.sqrt(100 * 101 / 12))
    # Linear-interpolated percentiles: position p/100 * 99 into the sorted values
    # (1-based value = 1 + position): 0.135% -> 1.13365, 99.865% -> 99.86635
    assert stats.p_low == pytest.approx(1.13365)
    assert stats.p_high == pytest.approx(99.86635)
    assert summary.along_track.mean == pytest.approx(50.5)


def test_summarize_excludes_runs_that_did_not_impact():
    records = records_1_to_100()[:3] + [make_record(1e9, impacted=False)]
    summary = summarize(records)

    assert summary.n_runs == 4
    assert summary.n_impacted == 3
    assert summary.downrange.mean == pytest.approx(2.0)


def test_summarize_reports_peak_deceleration_too():
    records = [make_record(float(k), peak_decel_g0=g, cross_track=c) for k, g, c in ((1, 6.0, 0.0), (2, 8.0, 1.0), (3, 10.0, 3.0))]
    summary = summarize(records)

    assert summary.peak_decel_g0.mean == pytest.approx(8.0)
    assert summary.peak_decel_g0.std == pytest.approx(2.0)


# --- sample_params -------------------------------------------------------------
def draws(n, seed=0):
    rng = np.random.default_rng(seed)
    return [sample_params(rng) for _ in range(n)]


DISPERSED = dict(dvmag_burn=0.0, burn_angle=0.0, burn_angle_oop=0.0, dt_burn_offset=0.0, beta=0.0, density_factor=0.0)


def test_sample_params_returns_params_with_only_the_six_inputs_dispersed():
    nominal = Params()
    for params in draws(5):
        assert isinstance(params, Params)
        assert replace(params, **DISPERSED) == replace(nominal, **DISPERSED)


def test_sample_params_values_are_in_sensible_ranges():
    for params in draws(2000):
        assert abs(params.dvmag_burn - 100.0) < 6 * SIGMA_DVMAG_BURN
        assert abs(params.burn_angle) < 6 * SIGMA_BURN_ANGLE  # radians, not degrees
        assert abs(params.burn_angle_oop) < 6 * SIGMA_BURN_ANGLE_OOP
        assert abs(params.dt_burn_offset) < 6 * SIGMA_DT_BURN_OFFSET
        assert params.beta > 0
        assert params.density_factor > 0


def test_sample_params_spread_matches_the_sigmas():
    sample = draws(4000)
    dv = np.array([p.dvmag_burn for p in sample])
    angle = np.array([p.burn_angle for p in sample])
    angle_oop = np.array([p.burn_angle_oop for p in sample])
    dt_offset = np.array([p.dt_burn_offset for p in sample])
    ln_beta = np.log([p.beta for p in sample])
    ln_density = np.log([p.density_factor for p in sample])

    assert dv.mean() == pytest.approx(100.0, abs=0.1)
    assert dv.std() == pytest.approx(SIGMA_DVMAG_BURN, rel=0.1)
    assert angle.std() == pytest.approx(SIGMA_BURN_ANGLE, rel=0.1)
    assert angle_oop.std() == pytest.approx(SIGMA_BURN_ANGLE_OOP, rel=0.1)
    assert dt_offset.std() == pytest.approx(SIGMA_DT_BURN_OFFSET, rel=0.1)
    # Lognormal: the log of the value is normal, centered on log(median).
    assert np.exp(np.median(ln_beta)) == pytest.approx(300.0, rel=0.02)
    assert ln_beta.std() == pytest.approx(0.1, rel=0.1)
    assert np.exp(np.median(ln_density)) == pytest.approx(1.0, rel=0.03)
    assert ln_density.std() == pytest.approx(0.2, rel=0.1)


def test_sample_params_is_reproducible_for_a_seed():
    assert draws(10, seed=5) == draws(10, seed=5)
