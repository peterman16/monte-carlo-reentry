"""Tests for monte_carlo.py, at its agreed seams:
run_batch(n, seed, sampler), summarize(records) and sample_params(rng).

The sample_params tests stay red until you write sample_params.
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from monte_carlo import (
    SIGMA_BURN_ANGLE,
    SIGMA_DVMAG_BURN,
    Record,
    run_batch,
    sample_params,
    summarize,
)
from reentry import Params, simulate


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


def test_same_seed_gives_identical_batches():
    assert run_batch(4, seed=7, sampler=dv_only_sampler) == run_batch(4, seed=7, sampler=dv_only_sampler)


def test_different_seeds_give_different_batches():
    a = run_batch(4, seed=1, sampler=dv_only_sampler)
    b = run_batch(4, seed=2, sampler=dv_only_sampler)

    assert [r.downrange for r in a] != [r.downrange for r in b]


def test_records_carry_the_sampled_inputs():
    records = run_batch(3, seed=3, sampler=dv_only_sampler)
    rng = np.random.default_rng(3)
    expected_dv = [dv_only_sampler(rng).dvmag_burn for _ in range(3)]

    assert [r.dvmag_burn for r in records] == expected_dv


# --- summarize ---------------------------------------------------------------
def make_record(downrange, peak_decel_g0=8.0, impacted=True):
    return Record(
        dvmag_burn=100.0,
        burn_angle=0.0,
        beta=300.0,
        density_factor=1.0,
        impacted=impacted,
        downrange=downrange,
        dt_flight=2600.0,
        peak_decel_g0=peak_decel_g0,
    )


def test_summarize_known_answers_for_1_to_100():
    summary = summarize([make_record(float(k)) for k in range(1, 101)])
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


def test_summarize_excludes_runs_that_did_not_impact():
    records = [make_record(10.0), make_record(20.0), make_record(1e9, impacted=False)]
    summary = summarize(records)

    assert summary.n_runs == 3
    assert summary.n_impacted == 2
    assert summary.downrange.mean == pytest.approx(15.0)


def test_summarize_reports_peak_deceleration_too():
    summary = summarize([make_record(1.0, peak_decel_g0=g) for g in (6.0, 8.0, 10.0)])

    assert summary.peak_decel_g0.mean == pytest.approx(8.0)
    assert summary.peak_decel_g0.std == pytest.approx(2.0)


# --- sample_params (yours) ---------------------------------------------------
def draws(n, seed=0):
    rng = np.random.default_rng(seed)
    return [sample_params(rng) for _ in range(n)]


def test_sample_params_returns_params_with_only_the_four_inputs_dispersed():
    nominal = Params()
    for params in draws(5):
        assert isinstance(params, Params)
        fixed = replace(params, dvmag_burn=0.0, burn_angle=0.0, beta=0.0, density_factor=0.0)
        assert fixed == replace(nominal, dvmag_burn=0.0, burn_angle=0.0, beta=0.0, density_factor=0.0)


def test_sample_params_values_are_in_sensible_ranges():
    for params in draws(2000):
        assert abs(params.dvmag_burn - 100.0) < 6 * SIGMA_DVMAG_BURN
        assert abs(params.burn_angle) < 6 * SIGMA_BURN_ANGLE  # radians, not degrees
        assert params.beta > 0
        assert params.density_factor > 0


def test_sample_params_spread_matches_the_sigmas():
    sample = draws(4000)
    dv = np.array([p.dvmag_burn for p in sample])
    angle = np.array([p.burn_angle for p in sample])
    ln_beta = np.log([p.beta for p in sample])
    ln_density = np.log([p.density_factor for p in sample])

    assert dv.mean() == pytest.approx(100.0, abs=0.1)
    assert dv.std() == pytest.approx(SIGMA_DVMAG_BURN, rel=0.1)
    assert angle.std() == pytest.approx(SIGMA_BURN_ANGLE, rel=0.1)
    # Lognormal: the log of the value is normal, centered on log(median).
    assert np.exp(np.median(ln_beta)) == pytest.approx(300.0, rel=0.02)
    assert ln_beta.std() == pytest.approx(0.1, rel=0.1)
    assert np.exp(np.median(ln_density)) == pytest.approx(1.0, rel=0.03)
    assert ln_density.std() == pytest.approx(0.2, rel=0.1)


def test_sample_params_is_reproducible_for_a_seed():
    assert draws(10, seed=5) == draws(10, seed=5)
