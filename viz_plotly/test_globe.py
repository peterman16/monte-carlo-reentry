"""Tests for viz_plotly/globe.py. Skipped when plotly isn't installed."""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("plotly")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from globe import DECIMALS_M, build_figure_3d, build_figure_map, outcomes_to_show, position_E, replay_runs  # noqa: E402
from reentry_mc.monte_carlo import run_batch, sample_params  # noqa: E402
from reentry_mc.geo import R_EARTH  # noqa: E402
from reentry_mc.reentry import Params, simulate  # noqa: E402


def test_replayed_runs_are_the_same_runs_as_the_batch():
    nominal = Params()
    sampler = partial(sample_params, nominal=nominal)
    records = run_batch(4, seed=11, sampler=sampler, nominal_params=nominal)
    replayed = replay_runs(4, 11, sampler, [1, 3])
    assert [result.lat_impact for _, result in replayed] == [records[1].lat_impact, records[3].lat_impact]
    assert [params.dvmag_burn for params, _ in replayed] == [records[1].dvmag_burn, records[3].dvmag_burn]


def test_position_on_the_equator_at_zero_longitude_is_on_the_x_axis():
    x, y, z = position_E(0.0, 0.0, 100e3, exaggeration=1.0)
    assert (x, y, z) == pytest.approx((6471e3, 0.0, 0.0))


def test_figures_have_a_trace_per_outcome():
    nominal = Params()
    outcomes = outcomes_to_show(nominal, seed=3, n=6, n_trajectories=2, failures=False, workers=1)
    fig_map = build_figure_map(outcomes, simulate(nominal))
    fig_3d = build_figure_3d(outcomes, exaggeration=5.0)
    names = {trace.name for trace in fig_map.data}
    assert "nominal impacts" in names
    assert any(trace.name == "nominal trajectories" for trace in fig_3d.data)
    paths = next(trace for trace in fig_3d.data if trace.name == "nominal trajectories")
    radius = np.sqrt(np.asarray(paths.x) ** 2 + np.asarray(paths.y) ** 2 + np.asarray(paths.z) ** 2)
    radius = radius[np.isfinite(radius)]  # NaN rows separate the trajectories
    rounding = np.sqrt(3) * 0.5 * 10.0 ** -DECIMALS_M  # page coordinates are rounded to 10**-DECIMALS_M m
    assert radius.min() >= R_EARTH - rounding
    assert radius.max() <= R_EARTH + 5.0 * nominal.altitude + rounding
