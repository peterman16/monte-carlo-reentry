"""Tests for viz_plotly/breakup_sweep.py. Skipped when plotly isn't installed."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("plotly")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from breakup_sweep import TARGET_DEG, build_animation, scenario, sweep_frames  # noqa: E402
from reentry_mc.population import PopulationGrid  # noqa: E402
from reentry_mc.reentry import simulate  # noqa: E402
from reentry_mc.targeting import MISS_TOLERANCE  # noqa: E402

DEG = math.radians(1.0)


@pytest.fixture(scope="module")
def setup():
    params, miss = scenario(math.radians(TARGET_DEG[0]), math.radians(TARGET_DEG[1]), 200.0)
    nominal = simulate(params)
    grid = PopulationGrid(np.full((180, 360), 1e3), -90 * DEG, -180 * DEG, DEG)
    return params, miss, nominal, sweep_frames(params, nominal, grid, n=3, n_times=2, seed=1)


def test_scenario_lands_on_target_arriving_from_the_gulf(setup):
    params, miss, nominal, _ = setup
    assert miss < MISS_TOLERANCE
    assert math.cos(nominal.azimuth_impact) > 0  # ascending: heading north-east
    assert params.dvmag_burn == 200.0


def test_one_frame_per_breakup_time_plus_the_natural_breakup(setup):
    _, _, nominal, frames = setup
    assert [frame.natural for frame in frames] == [False, False, True]
    assert frames[0].dt_breakup < frames[1].dt_breakup < frames[2].dt_breakup
    assert frames[0].altitude > frames[1].altitude > 70e3


def test_animation_has_a_slider_step_per_frame_and_moves_the_vehicle(setup):
    _, _, nominal, frames = setup
    fig = build_animation(frames, nominal)
    assert len(fig.frames) == len(frames) == len(fig.layout.sliders[0].steps)
    vehicle = [frame.data[1] for frame in fig.frames]
    assert vehicle[0].lon != vehicle[1].lon
