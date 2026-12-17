"""Tests for viz_cesium/export_sweep.py: the data the Cesium page draws."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_sweep import OUTLINE_POINTS, TARGET_DEG, aligned, scenario, sweep_data  # noqa: E402
from reentry_mc.population import PopulationGrid  # noqa: E402
from reentry_mc.reentry import simulate  # noqa: E402

DEG = math.radians(1.0)


def test_aligned_undoes_a_rolled_outline():
    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    previous = np.column_stack((np.cos(theta), 0.3 * np.sin(theta)))
    np.testing.assert_allclose(aligned(np.roll(previous, 17, axis=0), previous), previous)


@pytest.fixture(scope="module")
def data():
    params, _ = scenario(math.radians(TARGET_DEG[0]), math.radians(TARGET_DEG[1]), 200.0)
    nominal = simulate(params)
    grid = PopulationGrid(np.full((180, 360), 1e3), -90 * DEG, -180 * DEG, DEG)
    return sweep_data(params, nominal, grid, n=3, n_times=3, seed=1), nominal


def test_frames_are_in_time_order_and_end_with_the_natural_breakup(data):
    sweep, _ = data
    frames = sweep["frames"]
    times = [frame["t"] for frame in frames]
    assert times == sorted(times) and len(set(times)) == len(times)
    assert [frame["natural"] for frame in frames] == [False, False, False, True]


def test_outlines_have_one_size_so_the_page_can_morph_them(data):
    sweep, _ = data
    assert {len(frame["outline"]) for frame in sweep["frames"] if frame["outline"]} == {OUTLINE_POINTS}


def test_vehicle_samples_run_from_the_burn_to_the_impact(data):
    sweep, nominal = data
    vehicle = sweep["vehicle"]
    assert vehicle["t"][0] == 0.0 and vehicle["t"][-1] == pytest.approx(nominal.dt_flight, abs=0.01)
    assert vehicle["altitude"][-1] == pytest.approx(0.0, abs=1.0)
    assert sweep["meta"]["epoch_burn_utc"].endswith("Z")


def test_another_burn_epoch_still_reaches_the_target():
    from astropy.time import Time
    from reentry_mc.targeting import MISS_TOLERANCE

    epoch_burn = Time("2026-12-02T15:00:00", scale="utc")
    params, miss = scenario(math.radians(TARGET_DEG[0]), math.radians(TARGET_DEG[1]), 200.0, epoch_burn)
    assert params.epoch_burn == epoch_burn
    assert miss < MISS_TOLERANCE
