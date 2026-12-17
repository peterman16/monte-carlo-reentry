"""Tests for targeting.py: aiming the nominal impact, on a chosen pass."""
import math
from dataclasses import replace

import pytest

from reentry_mc.reentry import Params, simulate
from reentry_mc.targeting import MISS_TOLERANCE, target_params

TARGET_LAT, TARGET_LON = math.radians(30.5), math.radians(-77.0)  # Atlantic, off Florida


@pytest.mark.parametrize("ascending", [True, False])
def test_target_is_reached_on_the_chosen_pass(ascending):
    params, miss = target_params(TARGET_LAT, TARGET_LON, ascending=ascending)
    result = simulate(params)
    assert miss < MISS_TOLERANCE
    # Ascending: arriving with a northward heading component.
    assert (math.cos(result.azimuth_impact) > 0) == ascending


def test_other_inputs_of_the_starting_params_are_kept():
    start = replace(Params(), dvmag_burn=200.0, altitude=350e3)
    params, miss = target_params(TARGET_LAT, TARGET_LON, params=start)
    assert miss < MISS_TOLERANCE
    assert (params.dvmag_burn, params.altitude) == (200.0, 350e3)
