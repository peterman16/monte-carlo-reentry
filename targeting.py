"""Solve raan and arglat_burn so the nominal impact lands on a chosen point.

Two unknowns (where the orbit plane sits, and where on the orbit the burn
happens) for two targets (impact latitude and longitude). Everything else in
the starting Params, including epoch_burn, is kept.

Used by tools/target_impact.py (prints values for the reentry.py defaults) and
by monte_carlo.py --target (retargets one batch without editing defaults).
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from geo import R_EARTH
from reentry import Params, simulate

POINT_NEMO_LAT_DEG = -48.8767
POINT_NEMO_LON_DEG = -123.3933
MISS_TOLERANCE = 100.0  # largest miss distance accepted as on target [m]


def unit_vector_E(lat: float, lon: float) -> np.ndarray:
    return np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])


def miss_vector(angles: np.ndarray, params: Params, u_target_E: np.ndarray) -> np.ndarray:
    """Impact minus target on the unit sphere, in metres: zero when on target."""
    result = simulate(replace(params, raan=angles[0], arglat_burn=angles[1]))
    u_impact_E = result.r_impact_BE_E / np.linalg.norm(result.r_impact_BE_E)
    return R_EARTH * (u_impact_E - u_target_E)


def target_params(lat_target: float, lon_target: float) -> tuple[Params, float]:
    """Params whose nominal impact lands on (lat_target, lon_target) [rad], and the miss [m].

    Starts the search from the Params() defaults. The target must be reachable:
    its latitude within the orbit inclination.
    """
    params = Params()
    u_target_E = unit_vector_E(lat_target, lon_target)
    angles_start = np.array([params.raan, params.arglat_burn])
    solution = least_squares(miss_vector, angles_start, args=(params, u_target_E), x_scale=0.1, xtol=1e-12)
    miss = float(np.linalg.norm(miss_vector(solution.x, params, u_target_E)))
    return replace(params, raan=float(solution.x[0]), arglat_burn=float(solution.x[1])), miss
