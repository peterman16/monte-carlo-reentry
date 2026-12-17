"""Solve raan and arglat_burn so the nominal impact lands on a chosen point.

Two unknowns (where the orbit plane sits, and where on the orbit the burn
happens) for two targets (impact latitude and longitude). Everything else in
the starting Params, including epoch_burn, is kept.

Used by target_impact.py (reentry-target: prints values for the reentry.py defaults) and
by reentry-mc --target (retargets one batch without editing defaults).
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from reentry_mc.geo import R_EARTH
from reentry_mc.reentry import Params, simulate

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


def _arrives_ascending(params: Params) -> bool:
    """True if the nominal arrives heading north of east-west (the ascending half of the orbit)."""
    return math.cos(simulate(params).azimuth_impact) > 0


def params_for_target_arg(target_deg) -> Params | None:
    """Params() aimed at a --target LAT LON [deg] (Params() itself if None); None, with a message, if out of reach."""
    if target_deg is None:
        return Params()
    params, miss = target_params(math.radians(target_deg[0]), math.radians(target_deg[1]))
    if miss > MISS_TOLERANCE:
        print(f"Could not reach the target: closest nominal impact misses by {miss / 1e3:,.1f} km")
        return None
    return params


def target_params(lat_target: float, lon_target: float, params: Params | None = None,
                  ascending: bool | None = None) -> tuple[Params, float]:
    """Params whose nominal impact lands on (lat_target, lon_target) [rad], and the miss [m].

    Only raan and arglat_burn change; everything else comes from params (default
    Params()). Most points can be reached on two passes: arriving heading
    north-east-ish (ascending) or south-east-ish (descending). ascending=None takes
    whichever the search finds from params' own angles; True or False insists on
    one, trying other starting angles until it is found. The target must be
    reachable: its latitude within the orbit inclination.
    """
    params = Params() if params is None else params
    u_target_E = unit_vector_E(lat_target, lon_target)
    starts = [np.array([params.raan, params.arglat_burn])]
    starts += [np.radians([raan, arglat]) for raan in range(0, 360, 30) for arglat in range(0, 360, 30)]
    best: tuple[Params, float] | None = None
    for angles_start in starts:
        solution = least_squares(miss_vector, angles_start, args=(params, u_target_E), x_scale=0.1, xtol=1e-12)
        candidate = replace(params, raan=float(solution.x[0]), arglat_burn=float(solution.x[1]))
        miss = float(np.linalg.norm(miss_vector(solution.x, params, u_target_E)))
        if ascending is not None and _arrives_ascending(candidate) != ascending:
            continue
        if best is None or miss < best[1]:
            best = (candidate, miss)
        if miss <= MISS_TOLERANCE:
            break
    if best is None:
        raise ValueError("no solution arrives on the requested pass")
    return best
