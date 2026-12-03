"""Solve raan and arglat_burn so the nominal impact lands on a chosen point.

Two unknowns (where the orbit plane sits, and where on the orbit the burn
happens) for two targets (impact latitude and longitude). Uses the current
Params defaults for everything else, including epoch_burn.

Run from the project root:
    python tools/target_impact.py                     Point Nemo
    python tools/target_impact.py --lat -45 --lon -150

Copy the printed values into the Params defaults in reentry.py.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reentry import R_EARTH, Params, simulate  # noqa: E402

POINT_NEMO_LAT_DEG = -48.8767
POINT_NEMO_LON_DEG = -123.3933


def unit_vector_E(lat: float, lon: float) -> np.ndarray:
    return np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])


def miss_vector(angles: np.ndarray, params: Params, u_target_E: np.ndarray) -> np.ndarray:
    """Impact minus target on the unit sphere, in metres: zero when on target."""
    result = simulate(replace(params, raan=angles[0], arglat_burn=angles[1]))
    u_impact_E = result.r_impact_BE_E / np.linalg.norm(result.r_impact_BE_E)
    return R_EARTH * (u_impact_E - u_target_E)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=POINT_NEMO_LAT_DEG, help="target latitude [deg]")
    parser.add_argument("--lon", type=float, default=POINT_NEMO_LON_DEG, help="target longitude [deg]")
    args = parser.parse_args(argv)

    params = Params()
    u_target_E = unit_vector_E(math.radians(args.lat), math.radians(args.lon))
    angles_start = np.array([params.raan, params.arglat_burn])
    solution = least_squares(miss_vector, angles_start, args=(params, u_target_E), x_scale=0.1, xtol=1e-12)

    miss = np.linalg.norm(miss_vector(solution.x, params, u_target_E))
    print(f"raan        = math.radians({math.degrees(solution.x[0]):.6f})")
    print(f"arglat_burn = math.radians({math.degrees(solution.x[1]):.6f})")
    print(f"miss distance: {miss:.1f} m")
    return 0 if miss < 100.0 else 1


if __name__ == "__main__":
    sys.exit(main())
