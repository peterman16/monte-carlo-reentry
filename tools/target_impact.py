"""Print raan and arglat_burn that put the nominal impact on a chosen point.

Run from the project root:
    python tools/target_impact.py                     Point Nemo
    python tools/target_impact.py --lat -45 --lon -150

Copy the printed values into the Params defaults in reentry.py.
To fly one batch somewhere else without editing defaults, use
    python monte_carlo.py --target LAT LON
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from targeting import MISS_TOLERANCE, POINT_NEMO_LAT_DEG, POINT_NEMO_LON_DEG, target_params  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=POINT_NEMO_LAT_DEG, help="target latitude [deg]")
    parser.add_argument("--lon", type=float, default=POINT_NEMO_LON_DEG, help="target longitude [deg]")
    args = parser.parse_args(argv)

    params, miss = target_params(math.radians(args.lat), math.radians(args.lon))
    print(f"raan        = math.radians({math.degrees(params.raan):.6f})")
    print(f"arglat_burn = math.radians({math.degrees(params.arglat_burn):.6f})")
    print(f"miss distance: {miss:.1f} m")
    return 0 if miss < MISS_TOLERANCE else 1


if __name__ == "__main__":
    sys.exit(main())
