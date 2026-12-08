"""Export the early-breakup sweep for the CesiumJS page in viz_cesium/web/.

Self-contained and optional, like viz_plotly/: it imports the simulation, nothing
imports it, and deleting viz_cesium/ removes it. The scenario constants are copied
from viz_plotly/breakup_sweep.py on purpose, so either folder can go on its own.

Writes viz_cesium/web/sweep_data.js (window.SWEEP = {...}), holding:
  vehicle  the nominal flight: seconds after the burn, lon/lat [deg], altitude [m]
  frames   per breakup time: the vehicle there, the hazardous debris of n dispersed
           flights broken up then, the 97% ellipse outline and E_c given breakup;
           the last frame is the natural breakup at 72-84 km

Latitudes are the model's geocentric latitudes on a sphere, shown by Cesium as
geodetic on WGS-84: up to 0.19 deg (about 20 km) of offset against the imagery,
the same for every object, so the picture stays self-consistent.

Run from the project root:
    python viz_cesium/export_sweep.py                    200 breakup times, 30 flights each (about 4 min)
    python viz_cesium/export_sweep.py --frames 60 --n 10  quick look
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.time import Time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the project root
from breakup import POPULATION_PATH, assess_debris_risk, ellipse_outline_lat_lon, run_sweep, sweep_times  # noqa: E402
from debris import debris_from_runs, run_breakup_batch  # noqa: E402
from geo import along_cross_from_ls, ls_offsets  # noqa: E402
from monte_carlo import Ellipse, containment_ellipse  # noqa: E402
from population import PopulationGrid, load_gpw_asc  # noqa: E402
from reentry import Params, Result, simulate  # noqa: E402
from targeting import MISS_TOLERANCE, target_params  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "web" / "sweep_data.js"
# Atlantic, 500 km east-north-east of St. Augustine, Florida: as close as the natural-breakup
# ellipse allows, whose uprange tip stays about 50 km off the Florida coast.
TARGET_DEG = (31.4, -76.4)
DVMAG_BURN = 200.0  # deorbit burn, twice the reentry.py default: steeper entry, shorter debris tail [m/s]
VEHICLE_DT = 10.0  # spacing of the vehicle samples (Cesium interpolates between them) [s]
OUTLINE_POINTS = 96  # points around each ellipse
DECIMALS_DEG = 4  # about 10 m


def scenario(lat_target: float, lon_target: float, dvmag_burn: float,
             epoch_burn: Time | None = None) -> tuple[Params, float]:
    """Nominal Params landing on the target on the ascending pass (from the Gulf), and the miss [m].

    epoch_burn moves the burn (and with it the sunlight on the page); None keeps the
    reentry.py default.
    """
    params = replace(Params(), dvmag_burn=dvmag_burn)
    if epoch_burn is not None:
        params = replace(params, epoch_burn=epoch_burn)
    return target_params(lat_target, lon_target, params, ascending=True)


def _ellipse_of(lat: np.ndarray, lon: np.ndarray, nominal: Result) -> Ellipse | None:
    if len(lat) < 3:
        return None
    east, north = ls_offsets(lat, lon, nominal.lat_impact, nominal.lon_impact)
    return containment_ellipse(*along_cross_from_ls(east, north, nominal.azimuth_impact))


def aligned(outline: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    """outline (n, 2), rolled so its points line up with previous'.

    The page morphs one ellipse into the next point by point. An ellipse's angle
    is only defined within +-90 deg, so consecutive outlines can start at opposite
    ends; rolling to the closest match keeps the morph from turning inside out.
    """
    if previous is None or len(previous) != len(outline):
        return outline
    shifts = [np.sum((np.roll(outline, k, axis=0) - previous) ** 2) for k in range(len(outline))]
    return np.roll(outline, int(np.argmin(shifts)), axis=0)


def _round(values) -> list:
    return np.round(np.asarray(values, dtype=float), DECIMALS_DEG).tolist()


def _frame(dt_breakup, altitude, lat_vehicle, lon_vehicle, natural, risk, lat_debris, lon_debris, fraction_landed,
           ellipse, nominal, previous_outline) -> tuple[dict, np.ndarray | None]:
    outline = None
    if ellipse is not None:
        lat_e, lon_e = ellipse_outline_lat_lon(ellipse, nominal, OUTLINE_POINTS + 1)
        outline = aligned(np.degrees(np.column_stack((lon_e[:-1], lat_e[:-1]))), previous_outline)
    frame = {
        "t": round(float(dt_breakup), 2),
        "natural": bool(natural),
        "altitude": round(float(altitude)),
        "lon": round(math.degrees(lon_vehicle), DECIMALS_DEG),
        "lat": round(math.degrees(lat_vehicle), DECIMALS_DEG),
        "ec": float(f"{risk.expected_casualties:.3g}"),
        "ec_se": float(f"{risk.expected_casualties_se:.2g}"),
        "landed": round(float(fraction_landed), 3),
        "axes_km": None if ellipse is None else [round(2 * ellipse.semi_major / 1e3), round(2 * ellipse.semi_minor / 1e3)],
        "outline": None if outline is None else _round(outline),
        "debris_lon": _round(np.degrees(lon_debris)),
        "debris_lat": _round(np.degrees(lat_debris)),
    }
    return frame, outline


def sweep_data(nominal_params: Params, nominal: Result, grid: PopulationGrid, n: int, n_times: int,
               seed: int) -> dict:
    """Everything the page draws, as plain JSON-able values."""
    sweep = run_sweep(nominal_params, nominal, grid, n, n_times, [seed, 1], workers=1)
    frames, outline = [], None
    for p in sweep.points:
        frame, outline = _frame(p.dt_breakup, p.altitude, p.lat_vehicle, p.lon_vehicle, False, p.risk, p.lat_debris,
                                p.lon_debris, p.fraction_landed, p.ellipse, nominal, outline)
        frames.append(frame)

    runs = run_breakup_batch(n, seed, nominal_params)
    debris = debris_from_runs(runs)
    natural = assess_debris_risk(debris, grid, nominal, nominal_params.i, individual=False, region=False)
    landed = debris.hazardous & debris.impacted
    _, track = sweep_times(nominal_params, 1)  # down to 78 km, the middle of the natural breakup band
    # Mean natural breakup time, kept after the last early frame so frame times increase.
    dt_natural = max(float(np.mean([run.dt_breakup for run in runs if run.broke_up])), frames[-1]["t"] + VEHICLE_DT)
    frame, _ = _frame(dt_natural, track.altitude_hist[-1], track.lat_hist[-1], track.lon_hist[-1], True, natural,
                      debris.lat[landed], debris.lon[landed],
                      np.count_nonzero(landed) / max(np.count_nonzero(debris.hazardous), 1),
                      _ellipse_of(debris.lat[landed], debris.lon[landed], nominal), nominal, outline)
    frames.append(frame)

    dt_hist = nominal.t_tt_hist - nominal.t_tt_hist[0]
    keep = np.unique(np.concatenate((np.flatnonzero(np.isclose(np.mod(dt_hist, VEHICLE_DT), 0.0)),
                                     [len(dt_hist) - 1])))
    epoch_burn = nominal_params.epoch_burn + nominal_params.dt_burn_offset * u.s
    return {
        "meta": {
            "epoch_burn_utc": epoch_burn.utc.isot + "Z",
            "dvmag_burn": nominal_params.dvmag_burn,
            "altitude_orbit": nominal_params.altitude,
            "n_flights": n,
            "impact": {"lon": round(math.degrees(nominal.lon_impact), DECIMALS_DEG),
                       "lat": round(math.degrees(nominal.lat_impact), DECIMALS_DEG)},
            "dt_flight": round(nominal.dt_flight, 2),
            "peak_decel_g0": round(nominal.peak_decel_g0, 1),
        },
        "vehicle": {
            "t": np.round(dt_hist[keep], 2).tolist(),
            "lon": _round(np.degrees(nominal.lon_hist[keep])),
            "lat": _round(np.degrees(nominal.lat_hist[keep])),
            "altitude": np.round(nominal.altitude_hist[keep]).tolist(),
        },
        "frames": frames,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", type=float, nargs=2, metavar=("LAT", "LON"), default=TARGET_DEG,
                        help=f"nominal impact [deg] (default {TARGET_DEG[0]} {TARGET_DEG[1]})")
    parser.add_argument("--epoch", type=str, default=None, metavar="UTC",
                        help="burn instant, ISO UTC such as 2026-12-02T15:00:00 (default: the reentry.py epoch; "
                             "sets where the Sun is)")
    parser.add_argument("--dvmag", type=float, default=DVMAG_BURN, help=f"deorbit burn [m/s] (default {DVMAG_BURN:g})")
    parser.add_argument("--frames", type=int, default=200, help="breakup times along the reentry (default 200)")
    parser.add_argument("--n", type=int, default=30, help="dispersed flights per breakup time (default 30)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help=f"output (default {OUT_PATH})")
    args = parser.parse_args(argv)

    dt_wall_start = time.perf_counter()
    epoch_burn = None if args.epoch is None else Time(args.epoch, scale="utc")
    nominal_params, miss = scenario(math.radians(args.target[0]), math.radians(args.target[1]), args.dvmag,
                                    epoch_burn)
    if miss > MISS_TOLERANCE:
        print(f"Could not reach the target on the ascending pass: misses by {miss / 1e3:,.1f} km")
        return 1
    nominal = simulate(nominal_params)
    data = sweep_data(nominal_params, nominal, load_gpw_asc(POPULATION_PATH), args.n, args.frames, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("window.SWEEP = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {time.perf_counter() - dt_wall_start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
