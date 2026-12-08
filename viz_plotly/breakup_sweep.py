"""Animated globe of the early-breakup sweep: where the debris would land if the vehicle broke up now.

Self-contained and optional, like globe.py: it imports the simulation, nothing
imports it. Each frame is one instant of the nominal reentry. It shows the
vehicle and the track it has flown, plus, from breakup.run_sweep, the pieces of
dispersed flights broken up at that instant: where they land, their 97% ellipse
and the expected casualties given a breakup then. The last frame is the natural
breakup at 72-84 km. Below the globe, E_c given breakup against time.

The footprint lies ahead of the vehicle, not under it: the pieces keep most of
the vehicle's speed and fly on for hundreds to thousands of km.

Default scenario: a 400 km orbit, a 200 m/s deorbit burn (twice the reentry.py
default, for a steeper entry and a shorter debris tail), arriving on the
ascending pass from the Gulf of Mexico and landing in the Atlantic about 690 km east
of St. Augustine, Florida (370 km from Cape Hatteras).

Run from the project root:
    python viz_plotly/breakup_sweep.py
    python viz_plotly/breakup_sweep.py --target 32 -74.5 --dvmag 200 --frames 48 --n 30

Writes viz_plotly/out/breakup_sweep.html.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the project root
from breakup import (  # noqa: E402
    POPULATION_PATH,
    assess_debris_risk,
    ellipse_outline_lat_lon,
    run_sweep,
    sweep_times,
)
from debris import debris_from_runs, run_breakup_batch  # noqa: E402
from geo import along_cross_from_ls, ls_offsets  # noqa: E402
from monte_carlo import Ellipse, containment_ellipse  # noqa: E402
from population import PopulationGrid, load_gpw_asc  # noqa: E402
from reentry import Params, Result, simulate  # noqa: E402
from targeting import MISS_TOLERANCE, target_params  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "out" / "breakup_sweep.html"
TARGET_DEG = (32.0, -74.5)  # Atlantic, 690 km east of St. Augustine, Florida, 370 km from Cape Hatteras
DVMAG_BURN = 200.0  # [m/s]
DECIMALS_DEG = 3  # lon/lat rounding in the page (about 100 m)
TRAIL_POINTS = 300  # most points in the flown-track line of one frame
FLOOR_EXPECTED_CASUALTIES = 1e-9  # zero is drawn here on the log axis [casualties]
COLOR_VEHICLE, COLOR_DEBRIS, COLOR_ELLIPSE = "#111111", "#d95f02", "#9b1d20"


@dataclass
class Frame:
    """One instant: the vehicle, and the debris of a breakup right then."""

    label: str  # slider label
    dt_breakup: float  # after the burn [s]
    altitude: float  # vehicle [m]
    lat_vehicle: float  # [rad]
    lon_vehicle: float  # [rad]
    natural: bool
    expected_casualties: float  # given breakup now [casualties]
    expected_casualties_se: float
    fraction_landed: float  # hazardous pieces down within dt_max [-]
    ellipse: Ellipse | None
    lat_debris: np.ndarray  # hazardous landed pieces [rad]
    lon_debris: np.ndarray


def scenario(lat_target: float, lon_target: float, dvmag_burn: float) -> tuple[Params, float]:
    """Nominal Params landing on the target on the ascending pass, with this burn; and the miss [m]."""
    return target_params(lat_target, lon_target, replace(Params(), dvmag_burn=dvmag_burn), ascending=True)


def _ellipse_of(lat: np.ndarray, lon: np.ndarray, nominal: Result) -> Ellipse | None:
    if len(lat) < 3:
        return None
    east, north = ls_offsets(lat, lon, nominal.lat_impact, nominal.lon_impact)
    return containment_ellipse(*along_cross_from_ls(east, north, nominal.azimuth_impact))


def sweep_frames(nominal_params: Params, nominal: Result, grid: PopulationGrid, n: int, n_times: int,
                 seed: int) -> list[Frame]:
    """The early-breakup sweep (breakup.run_sweep) plus a last frame for the natural breakup."""
    sweep = run_sweep(nominal_params, nominal, grid, n, n_times, [seed, 1], workers=1)
    frames = [Frame(f"{p.dt_breakup / 60:.1f} min", p.dt_breakup, p.altitude, p.lat_vehicle, p.lon_vehicle, False,
                    p.risk.expected_casualties, p.risk.expected_casualties_se, p.fraction_landed, p.ellipse,
                    p.lat_debris, p.lon_debris) for p in sweep.points]

    runs = run_breakup_batch(n, seed, nominal_params)
    debris = debris_from_runs(runs)
    natural = assess_debris_risk(debris, grid, nominal, nominal_params.i, individual=False, region=False)
    landed = debris.hazardous & debris.impacted
    broke_up = [run for run in runs if run.broke_up]
    _, track = sweep_times(nominal_params, 1)  # nominal down to 78 km, the middle of the breakup band
    frames.append(Frame("natural", float(np.mean([run.dt_breakup for run in broke_up])), track.altitude_hist[-1],
                        track.lat_hist[-1], track.lon_hist[-1], True, natural.expected_casualties,
                        natural.expected_casualties_se, float(np.count_nonzero(landed) / max(debris.hazardous.sum(), 1)),
                        _ellipse_of(debris.lat[landed], debris.lon[landed], nominal), debris.lat[landed],
                        debris.lon[landed]))
    return frames


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def _deg(values) -> np.ndarray:
    return np.round(np.degrees(np.asarray(values, dtype=float)), DECIMALS_DEG)


def _broken_at_dateline(lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon_deg = np.where(np.abs(np.diff(lon_deg, prepend=lon_deg[0])) > 180, np.nan, lon_deg)
    return lon_deg, lat_deg


def _trail(nominal: Result, dt_breakup: float) -> tuple[np.ndarray, np.ndarray]:
    """Ground track flown up to dt_breakup after the burn, thinned, as lon/lat degrees."""
    flown = np.flatnonzero(nominal.t_tt_hist - nominal.t_tt_hist[0] <= dt_breakup)
    keep = flown[np.unique(np.linspace(0, len(flown) - 1, min(len(flown), TRAIL_POINTS)).astype(int))]
    return _broken_at_dateline(_deg(nominal.lon_hist[keep]), _deg(nominal.lat_hist[keep]))


def _view_center(frame: Frame, nominal: Result) -> dict:
    """Globe rotation centered between the vehicle and the nominal impact, so both stay in view."""
    def unit(lat, lon):
        return np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])

    middle = unit(frame.lat_vehicle, frame.lon_vehicle) + unit(nominal.lat_impact, nominal.lon_impact)
    middle /= np.linalg.norm(middle)
    return dict(lon=math.degrees(math.atan2(middle[1], middle[0])), lat=math.degrees(math.asin(middle[2])))


def _caption(frame: Frame) -> str:
    risk = f"E_c given breakup {frame.expected_casualties:.1e} ± {frame.expected_casualties_se:.0e}"
    spread = ""
    if frame.ellipse is not None:
        spread = (f" · 97% of debris within {2 * frame.ellipse.semi_major / 1e3:,.0f} × "
                  f"{2 * frame.ellipse.semi_minor / 1e3:,.0f} km")
    if frame.natural:
        head = f"Natural breakup at 72–84 km, {frame.dt_breakup / 60:.1f} min after the burn"
    else:
        head = (f"{frame.dt_breakup / 60:.1f} min after the burn, vehicle at {frame.altitude / 1e3:,.0f} km: "
                f"if it broke up now")
    landed = "" if frame.fraction_landed > 0.995 else f" · {1 - frame.fraction_landed:.0%} of pieces stay in orbit"
    return f"<b>{head}</b><br>{risk}{spread}{landed}"


def _frame_traces(frame: Frame, nominal: Result) -> list:
    """The animated traces, in a fixed order: trail, vehicle, debris, ellipse, E_c marker."""
    lon_trail, lat_trail = _trail(nominal, frame.dt_breakup)
    lat_e, lon_e = (ellipse_outline_lat_lon(frame.ellipse, nominal) if frame.ellipse is not None
                    else (np.array([]), np.array([])))
    return [
        go.Scattergeo(lon=lon_trail, lat=lat_trail),
        go.Scattergeo(lon=_deg([frame.lon_vehicle]), lat=_deg([frame.lat_vehicle]),
                      text=[f"{frame.altitude / 1e3:,.0f} km"]),
        go.Scattergeo(lon=_deg(frame.lon_debris), lat=_deg(frame.lat_debris)),
        go.Scattergeo(lon=_deg(lon_e), lat=_deg(lat_e)),
        go.Scatter(x=[frame.dt_breakup / 60], y=[max(frame.expected_casualties, FLOOR_EXPECTED_CASUALTIES)]),
    ]


def build_animation(frames: list[Frame], nominal: Result) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, specs=[[{"type": "geo"}], [{"type": "xy"}]], row_heights=[0.78, 0.22],
                        vertical_spacing=0.06)
    first = _frame_traces(frames[0], nominal)
    styles = [
        dict(mode="lines", name="flown track", line=dict(color=COLOR_VEHICLE, width=2), hoverinfo="skip"),
        dict(mode="markers+text", name="vehicle", textposition="top center",
             marker=dict(size=12, symbol="triangle-up", color=COLOR_VEHICLE), hoverinfo="text"),
        dict(mode="markers", name="hazardous debris if it broke up now",
             marker=dict(size=4, color=COLOR_DEBRIS, opacity=0.75), hoverinfo="skip"),
        dict(mode="lines", name="97% debris ellipse", line=dict(color=COLOR_ELLIPSE, width=2), hoverinfo="skip"),
        dict(mode="markers", name="now", marker=dict(size=11, color=COLOR_ELLIPSE), showlegend=False,
             hoverinfo="skip"),
    ]
    for trace, style in zip(first, styles):
        trace.update(**style)
        fig.add_trace(trace, row=2 if isinstance(trace, go.Scatter) else 1, col=1)
    animated = list(range(len(first)))

    lon_track, lat_track = _broken_at_dateline(_deg(nominal.lon_hist[::4]), _deg(nominal.lat_hist[::4]))
    fig.add_trace(go.Scattergeo(lon=lon_track, lat=lat_track, mode="lines", name="nominal ground track",
                                line=dict(color="#7a7a7a", width=1, dash="dot"), hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scattergeo(lon=_deg([nominal.lon_impact]), lat=_deg([nominal.lat_impact]), mode="markers",
                                name="nominal intact impact", marker=dict(size=11, symbol="x", color="black"),
                                hoverinfo="name"), row=1, col=1)
    early = [frame for frame in frames if not frame.natural]
    fig.add_trace(go.Scatter(x=[f.dt_breakup / 60 for f in early],
                             y=[max(f.expected_casualties, FLOOR_EXPECTED_CASUALTIES) for f in early],
                             mode="lines+markers", name="E_c given breakup", line=dict(color="#555555"),
                             marker=dict(size=4), showlegend=False,
                             hovertemplate="%{x:.1f} min: E_c %{y:.1e}<extra></extra>"), row=2, col=1)

    fig.frames = [go.Frame(name=frame.label, data=_frame_traces(frame, nominal), traces=animated,
                           layout=dict(geo=dict(projection=dict(rotation=_view_center(frame, nominal))),
                                       annotations=[_annotation(frame)]))
                  for frame in frames]
    fig.update_geos(projection_type="orthographic", projection_rotation=_view_center(frames[0], nominal),
                    showland=True, landcolor="#e8e4d8", showocean=True, oceancolor="#cfe3f3",
                    showcountries=True, countrycolor="#b0a99a", coastlinecolor="#6f6a5f", showsubunits=True,
                    subunitcolor="#cbc4b4", lataxis_showgrid=True, lonaxis_showgrid=True,
                    lataxis_gridcolor="#ffffff", lonaxis_gridcolor="#ffffff")
    fig.update_yaxes(type="log", title_text="E_c given breakup", row=2, col=1,
                     range=[math.log10(FLOOR_EXPECTED_CASUALTIES) - 0.3, -2], exponentformat="power")
    fig.update_xaxes(title_text="breakup time after the burn [min] (zero drawn at 1e-9)", row=2, col=1)
    steps = [dict(method="animate", label=frame.label,
                  args=[[frame.label], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                            transition=dict(duration=0))]) for frame in frames]
    fig.update_layout(
        height=950, margin=dict(l=10, r=10, t=70, b=10), legend=dict(x=0.01, y=0.99),
        annotations=[_annotation(frames[0])],
        sliders=[dict(active=0, steps=steps, x=0.14, len=0.86, y=-0.02,
                      currentvalue=dict(prefix="breakup at ", xanchor="right"))],
        updatemenus=[dict(type="buttons", x=0.0, y=-0.02, xanchor="left", yanchor="top", direction="left",
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="Pause", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
    )
    return fig


def _annotation(frame: Frame) -> dict:
    return dict(text=_caption(frame), x=0.5, y=1.06, xref="paper", yref="paper", showarrow=False,
                font=dict(size=14), align="center")


def write_page(path: Path, fig: go.Figure, nominal_params: Params, nominal: Result, n: int, cdn: bool) -> None:
    title = (f"Breakup along the reentry: {nominal_params.dvmag_burn:.0f} m/s burn from "
             f"{nominal_params.altitude / 1e3:.0f} km, landing at {math.degrees(nominal.lat_impact):.1f}, "
             f"{math.degrees(nominal.lon_impact):.1f} deg")
    html = fig.to_html(full_html=False, include_plotlyjs="cdn" if cdn else True, auto_play=False)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>body {{ font-family: system-ui, sans-serif; margin: 24px auto; max-width: 1200px; color: #222; }}
p {{ line-height: 1.5; }}</style></head>
<body>
<h1>{title}</h1>
<p>Each frame is one instant of the nominal reentry. The orange points are where the surviving, hazardous
pieces of {n} dispersed flights would land if the vehicle broke up at that instant (a failure), and the red
ellipse holds 97% of them. The footprint runs ahead of the vehicle: the pieces keep most of its speed. The
last frame is the planned breakup from heating at 72&ndash;84 km. Press Play or drag the slider; drag the
globe to spin it. The fragment catalog and the failure are illustrative.</p>
{html}
</body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", type=float, nargs=2, metavar=("LAT", "LON"), default=TARGET_DEG,
                        help=f"nominal impact [deg] (default {TARGET_DEG[0]} {TARGET_DEG[1]})")
    parser.add_argument("--dvmag", type=float, default=DVMAG_BURN, help=f"deorbit burn [m/s] (default {DVMAG_BURN:g})")
    parser.add_argument("--frames", type=int, default=48, help="breakup times along the reentry (default 48)")
    parser.add_argument("--n", type=int, default=30, help="dispersed flights per frame (default 30)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--cdn", action="store_true", help="load plotly.js from the web (small file, needs internet)")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help=f"output HTML (default {OUT_PATH})")
    args = parser.parse_args(argv)

    dt_wall_start = time.perf_counter()
    nominal_params, miss = scenario(math.radians(args.target[0]), math.radians(args.target[1]), args.dvmag)
    if miss > MISS_TOLERANCE:
        print(f"Could not reach the target on the ascending pass: misses by {miss / 1e3:,.1f} km")
        return 1
    nominal = simulate(nominal_params)
    frames = sweep_frames(nominal_params, nominal, load_gpw_asc(POPULATION_PATH), args.n, args.frames, args.seed)
    write_page(args.out, build_animation(frames, nominal), nominal_params, nominal, args.n, args.cdn)
    print(f"Wrote {args.out} ({time.perf_counter() - dt_wall_start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
