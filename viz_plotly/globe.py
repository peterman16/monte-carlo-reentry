"""Interactive globe of a Monte Carlo batch, drawn with Plotly.

Self-contained and optional: this folder imports the simulation, but nothing
outside viz_plotly/ imports it. Delete the folder to remove it.

Run from the project root:
    python viz_plotly/globe.py                       nominal batch at Point Nemo
    python viz_plotly/globe.py --failures            add the step 3b failure modes
    python viz_plotly/globe.py --target 28.5 -81.4 --n 500

Writes viz_plotly/out/globe.html, one self-contained page with
  1. a map globe (orthographic: drag to spin) with impacts, ground tracks and
     the 97% containment region, and
  2. a 3D view with sample trajectories at (exaggerated) altitude.
Each figure's camera icon saves a PNG for a report.

Trajectories are replayed, not stored: run k of a batch draws only from stream k
of SeedSequence(seed).spawn(n), so re-simulating run k gives the same run.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import contourpy
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the project root
import risk  # noqa: E402
from geo import R_EARTH, load_coastlines  # noqa: E402
from monte_carlo import (  # noqa: E402
    DEFAULT_WORKERS,
    Record,
    Sampler,
    footprint_lat_lon,
    impacts_from_records,
    run_batch,
    sample_params,
)
from reentry import Params, Result, simulate  # noqa: E402
from targeting import MISS_TOLERANCE, target_params  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "out" / "globe.html"
COLORS = {"nominal": "#1f77b4", "underburn": "#ff7f0e", "overburn": "#2ca02c", "attitude failure": "#d62728"}
COLOR_REGION = "#9b1d20"
COASTLINE_LIFT = 1.002  # coastlines drawn just above the sphere so they aren't hidden by it [-]
MAX_POINTS = 400  # points kept per drawn trajectory, to keep the page small
DECIMALS_DEG = 3  # lon/lat rounding in the page (about 100 m)
DECIMALS_M = -2  # x/y/z rounding in the page (100 m)


@dataclass
class Outcome:
    """One outcome's batch, plus a few of its runs replayed with full trajectories."""

    name: str
    records: list[Record]
    trajectories: list[Result]


def replay_runs(n: int, seed: int | list[int], sampler: Sampler, indices) -> list[tuple[Params, Result]]:
    """Re-simulate runs `indices` of run_batch(n, seed, sampler), with their full histories."""
    streams = np.random.SeedSequence(seed).spawn(n)
    replayed = []
    for k in indices:
        params = sampler(np.random.default_rng(streams[k]))
        replayed.append((params, simulate(params)))
    return replayed


def outcomes_to_show(nominal_params: Params, seed: int, n: int, n_trajectories: int, failures: bool,
                     workers: int) -> list[Outcome]:
    """The nominal batch and, with failures, one batch per failure mode (same seeds as failure_modes.py)."""
    batches: list[tuple[str, Sampler, int | list[int]]] = [("nominal", partial(sample_params, nominal=nominal_params), seed)]
    if failures:
        from failure_modes import FAILURE_MODES

        batches += [(mode.name, partial(mode.sampler, nominal=nominal_params), [seed, k])
                    for k, mode in enumerate(FAILURE_MODES, 1)]
    indices = np.unique(np.linspace(0, n - 1, min(n, n_trajectories)).astype(int))
    outcomes = []
    for name, sampler, batch_seed in batches:
        records = run_batch(n, batch_seed, sampler, nominal_params, workers)
        trajectories = [result for _, result in replay_runs(n, batch_seed, sampler, indices)]
        outcomes.append(Outcome(name, records, trajectories))
    return outcomes


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def position_E(lat, lon, altitude, exaggeration: float):
    """Earth-fixed x, y, z [m] of points at geocentric (lat, lon) [rad], altitude scaled by exaggeration."""
    radius = R_EARTH + exaggeration * np.asarray(altitude, dtype=float)
    return (radius * np.cos(lat) * np.cos(lon), radius * np.cos(lat) * np.sin(lon), radius * np.sin(lat))


def _joined(lines: list[np.ndarray]) -> np.ndarray:
    """Polylines joined into one array, separated by NaN rows so Plotly breaks the line between them."""
    if not lines:
        return np.empty((0, 2))
    gap = np.full((1, lines[0].shape[1]), np.nan)
    return np.vstack([part for line in lines for part in (line, gap)])


def _thinned(values: np.ndarray) -> np.ndarray:
    """At most MAX_POINTS evenly spaced samples of a history, always keeping the last one (the impact)."""
    keep = np.unique(np.linspace(0, len(values) - 1, min(len(values), MAX_POINTS)).astype(int))
    return values[keep]


def _track_deg(result: Result) -> np.ndarray:
    """Ground track as [lon, lat] degrees, broken where it wraps across +-180 deg longitude."""
    lon_deg, lat_deg = np.degrees(_thinned(result.lon_hist)), np.degrees(_thinned(result.lat_hist))
    lon_deg = np.where(np.abs(np.diff(lon_deg, prepend=lon_deg[0])) > 180, np.nan, lon_deg)
    return np.round(np.column_stack((lon_deg, lat_deg)), DECIMALS_DEG)


def _hover(records: list[Record]) -> list[str]:
    return [f"run {k}<br>dv {r.dvmag_burn:.2f} m/s<br>beta {r.beta:.0f} kg/m^2<br>density x{r.density_factor:.2f}"
            f"<br>impact {math.degrees(r.lat_impact):+.2f}, {math.degrees(r.lon_impact):+.2f} deg"
            for k, r in enumerate(records) if r.impacted]


def containment_outline_deg(records: list[Record], nominal: Result, inclination: float) -> list[np.ndarray]:
    """The 97% containment region's boundary as [lon, lat] degree polylines."""
    impacts = impacts_from_records(records, nominal, inclination)
    region = risk.containment_region(risk.impact_kde(impacts.east, impacts.north), impacts.azimuth_nominal)
    generator = contourpy.contour_generator(x=region.cross_grid, y=region.along_grid, z=region.density_grid)
    outlines = []
    for line in generator.lines(region.threshold):  # columns: cross-track, along-track [m]
        lat, lon = footprint_lat_lon(line[:, 1], line[:, 0], nominal)
        outlines.append(np.round(np.column_stack((np.degrees(lon), np.degrees(lat))), DECIMALS_DEG))
    return outlines


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def build_figure_map(outcomes: list[Outcome], nominal: Result, outline_deg: list[np.ndarray] | None = None) -> go.Figure:
    """Orthographic map globe: ground tracks, impacts, the containment region and the nominal impact."""
    fig = go.Figure()
    for outcome in outcomes:
        color = COLORS.get(outcome.name, "#7f7f7f")
        tracks = _joined([_track_deg(result) for result in outcome.trajectories])
        fig.add_trace(go.Scattergeo(lon=tracks[:, 0], lat=tracks[:, 1], mode="lines", name=f"{outcome.name} ground tracks",
                                    line=dict(width=1, color=color), opacity=0.35, legendgroup=outcome.name,
                                    hoverinfo="skip"))
        landed = [r for r in outcome.records if r.impacted]
        fig.add_trace(go.Scattergeo(lon=np.round(np.degrees([r.lon_impact for r in landed]), DECIMALS_DEG),
                                    lat=np.round(np.degrees([r.lat_impact for r in landed]), DECIMALS_DEG),
                                    mode="markers", name=f"{outcome.name} impacts", marker=dict(size=4, color=color),
                                    text=_hover(outcome.records), hoverinfo="text", legendgroup=outcome.name))
    if outline_deg:
        outline = _joined(outline_deg)
        fig.add_trace(go.Scattergeo(lon=outline[:, 0], lat=outline[:, 1], mode="lines", name="97% containment region",
                                    line=dict(width=2, color=COLOR_REGION), hoverinfo="skip"))
    lat0, lon0 = math.degrees(nominal.lat_impact), math.degrees(nominal.lon_impact)
    fig.add_trace(go.Scattergeo(lon=[lon0], lat=[lat0], mode="markers", name="nominal impact",
                                marker=dict(size=11, symbol="x", color="black"), hoverinfo="name"))
    fig.update_geos(projection_type="orthographic", projection_rotation=dict(lon=lon0, lat=lat0),
                    showland=True, landcolor="#e8e4d8", showocean=True, oceancolor="#cfe3f3",
                    showcountries=True, countrycolor="#b0a99a", coastlinecolor="#6f6a5f",
                    lataxis_showgrid=True, lonaxis_showgrid=True, lataxis_gridcolor="#ffffff",
                    lonaxis_gridcolor="#ffffff")
    fig.update_layout(height=720, margin=dict(l=0, r=0, t=10, b=0), legend=dict(x=0.01, y=0.99))
    return fig


def build_figure_3d(outcomes: list[Outcome], exaggeration: float) -> go.Figure:
    """3D Earth with sample trajectories at altitude (times exaggeration) and every impact on the surface."""
    fig = go.Figure()
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 90), np.linspace(-np.pi / 2, np.pi / 2, 45))
    x_sphere, y_sphere, z_sphere = np.round(position_E(v, u, 0.0, exaggeration), DECIMALS_M)
    fig.add_trace(go.Surface(x=x_sphere, y=y_sphere, z=z_sphere, surfacecolor=np.zeros_like(x_sphere),
                             colorscale=[[0, "#cfe3f3"], [1, "#cfe3f3"]], showscale=False, hoverinfo="skip",
                             name="Earth", lighting=dict(ambient=0.9, diffuse=0.4, specular=0.05)))
    coast = _joined([np.radians(line) for line in load_coastlines()])
    x_coast, y_coast, z_coast = np.round(position_E(coast[:, 1], coast[:, 0],
                                                    (COASTLINE_LIFT - 1) * R_EARTH / exaggeration, exaggeration),
                                         DECIMALS_M)
    fig.add_trace(go.Scatter3d(x=x_coast, y=y_coast, z=z_coast, mode="lines", name="coastlines",
                               line=dict(width=2, color="#6f6a5f"), hoverinfo="skip", showlegend=False))
    for outcome in outcomes:
        color = COLORS.get(outcome.name, "#7f7f7f")
        landed = [r for r in outcome.records if r.impacted]
        x_hit, y_hit, z_hit = np.round(position_E(np.array([r.lat_impact for r in landed]),
                                                  np.array([r.lon_impact for r in landed]), 0.0, exaggeration),
                                       DECIMALS_M)
        fig.add_trace(go.Scatter3d(x=x_hit, y=y_hit, z=z_hit, mode="markers", name=f"{outcome.name} impacts",
                                   marker=dict(size=2, color=color), text=_hover(outcome.records), hoverinfo="text",
                                   legendgroup=outcome.name))
        paths = _joined([np.round(np.column_stack(position_E(_thinned(result.lat_hist), _thinned(result.lon_hist),
                                                             _thinned(result.altitude_hist), exaggeration)),
                                  DECIMALS_M) for result in outcome.trajectories])
        fig.add_trace(go.Scatter3d(x=paths[:, 0], y=paths[:, 1], z=paths[:, 2], mode="lines",
                                   name=f"{outcome.name} trajectories", line=dict(width=3, color=color),
                                   opacity=0.8, hoverinfo="skip", legendgroup=outcome.name))
    first = outcomes[0].trajectories[0] if outcomes[0].trajectories else None
    eye = np.array(position_E(first.lat_impact, first.lon_impact, 0.0, 1.0)) / R_EARTH * 1.8 if first else (1.5, 1.5, 0.8)
    hidden = dict(visible=False, showbackground=False)
    fig.update_layout(height=720, margin=dict(l=0, r=0, t=10, b=0), legend=dict(x=0.01, y=0.99),
                      scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden, aspectmode="data",
                                 camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2]))))
    return fig


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def summary_text(outcomes: list[Outcome]) -> str:
    rows = []
    for outcome in outcomes:
        landed = [r for r in outcome.records if r.impacted]
        along = np.array([r.along_track for r in landed])
        spread = f", along-track std {along.std(ddof=1) / 1e3:,.0f} km" if len(along) > 1 else ""
        rows.append(f"<li><b>{outcome.name}</b>: {len(outcome.records)} runs, "
                    f"{len(landed) / len(outcome.records):.0%} landed within the simulated time{spread}</li>")
    return "<ul>" + "".join(rows) + "</ul>"


def write_page(path: Path, title: str, outcomes: list[Outcome], fig_map: go.Figure, fig_3d: go.Figure,
               exaggeration: float, cdn: bool) -> None:
    plotlyjs = "cdn" if cdn else True  # True inlines plotly.js (~4.5 MB) so the page works offline
    html_map = fig_map.to_html(full_html=False, include_plotlyjs=plotlyjs)
    html_3d = fig_3d.to_html(full_html=False, include_plotlyjs=False)
    n_drawn = max(len(outcome.trajectories) for outcome in outcomes)
    scale_note = "drawn to scale" if exaggeration == 1 else f"with altitude exaggerated {exaggeration:g}x"
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>body {{ font-family: system-ui, sans-serif; margin: 24px auto; max-width: 1200px; color: #222; }}
p, li {{ line-height: 1.5; }}</style></head>
<body>
<h1>{title}</h1>
{summary_text(outcomes)}
<h2>Impacts on the globe</h2>
<p>Drag to spin, scroll to zoom, click legend entries to hide them. Hover an impact for its sampled inputs.</p>
{html_map}
<h2>Trajectories</h2>
<p>A sample of {n_drawn} runs per outcome from burn to ground, {scale_note}. Every impact is shown, so most
impact points have no trajectory drawn.</p>
{html_3d}
</body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=300, help="runs per outcome (default 300)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--target", type=float, nargs=2, metavar=("LAT", "LON"),
                        help="retarget the nominal impact to this latitude/longitude [deg]")
    parser.add_argument("--failures", action="store_true", help="add the step 3b failure modes")
    parser.add_argument("--trajectories", type=int, default=30, help="trajectories drawn per outcome (default 30)")
    parser.add_argument("--exaggeration", type=float, default=1.0,
                        help="altitude scale in the 3D view (default 1: true scale)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"processes flying runs (default {DEFAULT_WORKERS})")
    parser.add_argument("--cdn", action="store_true", help="load plotly.js from the web (small file, needs internet)")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help=f"output HTML (default {OUT_PATH})")
    args = parser.parse_args(argv)

    nominal_params = Params()
    if args.target is not None:
        nominal_params, miss = target_params(math.radians(args.target[0]), math.radians(args.target[1]))
        if miss > MISS_TOLERANCE:
            print(f"Could not reach the target: closest nominal impact misses by {miss / 1e3:,.1f} km")
            return 1
    nominal = simulate(nominal_params)
    outcomes = outcomes_to_show(nominal_params, args.seed, args.n, args.trajectories, args.failures, args.workers)
    outline_deg = containment_outline_deg(outcomes[0].records, nominal, nominal_params.i)

    title = (f"Reentry Monte Carlo: impact at {math.degrees(nominal.lat_impact):+.2f}, "
             f"{math.degrees(nominal.lon_impact):+.2f} deg")
    write_page(args.out, title, outcomes, build_figure_map(outcomes, nominal, outline_deg),
               build_figure_3d(outcomes, args.exaggeration), args.exaggeration, args.cdn)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
