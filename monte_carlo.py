"""Step 2: Monte Carlo dispersion of the 3D reentry in reentry.py.

Each run draws one random set of uncertain inputs with sample_params(rng),
flies it with reentry.simulate, and records the inputs and outcomes.

Step 3 adds the 97% containment region and, with a population grid, the
14 CFR Part 450 risk numbers (risk.py).

Run:
    python monte_carlo.py                  1000 runs, seed 42, plots
    python monte_carlo.py --n 200 --seed 7 --no-plot
    python monte_carlo.py --population data/gpw_v4_population_count_rev11_2020_15_min.asc
    python monte_carlo.py --target -25 134 --population ...   aim the nominal somewhere else

Names follow gnc-conventions v1.1 (docs/gnc-conventions/CONVENTIONS.md).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
from typing import Callable

import numpy as np

import risk
from geo import along_cross_from_ls, lat_lon_from_ls, ls_from_along_cross, ls_offsets, plot_coastlines
from population import load_gpw_asc
from reentry import Params, Result, simulate
from risk import P_CONTAINMENT
from targeting import MISS_TOLERANCE, target_params

# ---------------------------------------------------------------------------
# Dispersions: one sigma of each uncertain input (SI units)
# ---------------------------------------------------------------------------
SIGMA_DVMAG_BURN = 1.0  # burn magnitude, normal [m/s]
SIGMA_BURN_ANGLE = math.radians(1.0)  # burn pointing toward radial, normal [rad]
SIGMA_BURN_ANGLE_OOP = math.radians(1.0)  # burn pointing toward orbit normal, normal [rad]
SIGMA_DT_BURN_OFFSET = 1.0  # burn timing, normal [s]
SIGMA_LN_BETA = 0.1  # ballistic coefficient, lognormal: sigma of ln(beta) [-]
SIGMA_LN_DENSITY_FACTOR = 0.2  # density multiplier, lognormal: sigma of ln(factor) [-]

# Serial by default: with the compiled flight (reentry_kernel.py) a run takes ~1.5 ms and a
# breakup ~40 ms, while each worker process takes ~10 s to start (Windows spawns fresh
# interpreters that import numpy, scipy, astropy and numba, a few hundred MB each; more than
# 4 can exhaust memory on an 8 GB machine). Workers pay off only for batches of minutes.
DEFAULT_WORKERS = 1

P_LOW = 0.135  # lower percentile reported, the -3 sigma equivalent [%]
P_HIGH = 99.865  # upper percentile reported, the +3 sigma equivalent [%]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def sample_params(rng: np.random.Generator, nominal: Params | None = None) -> Params:
    """Draw one random set of inputs and return it as a Params.

    Start from nominal (default Params()) and disperse these six, independently:

      dvmag_burn      normal, mean = nominal, sigma = SIGMA_DVMAG_BURN
      burn_angle      normal, mean = nominal, sigma = SIGMA_BURN_ANGLE (radians)
      burn_angle_oop  normal, mean = nominal, sigma = SIGMA_BURN_ANGLE_OOP (radians)
      dt_burn_offset  normal, mean = nominal, sigma = SIGMA_DT_BURN_OFFSET
      beta            lognormal, median = nominal, sigma of ln = SIGMA_LN_BETA
      density_factor  lognormal, median = nominal, sigma of ln = SIGMA_LN_DENSITY_FACTOR

    Draw only from `rng` (never np.random.* directly), so a seed reproduces a batch.
    """
    nominal = Params() if nominal is None else nominal

    rng_dvmag_burn = rng.normal(nominal.dvmag_burn, SIGMA_DVMAG_BURN)
    rng_burn_angle = rng.normal(nominal.burn_angle, SIGMA_BURN_ANGLE)
    rng_beta = rng.lognormal(np.log(nominal.beta), SIGMA_LN_BETA)
    rng_density_factor = rng.lognormal(np.log(nominal.density_factor), SIGMA_LN_DENSITY_FACTOR)
    rng_burn_angle_oop = rng.normal(nominal.burn_angle_oop, SIGMA_BURN_ANGLE_OOP)
    rng_dt_burn_offset = rng.normal(nominal.dt_burn_offset, SIGMA_DT_BURN_OFFSET)

    return replace(
        nominal,
        dvmag_burn=rng_dvmag_burn,
        burn_angle=rng_burn_angle,
        beta=rng_beta,
        density_factor=rng_density_factor,
        burn_angle_oop=rng_burn_angle_oop,
        dt_burn_offset=rng_dt_burn_offset,
    )


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
@dataclass
class Record:
    """One Monte Carlo run: its sampled inputs and its outcomes (SI units).

    Impact offsets are measured from the nominal impact point, in the Ls frame
    (landing-site east/north/up, centered on the nominal impact): east/north
    are along the ground (azimuthal equidistant), along/cross-track are the same
    offsets rotated to the nominal ground-track heading (cross-track + to the right).
    """

    dvmag_burn: float  # [m/s]
    burn_angle: float  # [rad]
    burn_angle_oop: float  # [rad]
    dt_burn_offset: float  # [s]
    beta: float  # [kg/m^2]
    density_factor: float  # [-]
    impacted: bool
    downrange: float  # [m]
    dt_flight: float  # [s]
    peak_decel_g0: float  # [g0]
    lat_impact: float  # [rad]
    lon_impact: float  # [rad]
    east: float  # impact offset east of nominal, in Ls [m]
    north: float  # impact offset north of nominal, in Ls [m]
    along_track: float  # impact offset along the nominal heading [m]
    cross_track: float  # impact offset to the right of the nominal heading [m]


@dataclass
class Stats:
    mean: float
    std: float  # sample standard deviation (ddof = 1)
    p_low: float  # P_LOW percentile
    p_high: float  # P_HIGH percentile


@dataclass
class Ellipse:
    """Containment ellipse in the along/cross-track plane (normal approximation)."""

    center_along: float  # [m]
    center_cross: float  # [m]
    semi_major: float  # [m]
    semi_minor: float  # [m]
    angle: float  # semi-major axis direction, from along-track toward cross-track [rad]
    p_nominal: float  # containment probability it was sized for [-]
    p_empirical: float  # fraction of the sampled impacts actually inside [-]


@dataclass
class Summary:
    n_runs: int
    n_impacted: int  # statistics below use only runs that reached the ground
    downrange: Stats  # [m]
    peak_decel_g0: Stats  # [g0]
    along_track: Stats  # [m]
    cross_track: Stats  # [m]
    containment: Ellipse


Sampler = Callable[[np.random.Generator], Params]


def footprint_offsets(r_impact_BE_E: np.ndarray, nominal: Result) -> tuple[float, float, float, float]:
    """East, north, along-track and cross-track ground offsets of an impact from nominal.

    Azimuthal equidistant about the nominal impact (geo.ls_offsets), then turned
    to the nominal arrival heading.
    """
    lat = math.asin(r_impact_BE_E[2] / np.linalg.norm(r_impact_BE_E))
    lon = math.atan2(r_impact_BE_E[1], r_impact_BE_E[0])
    east, north = ls_offsets(lat, lon, nominal.lat_impact, nominal.lon_impact)
    along_track, cross_track = along_cross_from_ls(east, north, nominal.azimuth_impact)
    return float(east), float(north), float(along_track), float(cross_track)


def _fly(params: Params, nominal: Result) -> Record:
    """Fly one run and record its inputs and outcomes."""
    result = simulate(params)
    east, north, along_track, cross_track = footprint_offsets(result.r_impact_BE_E, nominal)
    return Record(
        dvmag_burn=params.dvmag_burn,
        burn_angle=params.burn_angle,
        burn_angle_oop=params.burn_angle_oop,
        dt_burn_offset=params.dt_burn_offset,
        beta=params.beta,
        density_factor=params.density_factor,
        impacted=result.impacted,
        downrange=result.downrange,
        dt_flight=result.dt_flight,
        peak_decel_g0=result.peak_decel_g0,
        lat_impact=result.lat_impact,
        lon_impact=result.lon_impact,
        east=east,
        north=north,
        along_track=along_track,
        cross_track=cross_track,
    )


def _fly_chunk(sampler: Sampler, nominal_params: Params, seeds: list[np.random.SeedSequence]) -> list[Record]:
    """Fly one run per seed. Runs in a worker process, so it flies its own nominal."""
    nominal = simulate(nominal_params)
    return [_fly(sampler(np.random.default_rng(seed)), nominal) for seed in seeds]


def map_runs(n: int, seed: int | list[int], fly_chunk: Callable[[list[np.random.SeedSequence]], list],
             workers: int = 1) -> list:
    """Call fly_chunk on the n run seeds of SeedSequence(seed).spawn(n); one result per run, in run order.

    fly_chunk takes a list of seeds and returns one result per seed, each drawn only
    from its own seed's stream, so a seed reproduces a batch exactly, whichever
    process flies each run and however many workers there are. With workers > 1
    the runs are split into chunks flown by a process pool; fly_chunk must then be
    picklable (a module-level function, or a functools.partial of one).
    """
    seeds = np.random.SeedSequence(seed).spawn(n)
    if workers <= 1:
        return fly_chunk(seeds)

    n_chunks = min(n, 4 * workers)  # a few chunks per worker evens out slow runs
    chunks = [seeds[k::n_chunks] for k in range(n_chunks)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        flown = list(pool.map(fly_chunk, chunks))
    results: list = [None] * n
    for k, chunk_results in enumerate(flown):
        results[k::n_chunks] = chunk_results
    return results


def run_batch(n: int, seed: int | list[int], sampler: Sampler = sample_params, nominal_params: Params | None = None,
              workers: int = 1) -> list[Record]:
    """Fly n runs, each with inputs drawn by sampler from its own random stream (map_runs).

    With workers > 1, sampler must be picklable. Footprint offsets are measured
    from the impact of nominal_params (default Params()).
    """
    nominal_params = Params() if nominal_params is None else nominal_params
    return map_runs(n, seed, partial(_fly_chunk, sampler, nominal_params), workers)


def _stats(values: np.ndarray) -> Stats:
    return Stats(
        mean=float(np.mean(values)),
        std=float(np.std(values, ddof=1)),
        p_low=float(np.percentile(values, P_LOW)),
        p_high=float(np.percentile(values, P_HIGH)),
    )


def containment_ellipse(along: np.ndarray, cross: np.ndarray, p: float = P_CONTAINMENT) -> Ellipse:
    """Ellipse expected to contain fraction p of impacts, assuming they are normal.

    For a 2D normal distribution, the squared Mahalanobis distance follows a
    chi-square law with 2 degrees of freedom, so the p-contour is at
    k^2 = -2 ln(1 - p) (7.01 for p = 0.97). Its semi-axes are k * sqrt(eigenvalues)
    of the sample covariance. p_empirical checks the normal assumption.
    """
    offsets = np.vstack((along, cross))
    center = offsets.mean(axis=1)
    P_footprint = np.cov(offsets)
    eigenvalues, eigenvectors = np.linalg.eigh(P_footprint)  # ascending
    eigenvalues = np.clip(eigenvalues, 0.0, None)  # a degenerate (line-shaped) footprint gives ~0
    k_squared = -2 * math.log(1 - p)
    # pinv instead of inv, so a degenerate footprint is measured within its line.
    deviation = offsets - center[:, None]
    mahalanobis_sq = np.einsum("in,ij,jn->n", deviation, np.linalg.pinv(P_footprint), deviation)
    return Ellipse(
        center_along=float(center[0]),
        center_cross=float(center[1]),
        semi_major=float(math.sqrt(k_squared * eigenvalues[1])),
        semi_minor=float(math.sqrt(k_squared * eigenvalues[0])),
        # An axis has no direction: report it within +-90 deg of along-track.
        angle=float(math.remainder(math.atan2(eigenvectors[1, 1], eigenvectors[0, 1]), math.pi)),
        p_nominal=p,
        p_empirical=float(np.mean(mahalanobis_sq <= k_squared)),
    )


def summarize(records: list[Record]) -> Summary:
    impacted = [r for r in records if r.impacted]
    along = np.array([r.along_track for r in impacted])
    cross = np.array([r.cross_track for r in impacted])
    return Summary(
        n_runs=len(records),
        n_impacted=len(impacted),
        downrange=_stats(np.array([r.downrange for r in impacted])),
        peak_decel_g0=_stats(np.array([r.peak_decel_g0 for r in impacted])),
        along_track=_stats(along),
        cross_track=_stats(cross),
        containment=containment_ellipse(along, cross),
    )


def write_csv(records: list[Record], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[fld.name for fld in fields(Record)])
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def running_stats(values: np.ndarray, n_points: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Running mean and running P_HIGH percentile after the first k runs.

    Evaluated at about n_points log-spaced values of k, which is enough to see
    convergence without recomputing a percentile after every single run.
    """
    k_eval = np.unique(np.geomspace(2, len(values), n_points).astype(int))
    mean_k = np.array([values[:k].mean() for k in k_eval])
    p_high_k = np.array([np.percentile(values[:k], P_HIGH) for k in k_eval])
    return k_eval, mean_k, p_high_k


def impacts_from_records(records: list[Record], nominal: Result, inclination: float) -> risk.Impacts:
    """The impact points of the runs that reached the ground, for risk.py.

    Runs still in orbit at dt_max are counted in n_runs; risk.py treats them as
    uncontrolled reentries within the orbit's inclination.
    """
    impacted = [r for r in records if r.impacted]
    return risk.Impacts(
        lat=np.array([r.lat_impact for r in impacted]),
        lon=np.array([r.lon_impact for r in impacted]),
        east=np.array([r.east for r in impacted]),
        north=np.array([r.north for r in impacted]),
        lat_nominal=nominal.lat_impact,
        lon_nominal=nominal.lon_impact,
        azimuth_nominal=nominal.azimuth_impact,
        n_runs=len(records),
        inclination=inclination,
    )


def footprint_lat_lon(along, cross, nominal: Result):
    """Latitude and longitude [rad] of along/cross-track offsets [m] from the nominal impact."""
    east, north = ls_from_along_cross(along, cross, nominal.azimuth_impact)
    return lat_lon_from_ls(east, north, nominal.lat_impact, nominal.lon_impact)


def plot(records: list[Record], summary: Summary, region: risk.ContainmentRegion, nominal: Result,
         report: risk.RiskReport | None = None) -> None:
    import matplotlib.pyplot as plt

    impacted = [r for r in records if r.impacted]
    ell = summary.containment
    theta = np.linspace(0, 2 * math.pi, 200)
    a_axis, c_axis = ell.semi_major * np.cos(theta), ell.semi_minor * np.sin(theta)
    along_ell = ell.center_along + a_axis * math.cos(ell.angle) - c_axis * math.sin(ell.angle)
    cross_ell = ell.center_cross + a_axis * math.sin(ell.angle) + c_axis * math.cos(ell.angle)
    label_ellipse = f"{ell.p_nominal:.0%} ellipse ({ell.p_empirical:.1%} of runs inside)"
    label_region = f"{region.p:.0%} region (holds {region.p_held_out:.1%} of runs left out of it)"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))

    # Impact footprint on the map: longitude/latitude with coastlines.
    lat_deg = np.degrees([r.lat_impact for r in impacted])
    lon_deg = np.degrees([r.lon_impact for r in impacted])
    track_lon_deg = np.degrees(nominal.lon_hist)
    track_lon_deg = np.where(np.abs(np.diff(track_lon_deg, prepend=track_lon_deg[0])) > 180, np.nan, track_lon_deg)
    ax1.plot(track_lon_deg, np.degrees(nominal.lat_hist), color="tab:gray", linewidth=0.8, label="nominal ground track")
    ax1.scatter(lon_deg, lat_deg, s=3, alpha=0.5, label="impacts")
    lat_ell, lon_ell = footprint_lat_lon(along_ell, cross_ell, nominal)
    ax1.plot(np.degrees(lon_ell), np.degrees(lat_ell), "k--", linewidth=1, label=label_ellipse)
    along_mesh, cross_mesh = np.meshgrid(region.along_grid, region.cross_grid, indexing="ij")
    lat_region, lon_region = footprint_lat_lon(along_mesh, cross_mesh, nominal)
    ax1.contour(np.degrees(lon_region), np.degrees(lat_region), region.density_grid, levels=[region.threshold],
                colors="tab:red", linewidths=1.2)
    ax1.plot([], [], color="tab:red", label=label_region)
    ax1.plot(np.degrees(nominal.lon_impact), np.degrees(nominal.lat_impact), "rx", markersize=10, label="nominal impact")
    if report is not None and report.top_cells:
        ax1.scatter(np.degrees([c.lon for c in report.top_cells]), np.degrees([c.lat for c in report.top_cells]),
                    s=30, marker="s", facecolors="none", edgecolors="k", label="top population cells")
    pad_deg = 10.0
    ax1.set(xlim=(lon_deg.min() - pad_deg, lon_deg.max() + pad_deg),
            ylim=(lat_deg.min() - pad_deg, lat_deg.max() + pad_deg),
            xlabel="Longitude [deg]", ylabel="Latitude [deg]",
            title=f"Impact footprint ({summary.n_impacted} runs)", aspect="equal")
    plot_coastlines(ax1)
    ax1.legend(loc="lower right", fontsize=8)

    # The same footprint in along/cross-track km, where its thin curved shape is visible.
    ax2.scatter([r.cross_track / 1e3 for r in impacted], [r.along_track / 1e3 for r in impacted], s=4, alpha=0.5)
    ax2.plot(cross_ell / 1e3, along_ell / 1e3, "k--", linewidth=1, label=label_ellipse)
    ax2.contour(region.cross_grid / 1e3, region.along_grid / 1e3, region.density_grid, levels=[region.threshold],
                colors="tab:red", linewidths=1.2)
    ax2.plot([], [], color="tab:red", label=label_region)
    ax2.plot(0, 0, "rx", markersize=10, label="nominal impact")
    ax2.set(xlabel="Cross-track [km] (+ right of track)", ylabel="Along-track [km]", title="Footprint shape")
    ax2.legend(loc="lower right", fontsize=8)

    k_eval, mean_k, p_high_k = running_stats(np.array([r.along_track for r in impacted]) / 1e3)
    ax3.plot(k_eval, mean_k, label="running mean")
    ax3.plot(k_eval, p_high_k, label=f"running {P_HIGH}th percentile")
    ax3.set_xscale("log")
    ax3.set(xlabel="Number of runs", ylabel="Along-track offset [km]", title="Convergence")
    ax3.legend()

    for ax in (ax1, ax2, ax3):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def print_summary(summary: Summary) -> None:
    print(f"Runs: {summary.n_runs}, reached the ground: {summary.n_impacted}")
    for label, stats in (("Along-track [km]", summary.along_track), ("Cross-track [km]", summary.cross_track)):
        print(
            f"{label:18s} mean {stats.mean / 1e3:+8.1f}, std {stats.std / 1e3:7.1f}, "
            f"{P_LOW}% {stats.p_low / 1e3:+8.1f}, {P_HIGH}% {stats.p_high / 1e3:+8.1f}"
        )
    g = summary.peak_decel_g0
    print(f"{'Peak decel [g0]':18s} mean {g.mean:8.2f}, std {g.std:7.2f}, {P_LOW}% {g.p_low:8.2f}, {P_HIGH}% {g.p_high:8.2f}")
    ell = summary.containment
    print(
        f"{ell.p_nominal:.0%} containment ellipse: {2 * ell.semi_major / 1e3:,.0f} km x {2 * ell.semi_minor / 1e3:,.1f} km, "
        f"major axis {math.degrees(ell.angle):+.2f} deg from along-track; {ell.p_empirical:.1%} of runs inside"
    )


def print_part450(region: risk.ContainmentRegion, ellipse: Ellipse, report: risk.RiskReport | None,
                  population_label: str | None) -> None:
    """The Part 450 table: each value, its limit, and the verdict."""
    print("\nPart 450: intact vehicle, everyone unsheltered")
    # verdict passes values under the limit: here more contained is better, so p goes in as the value.
    area_ellipse = math.pi * ellipse.semi_major * ellipse.semi_minor
    print(f"  {region.p:.0%} containment region (kernel density), 450.101(f): {region.area / 1e6:,.0f} km^2 "
          f"(ellipse {area_ellipse / 1e6:,.0f} km^2); holds {region.p_held_out:.1%} "
          f"+/- {region.p_held_out_se:.1%} of runs left out of it, needs {region.p:.0%}  "
          f"{risk.verdict(region.p, region.p_held_out, region.p_held_out_se).value}")
    if report is None:
        print("  No population grid given (--population PATH): skipping the casualty numbers.")
        return

    print(f"  Population: {population_label}; A_c = {report.casualty_area:.2f} m^2")
    expected_casualties, expected_casualties_se = report.expected_casualties, report.expected_casualties_se
    collective = risk.verdict(expected_casualties, risk.LIMIT_EXPECTED_CASUALTIES, expected_casualties_se)
    print(f"  Collective E_c, sample average  {expected_casualties:9.2e} +- {expected_casualties_se:8.2e}  "
          f"limit {risk.LIMIT_EXPECTED_CASUALTIES:.0e}  {collective.value}")
    expected_casualties_gridded = report.gridded.expected_casualties + report.expected_casualties_uncontrolled
    print(f"  Collective E_c, gridded         {expected_casualties_gridded:9.2e}  (same samples, binned per cell)")
    if report.expected_casualties_uncontrolled > 0:
        print(f"    of which uncontrolled reentry {report.expected_casualties_uncontrolled:9.2e}  "
              f"(runs still in orbit after the simulated time)")
    print(f"  Collective E_c, kernel density  {report.kde.expected_casualties:9.2e}  (smoothed)")
    kde = report.kde
    where = (f"at {math.degrees(kde.lat_max):+.2f}, {math.degrees(kde.lon_max):+.2f} deg"
             if not math.isnan(kde.lat_max) else "(nobody within reach)")
    individual = risk.verdict(kde.p_casualty_max, risk.LIMIT_P_CASUALTY)
    print(f"  Max individual P_c              {kde.p_casualty_max:9.2e}  {where}  "
          f"limit {risk.LIMIT_P_CASUALTY:.0e}  {individual.value}")
    if report.top_cells:
        print("  Population cells, largest gridded E_c first (450.135(c)):")
        print(f"    {'lat':>7s} {'lon':>8s} {'people':>10s} {'P(impact)':>10s} {'E_c grid':>9s} {'E_c kde':>9s} {'P_c':>9s}")
        for cell in report.top_cells:
            print(f"    {math.degrees(cell.lat):+7.2f} {math.degrees(cell.lon):+8.2f} {cell.people:10,.0f} "
                  f"{cell.p_impact:10.4f} {cell.expected_casualties:9.2e} {cell.expected_casualties_kde:9.2e} "
                  f"{cell.p_casualty:9.2e}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1000, help="number of runs (default 1000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--csv", default="mc_results.csv", help="where to write every run")
    parser.add_argument("--target", type=float, nargs=2, metavar=("LAT", "LON"),
                        help="retarget the nominal impact to this latitude/longitude [deg]")
    parser.add_argument("--population", help="population-count grid, ESRI ASCII (.asc), e.g. GPW v4.11")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"processes flying runs (default {DEFAULT_WORKERS})")
    parser.add_argument("--no-plot", action="store_true", help="skip the plots")
    args = parser.parse_args(argv)

    nominal_params = Params()
    if args.target is not None:
        nominal_params, miss = target_params(math.radians(args.target[0]), math.radians(args.target[1]))
        if miss > MISS_TOLERANCE:
            print(f"Could not reach the target: closest nominal impact misses by {miss / 1e3:,.1f} km")
            return 1
    nominal = simulate(nominal_params)
    print(f"Nominal impact: {math.degrees(nominal.lat_impact):+.3f} deg lat, {math.degrees(nominal.lon_impact):+.3f} deg lon")

    dt_wall_start = time.perf_counter()
    records = run_batch(args.n, args.seed, partial(sample_params, nominal=nominal_params), nominal_params, args.workers)
    dt_wall_batch = time.perf_counter() - dt_wall_start
    summary = summarize(records)
    impacts = impacts_from_records(records, nominal, nominal_params.i)
    kde = risk.impact_kde(impacts.east, impacts.north)
    region = risk.containment_region(kde, impacts.azimuth_nominal, P_CONTAINMENT)

    print_summary(summary)
    print(f"Batch runtime: {dt_wall_batch:.1f} s ({dt_wall_batch / args.n * 1e3:.1f} ms per run)")

    report = None
    if args.population:
        grid = load_gpw_asc(args.population)
        report = risk.assess_risk(impacts, kde, grid, risk.intact_casualty_area())
    print_part450(region, summary.containment, report, args.population)

    write_csv(records, args.csv)
    print(f"Wrote {len(records)} runs to {args.csv}")
    if not args.no_plot:
        plot(records, summary, region, nominal, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
