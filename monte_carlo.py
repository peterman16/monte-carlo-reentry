"""Step 2: Monte Carlo dispersion of the 3D reentry in reentry.py.

Each run draws one random set of uncertain inputs with sample_params(rng),
flies it with reentry.simulate, and records the inputs and outcomes.

Run:
    python monte_carlo.py                  1000 runs, seed 42, plots
    python monte_carlo.py --n 200 --seed 7 --no-plot

Names follow gnc-conventions v1.1 (docs/gnc-conventions/CONVENTIONS.md).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import asdict, dataclass, fields
from typing import Callable

import numpy as np

from reentry import R_EARTH, Params, Result, simulate

# ---------------------------------------------------------------------------
# Dispersions: one sigma of each uncertain input (SI units)
# ---------------------------------------------------------------------------
SIGMA_DVMAG_BURN = 1.0  # burn magnitude, normal [m/s]
SIGMA_BURN_ANGLE = math.radians(1.0)  # burn pointing toward radial, normal [rad]
SIGMA_BURN_ANGLE_OOP = math.radians(1.0)  # burn pointing toward orbit normal, normal [rad]
SIGMA_DT_BURN_OFFSET = 1.0  # burn timing, normal [s]
SIGMA_LN_BETA = 0.1  # ballistic coefficient, lognormal: sigma of ln(beta) [-]
SIGMA_LN_DENSITY_FACTOR = 0.2  # density multiplier, lognormal: sigma of ln(factor) [-]

P_LOW = 0.135  # lower percentile reported, the -3 sigma equivalent [%]
P_HIGH = 99.865  # upper percentile reported, the +3 sigma equivalent [%]
P_CONTAINMENT = 0.97  # containment probability for the impact ellipse, 14 CFR 450.101(f) [-]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def sample_params(rng: np.random.Generator) -> Params:
    """Draw one random set of inputs and return it as a Params.

    Start from the nominal Params() and disperse these six, independently:

      dvmag_burn      normal, mean = nominal, sigma = SIGMA_DVMAG_BURN
      burn_angle      normal, mean = nominal, sigma = SIGMA_BURN_ANGLE (radians)
      burn_angle_oop  normal, mean = nominal, sigma = SIGMA_BURN_ANGLE_OOP (radians)
      dt_burn_offset  normal, mean = nominal, sigma = SIGMA_DT_BURN_OFFSET
      beta            lognormal, median = nominal, sigma of ln = SIGMA_LN_BETA
      density_factor  lognormal, median = nominal, sigma of ln = SIGMA_LN_DENSITY_FACTOR

    Draw only from `rng` (never np.random.* directly), so a seed reproduces a batch.
    """
    nominal = Params()

    rng_dvmag_burn = rng.normal(nominal.dvmag_burn, SIGMA_DVMAG_BURN)
    rng_burn_angle = rng.normal(nominal.burn_angle, SIGMA_BURN_ANGLE)
    rng_beta = rng.lognormal(np.log(nominal.beta), SIGMA_LN_BETA)
    rng_density_factor = rng.lognormal(np.log(nominal.density_factor), SIGMA_LN_DENSITY_FACTOR)
    rng_burn_angle_oop = rng.normal(nominal.burn_angle_oop, SIGMA_BURN_ANGLE_OOP)
    rng_dt_burn_offset = rng.normal(nominal.dt_burn_offset, SIGMA_DT_BURN_OFFSET)

    return Params(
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

    Azimuthal equidistant about the nominal impact: the offset's length is the
    great-circle distance and its direction is the bearing seen from nominal.
    """
    lat0, lon0 = nominal.lat_impact, nominal.lon_impact
    u_up_E = np.array([math.cos(lat0) * math.cos(lon0), math.cos(lat0) * math.sin(lon0), math.sin(lat0)])
    u_east_E = np.array([-math.sin(lon0), math.cos(lon0), 0.0])
    u_north_E = np.cross(u_up_E, u_east_E)
    C_LsE = np.array([u_east_E, u_north_E, u_up_E])  # rows: Ls axes (east, north, up) in E

    u_impact_Ls = C_LsE @ (r_impact_BE_E / np.linalg.norm(r_impact_BE_E))
    distance = R_EARTH * math.atan2(math.hypot(u_impact_Ls[0], u_impact_Ls[1]), u_impact_Ls[2])
    bearing = math.atan2(u_impact_Ls[0], u_impact_Ls[1])  # from north toward east
    east, north = distance * math.sin(bearing), distance * math.cos(bearing)
    heading_rel = bearing - nominal.azimuth_impact
    return east, north, distance * math.cos(heading_rel), distance * math.sin(heading_rel)


def run_batch(n: int, seed: int, sampler: Sampler = sample_params) -> list[Record]:
    """Fly n runs with inputs drawn by sampler from one seeded generator."""
    nominal = simulate(Params())
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(n):
        params = sampler(rng)
        result = simulate(params)
        east, north, along_track, cross_track = footprint_offsets(result.r_impact_BE_E, nominal)
        records.append(
            Record(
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
        )
    return records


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


def plot(records: list[Record], summary: Summary) -> None:
    import matplotlib.pyplot as plt

    impacted = [r for r in records if r.impacted]
    along_km = np.array([r.along_track for r in impacted]) / 1e3
    cross_km = np.array([r.cross_track for r in impacted]) / 1e3
    ell = summary.containment

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.scatter(cross_km, along_km, s=4, alpha=0.5)
    theta = np.linspace(0, 2 * math.pi, 200)
    a_axis, c_axis = ell.semi_major * np.cos(theta), ell.semi_minor * np.sin(theta)
    along_ell = ell.center_along + a_axis * math.cos(ell.angle) - c_axis * math.sin(ell.angle)
    cross_ell = ell.center_cross + a_axis * math.sin(ell.angle) + c_axis * math.cos(ell.angle)
    ax1.plot(cross_ell / 1e3, along_ell / 1e3, "k--", linewidth=1,
             label=f"{ell.p_nominal:.0%} ellipse ({ell.p_empirical:.1%} of runs inside)")
    ax1.plot(0, 0, "rx", markersize=10, label="nominal impact")
    ax1.set(xlabel="Cross-track [km] (+ right of track)", ylabel="Along-track [km]",
            title=f"Impact footprint ({summary.n_impacted} runs)")
    ax1.legend(loc="lower right")

    k_eval, mean_k, p_high_k = running_stats(along_km)
    ax2.plot(k_eval, mean_k, label="running mean")
    ax2.plot(k_eval, p_high_k, label=f"running {P_HIGH}th percentile")
    ax2.set_xscale("log")
    ax2.set(xlabel="Number of runs", ylabel="Along-track offset [km]", title="Convergence")
    ax2.legend()

    for ax in (ax1, ax2):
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1000, help="number of runs (default 1000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--csv", default="mc_results.csv", help="where to write every run")
    parser.add_argument("--no-plot", action="store_true", help="skip the plots")
    args = parser.parse_args(argv)

    nominal = simulate(Params())
    print(f"Nominal impact: {math.degrees(nominal.lat_impact):+.3f} deg lat, {math.degrees(nominal.lon_impact):+.3f} deg lon")
    dt_wall_start = time.perf_counter()
    records = run_batch(args.n, args.seed)
    dt_wall_batch = time.perf_counter() - dt_wall_start
    summary = summarize(records)

    print_summary(summary)
    print(f"Batch runtime: {dt_wall_batch:.1f} s ({dt_wall_batch / args.n * 1e3:.1f} ms per run)")
    write_csv(records, args.csv)
    print(f"Wrote {len(records)} runs to {args.csv}")
    if not args.no_plot:
        plot(records, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
