"""Step 2: Monte Carlo dispersion of the planar reentry in reentry.py.

Each run draws one random set of uncertain inputs with sample_params(rng),
flies it with reentry.simulate, and records the inputs and outcomes.

Run:
    python monte_carlo.py                  1000 runs, seed 42, plots
    python monte_carlo.py --n 200 --seed 7 --no-plot

Names follow gnc-conventions v1.0 (docs/gnc-conventions/CONVENTIONS.md).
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

from reentry import Params, simulate

# ---------------------------------------------------------------------------
# Dispersions: one sigma of each uncertain input (SI units)
# ---------------------------------------------------------------------------
SIGMA_DVMAG_BURN = 1.0  # burn magnitude, normal [m/s]
SIGMA_BURN_ANGLE = math.radians(1.0)  # burn pointing, normal [rad]
SIGMA_LN_BETA = 0.1  # ballistic coefficient, lognormal: sigma of ln(beta) [-]
SIGMA_LN_DENSITY_FACTOR = 0.2  # density multiplier, lognormal: sigma of ln(factor) [-]

P_LOW = 0.135  # lower percentile reported, the -3 sigma equivalent [%]
P_HIGH = 99.865  # upper percentile reported, the +3 sigma equivalent [%]


# ---------------------------------------------------------------------------
# YOUR PART
# ---------------------------------------------------------------------------
def sample_params(rng: np.random.Generator) -> Params:

    """Draw one random set of inputs and return it as a Params.

    Start from the nominal Params() and disperse these four, independently:

      dvmag_burn      normal, mean = nominal, sigma = SIGMA_DVMAG_BURN
      burn_angle      normal, mean = nominal, sigma = SIGMA_BURN_ANGLE (radians)
      beta            lognormal, median = nominal, sigma of ln = SIGMA_LN_BETA
      density_factor  lognormal, median = nominal, sigma of ln = SIGMA_LN_DENSITY_FACTOR

    Draw only from `rng` (never np.random.* directly), so a seed reproduces a batch.
    Look up rng.normal and rng.lognormal: what does lognormal's `mean` argument
    mean, and how does it relate to the median you want?

    Test it with:  python -m pytest test_monte_carlo.py
    """
    
    nominal = Params()

    rng_dvmag_burn = rng.normal(nominal.dvmag_burn, SIGMA_DVMAG_BURN)
    rng_burn_angle = rng.normal(nominal.burn_angle, SIGMA_BURN_ANGLE)
    rng_beta = rng.lognormal(np.log(nominal.beta), SIGMA_LN_BETA)
    rng_density_factor = rng.lognormal(np.log(nominal.density_factor), SIGMA_LN_DENSITY_FACTOR)

    return Params(dvmag_burn=rng_dvmag_burn, burn_angle=rng_burn_angle, beta=rng_beta, density_factor=rng_density_factor)



# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
@dataclass
class Record:
    """One Monte Carlo run: its sampled inputs and its outcomes (SI units)."""

    dvmag_burn: float  # [m/s]
    burn_angle: float  # [rad]
    beta: float  # [kg/m^2]
    density_factor: float  # [-]
    impacted: bool
    downrange: float  # [m]
    dt_flight: float  # [s]
    peak_decel_g0: float  # [g0]


@dataclass
class Stats:
    mean: float
    std: float  # sample standard deviation (ddof = 1)
    p_low: float  # P_LOW percentile
    p_high: float  # P_HIGH percentile


@dataclass
class Summary:
    n_runs: int
    n_impacted: int  # statistics below use only runs that reached the ground
    downrange: Stats  # [m]
    peak_decel_g0: Stats  # [g0]


Sampler = Callable[[np.random.Generator], Params]


def run_batch(n: int, seed: int, sampler: Sampler = sample_params) -> list[Record]:
    """Fly n runs with inputs drawn by sampler from one seeded generator."""
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(n):
        params = sampler(rng)
        result = simulate(params)
        records.append(
            Record(
                dvmag_burn=params.dvmag_burn,
                burn_angle=params.burn_angle,
                beta=params.beta,
                density_factor=params.density_factor,
                impacted=result.impacted,
                downrange=result.downrange,
                dt_flight=result.dt_flight,
                peak_decel_g0=result.peak_decel_g0,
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


def summarize(records: list[Record]) -> Summary:
    impacted = [r for r in records if r.impacted]
    return Summary(
        n_runs=len(records),
        n_impacted=len(impacted),
        downrange=_stats(np.array([r.downrange for r in impacted])),
        peak_decel_g0=_stats(np.array([r.peak_decel_g0 for r in impacted])),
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


def plot(records: list[Record], summary: Summary, downrange_nominal: float) -> None:
    import matplotlib.pyplot as plt

    impacted = [r for r in records if r.impacted]
    ddownrange_km = (np.array([r.downrange for r in impacted]) - downrange_nominal) / 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.hist(ddownrange_km, bins=40)
    for p, label in ((summary.downrange.p_low, f"{P_LOW}%"), (summary.downrange.p_high, f"{P_HIGH}%")):
        ax1.axvline((p - downrange_nominal) / 1e3, color="k", linestyle="--", linewidth=1)
        ax1.annotate(label, ((p - downrange_nominal) / 1e3, ax1.get_ylim()[1] * 0.95), ha="center")
    ax1.set(
        xlabel="Impact downrange relative to nominal [km]",
        ylabel="Runs",
        title=f"Impact dispersion ({summary.n_impacted} runs)",
    )

    k_eval, mean_k, p_high_k = running_stats(ddownrange_km)
    ax2.plot(k_eval, mean_k, label="running mean")
    ax2.plot(k_eval, p_high_k, label=f"running {P_HIGH}th percentile")
    ax2.set_xscale("log")
    ax2.set(xlabel="Number of runs", ylabel="Downrange relative to nominal [km]", title="Convergence")
    ax2.legend()

    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def print_summary(summary: Summary, downrange_nominal: float) -> None:
    print(f"Runs: {summary.n_runs}, reached the ground: {summary.n_impacted}")
    dr = summary.downrange
    print(
        f"Downrange vs nominal [km]: mean {(dr.mean - downrange_nominal) / 1e3:+.1f}, "
        f"std {dr.std / 1e3:.1f}, {P_LOW}% {(dr.p_low - downrange_nominal) / 1e3:+.1f}, "
        f"{P_HIGH}% {(dr.p_high - downrange_nominal) / 1e3:+.1f}"
    )
    g = summary.peak_decel_g0
    print(
        f"Peak decel [g0]:           mean {g.mean:.2f}, std {g.std:.2f}, "
        f"{P_LOW}% {g.p_low:.2f}, {P_HIGH}% {g.p_high:.2f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1000, help="number of runs (default 1000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--csv", default="mc_results.csv", help="where to write every run")
    parser.add_argument("--no-plot", action="store_true", help="skip the plots")
    args = parser.parse_args(argv)

    downrange_nominal = simulate(Params()).downrange
    dt_wall_start = time.perf_counter()
    records = run_batch(args.n, args.seed)
    dt_wall_batch = time.perf_counter() - dt_wall_start
    summary = summarize(records)

    print_summary(summary, downrange_nominal)
    print(f"Batch runtime: {dt_wall_batch:.1f} s ({dt_wall_batch / args.n * 1e3:.1f} ms per run)")
    write_csv(records, args.csv)
    print(f"Wrote {len(records)} runs to {args.csv}")
    if not args.no_plot:
        plot(records, summary, downrange_nominal)
    return 0


if __name__ == "__main__":
    sys.exit(main())
