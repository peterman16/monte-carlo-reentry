"""Step 3b: deorbit-burn failure modes and the total risk of a flight (14 CFR 450.101).

Each flight is nominal or has exactly one failure mode. Each mode gets its own
Monte Carlo batch: its failure on top of the usual dispersions (sample_params).

  Conditional risk, 450.101(c):  E_c given the mode happens <= 1e-3, for each mode
  Total risk, 450.101(b)(1)(i):  E_c,total = sum of w_i * E_c,i <= 1e-4
  Individual risk, (b)(2)(i):    P_c,total(cell) = sum of w_i * P_c,i(cell) <= 1e-6

with weights w = (1 - sum of P_i, P_1, ..., P_m), nominal first (mode_weights).

The probabilities are ILLUSTRATIVE, not reliability data: the right order of
magnitude for a new vehicle, which 450.131 makes use conservative values.

Run:
    python failure_modes.py                       Point Nemo, 1000 runs per mode
    python failure_modes.py --target 28.5 -81.4 --n 500
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Protocol

import numpy as np

import risk
from geo import plot_coastlines
from monte_carlo import DEFAULT_WORKERS, Record, impacts_from_records, run_batch, sample_params
from population import PopulationGrid, load_gpw_asc
from reentry import Params, simulate
from targeting import MISS_TOLERANCE, target_params

P_UNDERBURN = 1e-2  # engine cuts off early, per flight [-] (illustrative)
P_OVERBURN = 5e-3  # engine cuts off late, per flight [-] (illustrative)
P_ATTITUDE = 5e-3  # attitude control fails during the burn, per flight [-] (illustrative)
UNDERBURN_FRACTION = (0.5, 0.95)  # burn magnitude as a fraction of nominal, uniform [-]
OVERBURN_FRACTION = (1.05, 1.3)  # [-]
ATTITUDE_CONE = math.radians(30.0)  # burn direction uniform within this half-angle of the nominal [rad]
LIMIT_EXPECTED_CASUALTIES_CONDITIONAL = 1e-3  # per failure mode, 450.101(c) [casualties]
POPULATION_PATH = Path(__file__).resolve().parent / "data" / "gpw_v4_population_count_rev11_2020_15_min.asc"
MIN_RUNS_FOR_KDE = 3  # fewer landed runs than this: no kernel density, only uncontrolled spread

class ModeSampler(Protocol):
    """Draws one run's inputs for an outcome, around the nominal."""

    def __call__(self, rng: np.random.Generator, nominal: Params) -> Params: ...


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------
def sample_underburn(rng: np.random.Generator, nominal: Params) -> Params:
    """The usual dispersions, then a burn cut short to UNDERBURN_FRACTION of nominal."""
    params = sample_params(rng, nominal)
    return replace(params, dvmag_burn=nominal.dvmag_burn * rng.uniform(*UNDERBURN_FRACTION))


def sample_overburn(rng: np.random.Generator, nominal: Params) -> Params:
    """The usual dispersions, then a burn running long to OVERBURN_FRACTION of nominal."""
    params = sample_params(rng, nominal)
    return replace(params, dvmag_burn=nominal.dvmag_burn * rng.uniform(*OVERBURN_FRACTION))


def sample_attitude_failure(rng: np.random.Generator, nominal: Params) -> Params:
    """The usual dispersions, then a burn direction uniform within ATTITUDE_CONE of retrograde.

    Uniform over the cone's cap: cos(angle off) uniform on [cos(cone), 1], direction
    around the axis uniform. In H the direction is (sin a cos b, -cos a cos b, sin b)
    for burn_angle a and burn_angle_oop b (reentry.initial_state), which gives a and b.
    """
    params = sample_params(rng, nominal)
    angle_off = math.acos(rng.uniform(math.cos(ATTITUDE_CONE), 1.0))
    angle_around = rng.uniform(0.0, 2 * math.pi)
    u_radial = math.sin(angle_off) * math.cos(angle_around)
    u_normal = math.sin(angle_off) * math.sin(angle_around)
    return replace(params,
                   burn_angle=nominal.burn_angle + math.atan2(u_radial, math.cos(angle_off)),
                   burn_angle_oop=nominal.burn_angle_oop + math.asin(u_normal))


@dataclass(frozen=True)
class FailureMode:
    name: str
    probability: float  # per flight [-]
    sampler: ModeSampler


FAILURE_MODES = (
    FailureMode("underburn", P_UNDERBURN, sample_underburn),
    FailureMode("overburn", P_OVERBURN, sample_overburn),
    FailureMode("attitude failure", P_ATTITUDE, sample_attitude_failure),
)


# ---------------------------------------------------------------------------
# Total risk
# ---------------------------------------------------------------------------
def mode_weights(p_modes: np.ndarray) -> np.ndarray:
    """Probability of each outcome of a flight, nominal first: (1 - sum of P_i, P_1, ..., P_m)."""
    p_modes = np.asarray(p_modes, dtype=float)
    return np.concatenate(([1.0 - p_modes.sum()], p_modes))


def total_expected_casualties(p_modes: np.ndarray, expected_casualties: np.ndarray,
                              expected_casualties_se: np.ndarray) -> tuple[float, float]:
    """E_c of the whole flight and its standard error, from each outcome's conditional E_c.

    p_modes:                probability of each failure mode per flight, shape (m,).
    expected_casualties:    conditional E_c of each outcome, NOMINAL FIRST, shape (m + 1,).
    expected_casualties_se: the standard error of each, same order, shape (m + 1,).

    Weight each outcome by its probability (mode_weights gives the weights, nominal
    first). The total is the weighted sum of the E_c values. The batches are
    independent, so the variance of the total is the sum of weight^2 * SE^2, and
    its standard error is the square root of that. Return (total, standard error)
    as floats.
    """
    weights = mode_weights(p_modes)
    expected_casualties = np.asarray(expected_casualties, dtype=float)
    expected_casualties_se = np.asarray(expected_casualties_se, dtype=float)

    total = np.sum(weights * expected_casualties)
    total_se = np.sqrt(np.sum(weights**2 * expected_casualties_se**2))

    return float(total), float(total_se)


# ---------------------------------------------------------------------------
# Running every outcome
# ---------------------------------------------------------------------------
@dataclass
class OutcomeResult:
    """One outcome (nominal or a failure mode): its batch and its conditional risk."""

    name: str
    probability: float  # per flight [-]
    records: list[Record]
    impacts: risk.Impacts
    report: risk.RiskReport


@dataclass
class TotalRisk:
    expected_casualties: float  # [casualties]
    expected_casualties_se: float  # [casualties]
    individual: risk.KdeRisk  # P_c,total in every cell, its maximum and where


def run_outcomes(nominal_params: Params, grid: PopulationGrid, n: int, seed: int, workers: int) -> list[OutcomeResult]:
    """Fly a batch for the nominal and for each failure mode and assess each one's risk.

    The nominal batch uses seed itself, so it matches monte_carlo.py with the same
    seed; failure mode k uses the independent stream [seed, k].
    """
    nominal = simulate(nominal_params)
    casualty_area = risk.intact_casualty_area()
    p_nominal = mode_weights(np.array([mode.probability for mode in FAILURE_MODES]))[0]
    outcomes = [("nominal", p_nominal, sample_params, seed)]
    outcomes += [(mode.name, mode.probability, mode.sampler, [seed, k]) for k, mode in enumerate(FAILURE_MODES, 1)]

    results = []
    for name, probability, sampler, outcome_seed in outcomes:
        records = run_batch(n, outcome_seed, partial(sampler, nominal=nominal_params), nominal_params, workers)
        impacts = impacts_from_records(records, nominal, nominal_params.i)
        kde = risk.impact_kde(impacts.east, impacts.north) if len(impacts.lat) >= MIN_RUNS_FOR_KDE else None
        results.append(OutcomeResult(name, probability, records, impacts,
                                     risk.assess_risk(impacts, kde, grid, casualty_area)))
    return results


def total_risk(results: list[OutcomeResult], grid: PopulationGrid) -> TotalRisk:
    p_modes = np.array([result.probability for result in results[1:]])
    expected_casualties, expected_casualties_se = total_expected_casualties(
        p_modes,
        np.array([result.report.expected_casualties for result in results]),
        np.array([result.report.expected_casualties_se for result in results]),
    )
    weights = mode_weights(p_modes)
    p_casualty_cell = sum(w * result.report.kde.p_casualty_cell for w, result in zip(weights, results))
    return TotalRisk(expected_casualties, expected_casualties_se, risk.kde_risk_from_cells(p_casualty_cell, grid))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _where(kde_risk: risk.KdeRisk) -> str:
    if math.isnan(kde_risk.lat_max):
        return ""
    return f"at {math.degrees(kde_risk.lat_max):+6.1f}, {math.degrees(kde_risk.lon_max):+7.1f}"


def print_report(results: list[OutcomeResult], total: TotalRisk) -> None:
    casualty_area = results[0].report.casualty_area
    print(f"\nFailure analysis: intact vehicle, A_c = {casualty_area:.2f} m^2, everyone unsheltered")
    print("Probabilities are illustrative, not reliability data.")
    print(f"  {'outcome':17s} {'P':>7s} {'landed':>7s} {'E_c given outcome':>22s}  {'limit':>6s}  {'verdict':17s} "
          f"{'max P_c given outcome':>22s}")
    for k, result in enumerate(results):
        report = result.report
        expected = f"{report.expected_casualties:9.2e} +- {report.expected_casualties_se:8.2e}"
        if k == 0:
            limit, verdict = "", ""  # the nominal is judged as part of the total
        else:
            limit = f"{LIMIT_EXPECTED_CASUALTIES_CONDITIONAL:.0e}"
            verdict = risk.verdict(report.expected_casualties, LIMIT_EXPECTED_CASUALTIES_CONDITIONAL,
                                   report.expected_casualties_se).value
        print(f"  {result.name:17s} {result.probability:7.4f} {result.impacts.fraction_landed:7.1%} {expected:>22s}  "
              f"{limit:>6s}  {verdict:17s} {report.kde.p_casualty_max:9.2e} {_where(report.kde)}")
    collective = risk.verdict(total.expected_casualties, risk.LIMIT_EXPECTED_CASUALTIES, total.expected_casualties_se)
    individual = risk.verdict(total.individual.p_casualty_max, risk.LIMIT_P_CASUALTY)
    print(f"  {'TOTAL per flight':17s} {1.0:7.4f} {'':7s} "
          f"{total.expected_casualties:9.2e} +- {total.expected_casualties_se:8.2e}  "
          f"{risk.LIMIT_EXPECTED_CASUALTIES:6.0e}  {collective.value}")
    print(f"  Max individual P_c per flight {total.individual.p_casualty_max:9.2e} {_where(total.individual)}  "
          f"limit {risk.LIMIT_P_CASUALTY:.0e}  {individual.value}")
    print("  'landed' is the share of runs down within the simulated time; the rest reenter uncontrolled later.")


def plot(results: list[OutcomeResult], nominal_params: Params) -> None:
    import matplotlib.pyplot as plt

    nominal = simulate(nominal_params)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    track_lon_deg = np.degrees(nominal.lon_hist)
    track_lon_deg = np.where(np.abs(np.diff(track_lon_deg, prepend=track_lon_deg[0])) > 180, np.nan, track_lon_deg)
    ax.plot(track_lon_deg, np.degrees(nominal.lat_hist), color="tab:gray", linewidth=0.8, label="nominal ground track")
    for result in results:
        ax.scatter(np.degrees(result.impacts.lon), np.degrees(result.impacts.lat), s=4, alpha=0.6,
                   label=f"{result.name} ({result.impacts.fraction_landed:.0%} landed)")
    ax.plot(np.degrees(nominal.lon_impact), np.degrees(nominal.lat_impact), "kx", markersize=10, label="nominal impact")
    inclination_deg = math.degrees(nominal_params.i)
    ax.axhspan(-inclination_deg, inclination_deg, color="tab:orange", alpha=0.06,
               label="where uncontrolled reentries can land")
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude [deg]", ylabel="Latitude [deg]",
           title="Impacts by outcome", aspect="equal")
    plot_coastlines(ax)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    plt.show()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1000, help="runs per outcome (default 1000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--target", type=float, nargs=2, metavar=("LAT", "LON"),
                        help="retarget the nominal impact to this latitude/longitude [deg]")
    parser.add_argument("--population", default=str(POPULATION_PATH), help="population-count grid, ESRI ASCII (.asc)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"processes flying runs (default {DEFAULT_WORKERS})")
    parser.add_argument("--no-plot", action="store_true", help="skip the plot")
    args = parser.parse_args(argv)

    nominal_params = Params()
    if args.target is not None:
        nominal_params, miss = target_params(math.radians(args.target[0]), math.radians(args.target[1]))
        if miss > MISS_TOLERANCE:
            print(f"Could not reach the target: closest nominal impact misses by {miss / 1e3:,.1f} km")
            return 1
    grid = load_gpw_asc(args.population)

    dt_wall_start = time.perf_counter()
    results = run_outcomes(nominal_params, grid, args.n, args.seed, args.workers)
    dt_wall = time.perf_counter() - dt_wall_start
    total = total_risk(results, grid)
    print_report(results, total)
    print(f"Runtime: {dt_wall:.0f} s for {len(results)} x {args.n} runs on {args.workers} workers")
    if not args.no_plot:
        plot(results, nominal_params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
