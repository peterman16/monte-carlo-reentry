"""Step 4: public risk of the vehicle breaking up into debris (14 CFR 450.101, debris per 450.121).

Two analyses on top of the usual dispersions (debris.py flies the pieces):

  natural breakup  every reentry ends in breakup at 72-84 km, so the debris replaces the
                   intact vehicle: E_c <= 1e-4, max individual P_c <= 1e-6, and the 97%
                   region of hazardous debris (450.101(f)).
  early breakup    a failure breaks the vehicle up at time t after the burn. At each t
                   along the reentry: the debris footprint, its 97% ellipse and E_c given
                   breakup then. With t uniform over the flight, the mode's conditional
                   E_c is checked against 1e-3 (450.101(c)).

  Collective risk: E_c = mean over runs of the sum, over that run's hazardous fragments, of
                   density(impact) * A_c,fragment (risk.run_expected_casualties)
  Individual risk: P_c(x) = sum over classes of (hazardous pieces of the class per flight)
                   * (impact density of the class at x) * A_c,class, a kernel density per class

Everyone is unsheltered. Pieces still in orbit at dt_max are spread over the orbit's
latitude band, as in risk.py. The fragment catalog is illustrative (debris.py).

Run:
    python breakup.py                                Point Nemo
    python breakup.py --target 28.5 -81.4 --n 200 --sweep-n 30 --times 8
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass

import numpy as np

import risk
from debris import FRAGMENT_CLASSES, FragmentClass, Debris, debris_from_runs, run_breakup_batch, run_breakup_sweep
from failure_modes import LIMIT_EXPECTED_CASUALTIES_CONDITIONAL, POPULATION_PATH
from geo import along_cross_from_ls, ls_offsets, plot_coastlines
from monte_carlo import DEFAULT_WORKERS, Ellipse, containment_ellipse, footprint_lat_lon
from population import PopulationGrid, load_gpw_asc
from reentry import Params, Result, earth_at_burn, fly_from, initial_state, simulate
from targeting import MISS_TOLERANCE, target_params

ALTITUDE_SWEEP_END = 78e3  # early breakups are swept from the burn to the nominal reaching this [m]
MIN_FRAGMENTS_FOR_KDE = 3  # a class with fewer hazardous landed pieces adds no individual risk


# ---------------------------------------------------------------------------
# Risk of one set of breakups
# ---------------------------------------------------------------------------
@dataclass
class DebrisRisk:
    expected_casualties: float  # [casualties]
    expected_casualties_se: float  # [casualties]
    run_casualties: np.ndarray  # (n_runs,) each run's expected casualties
    casualty_area_per_flight: float  # mean over runs of the hazardous pieces' summed A_c [m^2]
    fraction_hazardous: float  # share of pieces that can cause a casualty [-]
    kde: risk.KdeRisk | None  # individual risk, if assessed
    region: risk.ContainmentRegion | None  # 97% region of hazardous landed pieces, if assessed


def fragment_casualty_area(debris: Debris, classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES) -> np.ndarray:
    """A_c of each piece [m^2], from its class's projected area."""
    area_class = np.array([risk.casualty_area(c.area) for c in classes])
    return area_class[debris.fragment_class]


def assess_debris_risk(debris: Debris, grid: PopulationGrid, nominal: Result, inclination: float,
                       classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES, individual: bool = True,
                       region: bool = True) -> DebrisRisk:
    """Collective risk of a set of breakups; individual risk and the 97% region if asked.

    nominal is the intact nominal flight: its impact is the Ls origin (as everywhere).
    """
    casualty_area = fragment_casualty_area(debris, classes)
    hazardous_landed = debris.hazardous & debris.impacted
    hazardous_up = debris.hazardous & ~debris.impacted
    p_uncontrolled_cell = risk.uncontrolled_impact_density(grid, inclination)
    density_uncontrolled = float(np.sum(p_uncontrolled_cell * grid.count))
    density_impact = np.full(len(debris.run), density_uncontrolled)
    density_impact[debris.impacted] = grid.density_at(debris.lat[debris.impacted], debris.lon[debris.impacted])

    run_casualties = risk.run_expected_casualties(debris.run[debris.hazardous], density_impact[debris.hazardous],
                                                  casualty_area[debris.hazardous], debris.n_runs)
    expected_casualties, expected_casualties_se = risk.expected_casualties_from_runs(run_casualties)
    casualty_area_per_flight = float(casualty_area[debris.hazardous].sum() / debris.n_runs)

    kde_risk = None
    if individual:
        p_casualty_cell = np.zeros(grid.count.shape)
        for c in range(len(classes)):
            area_c = risk.casualty_area(classes[c].area)
            landed_c = hazardous_landed & (debris.fragment_class == c)
            n_up_c = np.count_nonzero(hazardous_up & (debris.fragment_class == c))
            p_casualty_cell += n_up_c / debris.n_runs * p_uncontrolled_cell * area_c
            if np.count_nonzero(landed_c) < MIN_FRAGMENTS_FOR_KDE:
                continue
            east, north = ls_offsets(debris.lat[landed_c], debris.lon[landed_c], nominal.lat_impact,
                                     nominal.lon_impact)
            pieces_per_flight = np.count_nonzero(landed_c) / debris.n_runs
            p_casualty_cell += risk.cell_risk_kde(risk.impact_kde(east, north), nominal.lat_impact,
                                                  nominal.lon_impact, grid,
                                                  pieces_per_flight * area_c).p_casualty_cell
        kde_risk = risk.kde_risk_from_cells(p_casualty_cell, grid)

    containment = None
    if region and np.count_nonzero(hazardous_landed) >= MIN_FRAGMENTS_FOR_KDE:
        east, north = ls_offsets(debris.lat[hazardous_landed], debris.lon[hazardous_landed], nominal.lat_impact,
                                 nominal.lon_impact)
        containment = risk.containment_region(risk.impact_kde(east, north), nominal.azimuth_impact)

    return DebrisRisk(expected_casualties, expected_casualties_se, run_casualties, casualty_area_per_flight,
                      float(np.mean(debris.hazardous)), kde_risk, containment)


# ---------------------------------------------------------------------------
# Early breakup along the reentry
# ---------------------------------------------------------------------------
@dataclass
class SweepPoint:
    """Breakup at one time after the burn: where the vehicle is, and where its debris lands."""

    dt_breakup: float  # after the burn [s]
    altitude: float  # nominal vehicle at that time [m]
    lat_vehicle: float  # [rad]
    lon_vehicle: float  # [rad]
    fraction_early: float  # share of runs not yet at their natural breakup [-]
    fraction_landed: float  # share of hazardous pieces down within dt_max; the rest reenter uncontrolled [-]
    risk: DebrisRisk  # collective risk given breakup at this time
    ellipse: Ellipse | None  # 97% normal-approximation ellipse of hazardous landed pieces, along/cross-track
    lat_debris: np.ndarray  # hazardous landed pieces [rad]
    lon_debris: np.ndarray  # [rad]


@dataclass
class Sweep:
    points: list[SweepPoint]
    expected_casualties: float  # given an early-breakup failure at a time uniform over the sweep [casualties]
    expected_casualties_se: float  # [casualties]


def sweep_times(nominal_params: Params, n_times: int) -> tuple[np.ndarray, Result]:
    """Breakup times after the burn: midpoints of n_times equal slices of the nominal's flight to ALTITUDE_SWEEP_END.

    Midpoints, so their plain average is the average over a breakup time uniform
    over the flight. Also returns the nominal's flight to there, with those times in its history.
    """
    earth = earth_at_burn(nominal_params)
    to_end = fly_from(nominal_params, earth, earth.t_tt_burn, initial_state(nominal_params),
                      altitude_stop=ALTITUDE_SWEEP_END)
    dt_breakups = (np.arange(n_times) + 0.5) / n_times * to_end.dt_flight
    track = fly_from(nominal_params, earth, earth.t_tt_burn, initial_state(nominal_params),
                     altitude_stop=ALTITUDE_SWEEP_END, t_tt_extra=earth.t_tt_burn + dt_breakups)
    return dt_breakups, track


def run_sweep(nominal_params: Params, nominal: Result, grid: PopulationGrid, n: int, n_times: int,
              seed: int | list[int], workers: int) -> Sweep:
    dt_breakups, track = sweep_times(nominal_params, n_times)
    flights = run_breakup_sweep(n, seed, nominal_params, dt_breakups, workers)  # [run][time]
    points = []
    run_casualties = np.zeros((n, n_times))
    for k, dt_breakup in enumerate(dt_breakups):
        runs = [flight[k] for flight in flights]
        debris = debris_from_runs(runs)
        debris_risk = assess_debris_risk(debris, grid, nominal, nominal_params.i, individual=False, region=False)
        run_casualties[:, k] = debris_risk.run_casualties
        landed = debris.hazardous & debris.impacted
        ellipse = None
        if np.count_nonzero(landed) >= MIN_FRAGMENTS_FOR_KDE:
            east, north = ls_offsets(debris.lat[landed], debris.lon[landed], nominal.lat_impact, nominal.lon_impact)
            along, cross = along_cross_from_ls(east, north, nominal.azimuth_impact)
            ellipse = containment_ellipse(along, cross)
        i_track = int(np.searchsorted(track.t_tt_hist, track.t_tt_hist[0] + dt_breakup))
        points.append(SweepPoint(float(dt_breakup), float(track.altitude_hist[i_track]),
                                 float(track.lat_hist[i_track]), float(track.lon_hist[i_track]),
                                 float(np.mean([not run.natural for run in runs])),
                                 float(np.count_nonzero(landed) / max(np.count_nonzero(debris.hazardous), 1)),
                                 debris_risk, ellipse,
                                 debris.lat[landed], debris.lon[landed]))
    # Breakup time uniform over the sweep: each run's average over the times; runs are the samples.
    expected_casualties, expected_casualties_se = risk.expected_casualties_from_runs(run_casualties.mean(axis=1))
    return Sweep(points, expected_casualties, expected_casualties_se)


def ellipse_outline_lat_lon(ellipse: Ellipse, nominal: Result, n_points: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude [rad] of points around a footprint ellipse (along/cross-track from nominal impact)."""
    theta = np.linspace(0.0, 2 * math.pi, n_points)
    a, b = ellipse.semi_major * np.cos(theta), ellipse.semi_minor * np.sin(theta)
    c, s = math.cos(ellipse.angle), math.sin(ellipse.angle)
    along = ellipse.center_along + a * c - b * s
    cross = ellipse.center_cross + a * s + b * c
    return footprint_lat_lon(along, cross, nominal)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _where(kde_risk: risk.KdeRisk) -> str:
    if math.isnan(kde_risk.lat_max):
        return ""
    return f"at {math.degrees(kde_risk.lat_max):+.1f}, {math.degrees(kde_risk.lon_max):+.1f} deg"


def print_natural(natural: DebrisRisk, debris: Debris, classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES) -> None:
    print(f"\nNatural breakup at 72-84 km: {debris.n_runs} flights, "
          f"{len(debris.run) // debris.n_runs} surviving pieces each (illustrative catalog), everyone unsheltered")
    print(f"  {'class':19s} {'count':>5s} {'A_c each':>9s} {'hazardous':>10s} {'median KE':>10s}")
    for c, fragment_class in enumerate(classes):
        mine = debris.fragment_class == c
        kinetic_energy = debris.kinetic_energy[mine & debris.impacted]
        median = f"{np.median(kinetic_energy):8.0f} J" if kinetic_energy.size else ""
        print(f"  {fragment_class.name:19s} {fragment_class.count:5d} {risk.casualty_area(fragment_class.area):7.2f}"
              f" m2 {np.mean(debris.hazardous[mine]):10.0%} {median:>10s}")
    print(f"  Casualty area per flight: {natural.casualty_area_per_flight:.1f} m^2 of hazardous debris "
          f"(intact vehicle: {risk.intact_casualty_area():.1f} m^2)")
    collective = risk.verdict(natural.expected_casualties, risk.LIMIT_EXPECTED_CASUALTIES,
                              natural.expected_casualties_se)
    print(f"  E_c          {natural.expected_casualties:9.2e} +- {natural.expected_casualties_se:8.2e}   "
          f"limit {risk.LIMIT_EXPECTED_CASUALTIES:.0e}  {collective.value}")
    if natural.kde is not None:
        individual = risk.verdict(natural.kde.p_casualty_max, risk.LIMIT_P_CASUALTY)
        print(f"  max P_c      {natural.kde.p_casualty_max:9.2e} {_where(natural.kde)}   "
              f"limit {risk.LIMIT_P_CASUALTY:.0e}  {individual.value}")
    if natural.region is not None:
        print(f"  97% debris region: {natural.region.area / 1e6:,.0f} km^2 "
              f"({natural.region.p_held_out:.1%} of hazardous pieces left out of it fall inside)")


def print_sweep(sweep: Sweep, n: int) -> None:
    print(f"\nEarly breakup (failure) along the reentry: {n} flights at each time, separation up to 50 m/s")
    print(f"  {'t after burn':>12s} {'altitude':>9s} {'vehicle lat, lon':>17s} {'early':>6s} {'landed':>7s} "
          f"{'E_c given breakup':>22s} {'97% ellipse':>21s}")
    for point in sweep.points:
        ellipse = ""
        if point.ellipse is not None:
            ellipse = f"{point.ellipse.semi_major / 1e3:7,.0f} x {point.ellipse.semi_minor / 1e3:5,.0f} km"
        print(f"  {point.dt_breakup / 60:9.1f} min {point.altitude / 1e3:6.0f} km "
              f"{math.degrees(point.lat_vehicle):+7.1f}, {math.degrees(point.lon_vehicle):+7.1f} "
              f"{point.fraction_early:6.0%} {point.fraction_landed:7.0%} {point.risk.expected_casualties:9.2e} +- "
              f"{point.risk.expected_casualties_se:8.2e} {ellipse:>21s}")
    verdict = risk.verdict(sweep.expected_casualties, LIMIT_EXPECTED_CASUALTIES_CONDITIONAL,
                           sweep.expected_casualties_se)
    print(f"  Given an early breakup at a uniformly random time: E_c {sweep.expected_casualties:9.2e} +- "
          f"{sweep.expected_casualties_se:8.2e}  limit {LIMIT_EXPECTED_CASUALTIES_CONDITIONAL:.0e}  {verdict.value}")
    print("  'early': share of flights not yet at their natural breakup (the rest break up naturally).")
    print("  'landed': share of hazardous pieces down within the simulated time; the rest reenter uncontrolled.")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot(debris: Debris, natural: DebrisRisk, sweep: Sweep | None, nominal: Result,
         classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 7))
    for c, fragment_class in enumerate(classes):
        mine = (debris.fragment_class == c) & debris.impacted
        style = {} if np.any(debris.hazardous[mine]) else {"color": "lightgray"}
        ax.scatter(np.degrees(debris.lon[mine]), np.degrees(debris.lat[mine]), s=4, alpha=0.6,
                   label=fragment_class.name, **style)
    if natural.region is not None:
        region = natural.region
        along_mesh, cross_mesh = np.meshgrid(region.along_grid, region.cross_grid, indexing="ij")
        lat_region, lon_region = footprint_lat_lon(along_mesh, cross_mesh, nominal)
        ax.contour(np.degrees(lon_region), np.degrees(lat_region), region.density_grid, levels=[region.threshold],
                   colors="tab:red")
        ax.plot([], [], color="tab:red", label=f"97% region of hazardous debris ({region.area / 1e6:,.0f} km^2)")
    ax.plot(np.degrees(nominal.lon_impact), np.degrees(nominal.lat_impact), "kx", markersize=10,
            label="nominal intact impact")
    ax.set(xlabel="Longitude [deg]", ylabel="Latitude [deg]", title="Natural breakup: where the pieces land")
    ax.set_aspect(1 / math.cos(nominal.lat_impact))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, markerscale=3)
    fig.tight_layout()

    if sweep is not None:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [2, 1]})
        lon_track = np.degrees(nominal.lon_hist)
        lon_track = np.where(np.abs(np.diff(lon_track, prepend=lon_track[0])) > 180, np.nan, lon_track)
        ax0.plot(lon_track, np.degrees(nominal.lat_hist), color="tab:gray", linewidth=0.8, label="nominal ground track")
        colors = plt.cm.viridis(np.linspace(0, 1, len(sweep.points)))
        for point, color in zip(sweep.points, colors):
            ax0.scatter(np.degrees(point.lon_debris), np.degrees(point.lat_debris), s=1, color=color, alpha=0.3)
            ax0.plot(np.degrees(point.lon_vehicle), np.degrees(point.lat_vehicle), "^", color=color, markersize=8)
            if point.ellipse is not None:
                lat_e, lon_e = ellipse_outline_lat_lon(point.ellipse, nominal)
                ax0.plot(np.degrees(lon_e), np.degrees(lat_e), color=color,
                         label=f"breakup at {point.dt_breakup / 60:.0f} min")
        ax0.plot(np.degrees(nominal.lon_impact), np.degrees(nominal.lat_impact), "kx", markersize=10)
        ax0.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude [deg]", ylabel="Latitude [deg]", aspect="equal",
                title="Early breakup: vehicle (triangle) and its debris' 97% ellipse")
        plot_coastlines(ax0)
        ax0.grid(True, alpha=0.3)
        ax0.legend(fontsize=7, loc="lower left")

        dt_min = [point.dt_breakup / 60 for point in sweep.points]
        expected = np.array([point.risk.expected_casualties for point in sweep.points])
        expected_se = np.array([point.risk.expected_casualties_se for point in sweep.points])
        ax1.errorbar(dt_min, expected, yerr=2 * expected_se, fmt="o-", capsize=3, label="E_c given breakup (+-2 SE)")
        ax1.axhline(LIMIT_EXPECTED_CASUALTIES_CONDITIONAL, color="tab:red", linestyle="--",
                    label="conditional limit 1e-3")
        ax1.set(xlabel="Breakup time after burn [min]", ylabel="E_c given breakup",
                title="Risk of breaking up at each time")
        ax1.set_yscale("symlog", linthresh=1e-9)  # log scale that still shows zero
        ax1.set_ylim(bottom=0)
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)
        fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=200, help="flights for the natural breakup (default 200)")
    parser.add_argument("--sweep-n", type=int, default=30, help="flights per early-breakup time (default 30)")
    parser.add_argument("--times", type=int, default=8, help="early-breakup times along the reentry (default 8)")
    parser.add_argument("--no-sweep", action="store_true", help="natural breakup only")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--target", type=float, nargs=2, metavar=("LAT", "LON"),
                        help="retarget the nominal impact to this latitude/longitude [deg]")
    parser.add_argument("--population", default=str(POPULATION_PATH), help="population-count grid, ESRI ASCII (.asc)")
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
    grid = load_gpw_asc(args.population)
    nominal = simulate(nominal_params)

    dt_wall_start = time.perf_counter()
    debris = debris_from_runs(run_breakup_batch(args.n, args.seed, nominal_params, args.workers))
    natural = assess_debris_risk(debris, grid, nominal, nominal_params.i)
    print_natural(natural, debris)
    print(f"  ({time.perf_counter() - dt_wall_start:.0f} s)")

    sweep = None
    if not args.no_sweep:
        dt_wall_start = time.perf_counter()
        sweep = run_sweep(nominal_params, nominal, grid, args.sweep_n, args.times, [args.seed, 1], args.workers)
        print_sweep(sweep, args.sweep_n)
        print(f"  ({time.perf_counter() - dt_wall_start:.0f} s)")
    if not args.no_plot:
        plot(debris, natural, sweep, nominal)
    return 0


if __name__ == "__main__":
    sys.exit(main())
