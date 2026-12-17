"""Step 3: turn the Monte Carlo impact footprint into 14 CFR Part 450 risk numbers.

One intact vehicle reaches the ground; everyone is unsheltered. A person is a
casualty (14 CFR 401.7: serious injury or death) if the vehicle lands within
the casualty area A_c around them.

  Collective risk, 450.101(b)(1)(i):  E_c = E[population density at impact] * A_c <= 1e-4
  Individual risk, 450.101(b)(2)(i):  P_c(x) = (impact probability per m^2 at x) * A_c <= 1e-6
  Containment, 450.133:               the region holding 97% of impacts

E_c is computed three ways, as cross-checks:
  sample   the Monte Carlo average of density(impact) * A_c, with its standard error
  gridded  sum over cells of P(impact in cell) * density * A_c, P from a 2D histogram
           (the same quantity binned independently, and per cell, which gives the
           population centers 450.135(c) asks for)
  kde      sum over cells of people * P_c, with P_c from a kernel density estimate of
           the impacts (smooth: nonzero in cells no sample happened to hit)

One kernel density estimate (impact_kde, over Ls east/north) serves both the
individual risk and the containment region.

Runs still in orbit at dt_max reenter uncontrolled later, at an unknown time:
their impact is spread over the orbit's latitude band (uncontrolled_impact_density).

Population centers are approximated by population-grid cells (15 arc-minutes,
about 28 km, for GPW); aggregating cells into named places is not modelled.
Plain SI snake_case names for quantities gnc-conventions has no token for yet
(see ROADMAP.md, Conventions).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde

from reentry_mc.geo import R_EARTH, along_cross_from_ls, ls_from_along_cross, ls_offsets
from reentry_mc.population import PopulationGrid

AREA_VEHICLE = 5.0  # intact vehicle's projected area [m^2]
AREA_PERSON = 0.36  # a standing person's projected area, 0.6 m x 0.6 m [m^2]
LIMIT_EXPECTED_CASUALTIES = 1e-4  # collective public risk, 450.101(b)(1)(i) [casualties]
LIMIT_P_CASUALTY = 1e-6  # individual public risk, 450.101(b)(2)(i) [-]
P_CONTAINMENT = 0.97  # 450.133 [-]
CONTAINMENT_FOLDS = 5  # cross-validation folds for the share of runs a region holds
N_TOP_CELLS = 10  # population centers reported, 450.135(c)
N_SUB = 8  # most sub-points per cell side when averaging the impact density over a cell
KDE_REACH = 5.0  # cells farther than this many kernel widths from every impact are skipped


def casualty_area(area_object: float, area_person: float = AREA_PERSON) -> float:
    """A_c = (sqrt(A_object) + sqrt(A_person))^2 [m^2] for one falling object.

    The object hits a person if their centers come closer than the sum of their
    half-widths, so the widths add: square object plus square person.
    """
    return (math.sqrt(area_object) + math.sqrt(area_person)) ** 2


def intact_casualty_area(area_vehicle: float = AREA_VEHICLE, area_person: float = AREA_PERSON) -> float:
    """casualty_area of the intact vehicle [m^2]."""
    return casualty_area(area_vehicle, area_person)


class Verdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNSURE = "UNSURE (run more)"


def verdict(value: float, limit: float, value_se: float = 0.0) -> Verdict:
    """PASS or FAIL if the estimate is more than 2 standard errors from the limit, else UNSURE."""
    if value + 2 * value_se <= limit:
        return Verdict.PASS
    if value - 2 * value_se > limit:
        return Verdict.FAIL
    return Verdict.UNSURE


@dataclass
class Impacts:
    """Impact points of the runs that reached the ground, with the Ls frame they are measured in."""

    lat: np.ndarray  # [rad]
    lon: np.ndarray  # [rad]
    east: np.ndarray  # offset from the nominal impact, in Ls [m]
    north: np.ndarray  # [m]
    lat_nominal: float  # Ls origin: the nominal impact [rad]
    lon_nominal: float  # [rad]
    azimuth_nominal: float  # nominal arrival heading, from north toward east [rad]
    n_runs: int  # all runs, including those still in orbit at dt_max (uncontrolled reentry)
    inclination: float  # orbit inclination, which bounds where an uncontrolled reentry can land [rad]

    @property
    def fraction_landed(self) -> float:
        return len(self.lat) / self.n_runs


# ---------------------------------------------------------------------------
# Collective risk: expected casualties
# ---------------------------------------------------------------------------
def expected_casualties_sample(density_impact: np.ndarray, casualty_area: float) -> tuple[float, float]:
    """Monte Carlo estimate of E_c and its standard error.

    density_impact: population density at each run's impact point [people/m^2], one per run.
    casualty_area:  A_c [m^2].

    Each run's casualties are density_impact * casualty_area (people within A_c of
    the impact). E_c is their mean over the runs; the standard error of that mean
    is the sample standard deviation (ddof=1) divided by sqrt(number of runs).
    Return (E_c, standard error), both as floats.
    """
    run_casualties = density_impact * casualty_area
    if len(run_casualties) < 2:
        raise ValueError("need at least 2 runs to estimate E_c and its standard error")

    expected_casualties = np.mean(run_casualties)
    standard_error = np.std(run_casualties, ddof=1) / np.sqrt(len(run_casualties))

    return float(expected_casualties), float(standard_error)


def run_expected_casualties(run: np.ndarray, density_impact: np.ndarray, casualty_area: np.ndarray,
                            n_runs: int) -> np.ndarray:
    """Each run's expected casualties when a run drops many objects (debris): shape (n_runs,).

    run:            which run each object came from (0 .. n_runs - 1).
    density_impact: population density where each object landed [people/m^2].
    casualty_area:  each object's A_c [m^2].

    A run's casualties are the sum over its objects of density * A_c (objects are
    far apart compared with A_c, so their casualty areas don't overlap). Runs that
    dropped no objects count as zero.
    """
    return np.bincount(run, weights=density_impact * casualty_area, minlength=n_runs)


def expected_casualties_from_runs(run_casualties: np.ndarray) -> tuple[float, float]:
    """E_c and its standard error from each run's casualties.

    The runs are the independent samples, not the objects: the pieces of one
    breakup land together, so they are correlated.
    """
    if len(run_casualties) < 2:
        raise ValueError("need at least 2 runs to estimate E_c and its standard error")
    return (float(np.mean(run_casualties)),
            float(np.std(run_casualties, ddof=1) / math.sqrt(len(run_casualties))))


@dataclass
class CellRisk:
    """One population cell's share of the risk."""

    lat: float  # cell center [rad]
    lon: float  # cell center [rad]
    people: float  # [-]
    p_impact: float  # fraction of runs landing in the cell [-]
    expected_casualties: float  # gridded E_c contribution: p_impact * density * A_c [casualties]
    p_casualty: float = math.nan  # individual risk of a resident, kernel density [-]
    expected_casualties_kde: float = math.nan  # people * p_casualty [casualties]


def _cell_risk(grid: PopulationGrid, i: int, j: int, p_impact: np.ndarray, expected_casualties_cell: np.ndarray,
               p_casualty_cell: np.ndarray | None = None) -> CellRisk:
    p_casualty = math.nan if p_casualty_cell is None else float(p_casualty_cell[i, j])
    people = float(grid.count[i, j])
    return CellRisk(float(grid.lat_centers()[i]), float(grid.lon_centers()[j]), people, float(p_impact[i, j]),
                    float(expected_casualties_cell[i, j]), p_casualty, people * p_casualty)


@dataclass
class GriddedRisk:
    expected_casualties: float  # [casualties]
    p_impact: np.ndarray  # (n_lat, n_lon) fraction of runs landing in each cell
    expected_casualties_cell: np.ndarray  # (n_lat, n_lon) each cell's E_c contribution
    cells: list[CellRisk]  # cells that took hits, largest E_c contribution first


def expected_casualties_gridded(lat_impact, lon_impact, grid: PopulationGrid, casualty_area: float,
                                n_runs: int | None = None) -> GriddedRisk:
    """E_c = sum over cells of P(impact in cell) * density * A_c, P from a 2D histogram of the impacts.

    The histogram bins against the cell edges with np.histogram2d, independently of
    PopulationGrid.cell_index, which the sample average uses to look up densities.
    P is the fraction of n_runs (default: the number of impacts), so runs that did
    not land here count as landing nowhere in the grid.
    """
    lon_edges = np.arange(grid.count.shape[1] + 1) * grid.cell_size  # east of the grid's western edge
    hits, _, _ = np.histogram2d(np.asarray(lat_impact, dtype=float), grid.lon_east_of_west_edge(lon_impact),
                                bins=(grid.lat_edges(), lon_edges))
    p_impact = hits / (len(np.atleast_1d(lat_impact)) if n_runs is None else n_runs)
    expected_casualties_cell = p_impact * grid.density() * casualty_area

    i_hit, j_hit = np.nonzero(hits)
    order = np.argsort(-expected_casualties_cell[i_hit, j_hit], kind="stable")
    cells = [_cell_risk(grid, i, j, p_impact, expected_casualties_cell) for i, j in zip(i_hit[order], j_hit[order])]
    return GriddedRisk(float(expected_casualties_cell.sum()), p_impact, expected_casualties_cell, cells)


# ---------------------------------------------------------------------------
# Uncontrolled reentry: runs that are still in orbit at dt_max
# ---------------------------------------------------------------------------
def fraction_of_time_below(lat, inclination: float):
    """Fraction of a circular orbit's time spent south of latitude lat [rad].

    sin(lat) = sin(i) sin(u) with the argument of latitude u uniform in time, so
    F(lat) = 1/2 + arcsin(sin(lat) / sin(i)) / pi, clipped to [0, 1]. Its derivative,
    the time density cos(lat) / (pi sqrt(sin^2 i - sin^2 lat)), piles up near +-i.
    """
    ratio = np.clip(np.sin(np.asarray(lat, dtype=float)) / math.sin(inclination), -1.0, 1.0)
    return 0.5 + np.arcsin(ratio) / math.pi


def uncontrolled_impact_density(grid: PopulationGrid, inclination: float) -> np.ndarray:
    """Impact probability per m^2 in each cell for a reentry at an unknown time [1/m^2].

    The orbit drifts in longitude as the Earth turns under it, so longitude is
    uniform and latitude follows the time the orbit spends there.
    """
    p_row = np.diff(fraction_of_time_below(grid.lat_edges(), inclination))  # P(impact in each latitude row)
    p_cell = p_row * grid.cell_size / (2 * math.pi)
    return np.broadcast_to((p_cell / grid.cell_area())[:, None], grid.count.shape)


# ---------------------------------------------------------------------------
# Kernel density of the impacts: individual risk
# ---------------------------------------------------------------------------
def impact_kde(east: np.ndarray, north: np.ndarray) -> gaussian_kde:
    """Impact probability density [1/m^2] over Ls ground offsets, Scott's-rule bandwidth.

    Each impact becomes a small normal bump shaped like the whole footprint's
    covariance, scaled down by n^(-1/6); their average is the density.
    """
    return gaussian_kde(np.vstack((east, north)))


@njit(cache=True, parallel=True)
def _gaussian_sum(points: np.ndarray, dataset: np.ndarray, weights: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    """sum_i weights_i exp(-d_i^2 / 2) at each point, d_i the Mahalanobis distance to dataset point i (2D)."""
    a, b, c = inv_cov[0, 0], inv_cov[0, 1], inv_cov[1, 1]
    out = np.empty(points.shape[1])
    for q in prange(points.shape[1]):
        total = 0.0
        for i in range(dataset.shape[1]):
            dx, dy = points[0, q] - dataset[0, i], points[1, q] - dataset[1, i]
            total += weights[i] * math.exp(-0.5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy))
        out[q] = total
    return out


def kde_density(kde: gaussian_kde, points: np.ndarray) -> np.ndarray:
    """kde(points), compiled: the same sum as gaussian_kde.evaluate, about 30x faster on large grids.

    points has shape (2, m). Every kernel is summed (no cutoff), so it agrees with
    scipy to rounding.
    """
    points = np.ascontiguousarray(points, dtype=float).reshape(2, -1)
    norm = math.sqrt(np.linalg.det(2 * math.pi * kde.covariance))
    return _gaussian_sum(points, np.ascontiguousarray(kde.dataset), np.ascontiguousarray(kde.weights),
                         np.linalg.inv(kde.covariance)) / norm


@dataclass
class KdeRisk:
    p_casualty_max: float  # largest individual risk of anyone in the grid [-]
    lat_max: float  # cell center where it occurs [rad]
    lon_max: float  # [rad]
    expected_casualties: float  # smoothed E_c: sum of people * p_casualty [casualties]
    p_casualty_cell: np.ndarray  # (n_lat, n_lon) individual risk in each cell, 0 where not evaluated [-]


def where_max(kde_risk: KdeRisk) -> str:
    """Where the largest individual risk is, for a report line."""
    if math.isnan(kde_risk.lat_max):
        return "(nobody within reach)"
    return f"at {math.degrees(kde_risk.lat_max):+.2f}, {math.degrees(kde_risk.lon_max):+.2f} deg"


def cell_risk_kde(kde: gaussian_kde, lat_nominal: float, lon_nominal: float, grid: PopulationGrid,
                  casualty_area: float) -> KdeRisk:
    """Individual risk P_c = (impact density averaged over the cell) * A_c for each populated cell.

    kde is impact_kde of the impacts' Ls offsets from (lat_nominal, lon_nominal).
    Averaging over the cell is the risk of a resident placed uniformly in it; a
    cell-center value could miss a footprint narrower than the cell, so cells get
    n_sub x n_sub sub-points spaced at most half the narrowest kernel width apart
    (one point per cell when the kernels are wider than cells, as for failure
    modes; up to N_SUB per side for the thin nominal footprint).

    Only populated cells within KDE_REACH kernel widths of some impact (plus the
    cell's own size) are evaluated, measured in the kernel's own shape with a k-d
    tree; beyond that the density is negligible. A long, curved footprint so keeps
    the cells along it, not every cell in a circle around it.
    """
    p_casualty_cell = np.zeros(grid.count.shape)
    kernel_widths = np.sqrt(np.linalg.eigvalsh(kde.covariance))  # ascending [m]
    cell_width = grid.cell_size * R_EARTH  # north-south extent of a cell [m]
    n_sub = int(np.clip(math.ceil(cell_width / (0.5 * kernel_widths[0])), 1, N_SUB))

    i_pop, j_pop = np.nonzero(grid.count > 0)
    east_c, north_c = ls_offsets(grid.lat_centers()[i_pop], grid.lon_centers()[j_pop], lat_nominal, lon_nominal)
    whiten = np.linalg.inv(np.linalg.cholesky(kde.covariance))  # kernel shape -> unit circle
    tree = cKDTree((whiten @ kde.dataset).T)
    distance_whitened, _ = tree.query((whiten @ np.vstack((east_c, north_c))).T)
    near = distance_whitened <= KDE_REACH + cell_width * math.sqrt(2) / kernel_widths[0]
    i_cell, j_cell = i_pop[near], j_pop[near]
    if len(i_cell) == 0:
        return kde_risk_from_cells(p_casualty_cell, grid)

    lat_sub, lon_sub = grid.sub_points(i_cell, j_cell, n_sub)
    east_sub, north_sub = ls_offsets(lat_sub, lon_sub, lat_nominal, lon_nominal)
    density_impact = kde_density(kde, np.vstack((east_sub.ravel(), north_sub.ravel()))).reshape(
        east_sub.shape).mean(axis=1)
    p_casualty_cell[i_cell, j_cell] = density_impact * casualty_area
    return kde_risk_from_cells(p_casualty_cell, grid)


def kde_risk_from_cells(p_casualty_cell: np.ndarray, grid: PopulationGrid) -> KdeRisk:
    """Largest individual risk, where it is, and the smoothed E_c, from P_c in every cell."""
    if not np.any((grid.count > 0) & (p_casualty_cell > 0)):
        return KdeRisk(0.0, math.nan, math.nan, 0.0, p_casualty_cell)
    p_casualty_populated = np.where(grid.count > 0, p_casualty_cell, 0.0)
    i_max, j_max = np.unravel_index(np.argmax(p_casualty_populated), p_casualty_cell.shape)
    return KdeRisk(
        p_casualty_max=float(p_casualty_populated[i_max, j_max]),
        lat_max=float(grid.lat_centers()[i_max]),
        lon_max=float(grid.lon_centers()[j_max]),
        expected_casualties=float(np.sum(grid.count * p_casualty_cell)),
        p_casualty_cell=p_casualty_cell,
    )


# ---------------------------------------------------------------------------
# All of it together
# ---------------------------------------------------------------------------
@dataclass
class RiskReport:
    casualty_area: float  # [m^2]
    expected_casualties: float  # sample average [casualties]
    expected_casualties_se: float  # its standard error [casualties]
    expected_casualties_uncontrolled: float  # share from runs still in orbit at dt_max [casualties]
    gridded: GriddedRisk  # landed runs only; add expected_casualties_uncontrolled for the total
    kde: KdeRisk
    top_cells: list[CellRisk]  # 450.135(c): top ten, plus any above 1% / 10% of the limits


def assess_risk(impacts: Impacts, kde: gaussian_kde | None, grid: PopulationGrid, casualty_area: float) -> RiskReport:
    """Collective and individual risk of one batch over a population grid.

    Landed runs are placed where they hit; runs still in orbit at dt_max are spread
    over the orbit's latitude band (uncontrolled_impact_density). kde is impact_kde
    of the landed runs, or None if too few landed to build one.

    Population centers (cells) are ranked by their gridded E_c contribution. Cells
    beyond the top ten are added if their E_c exceeds 1% of the collective limit or
    their P_c exceeds 10% of the individual limit (450.135(c)).
    """
    n_up = impacts.n_runs - len(impacts.lat)
    p_uncontrolled_cell = uncontrolled_impact_density(grid, impacts.inclination)
    density_uncontrolled = float(np.sum(p_uncontrolled_cell * grid.count))  # people/m^2 where it lands, on average
    density_impact = np.concatenate((grid.density_at(impacts.lat, impacts.lon), np.full(n_up, density_uncontrolled)))
    expected_casualties, expected_casualties_se = expected_casualties_sample(density_impact, casualty_area)
    expected_casualties_uncontrolled = n_up / impacts.n_runs * density_uncontrolled * casualty_area

    gridded = expected_casualties_gridded(impacts.lat, impacts.lon, grid, casualty_area, impacts.n_runs)
    p_casualty_cell = (1 - impacts.fraction_landed) * p_uncontrolled_cell * casualty_area
    if kde is not None:
        p_casualty_landed = cell_risk_kde(kde, impacts.lat_nominal, impacts.lon_nominal, grid, casualty_area)
        p_casualty_cell = p_casualty_cell + impacts.fraction_landed * p_casualty_landed.p_casualty_cell
    kde_risk = kde_risk_from_cells(p_casualty_cell, grid)

    ranked = [(i, j) for i, j in zip(*np.nonzero(gridded.p_impact))]
    ranked.sort(key=lambda ij: gridded.expected_casualties_cell[ij], reverse=True)
    above = (gridded.expected_casualties_cell > 0.01 * LIMIT_EXPECTED_CASUALTIES) | (
        kde_risk.p_casualty_cell > 0.1 * LIMIT_P_CASUALTY)
    chosen = ranked[:N_TOP_CELLS]
    chosen += [ij for ij in ranked[N_TOP_CELLS:] if above[ij]]
    hit = set(ranked)
    chosen += [ij for ij in zip(*np.nonzero(above)) if ij not in hit]
    top_cells = [_cell_risk(grid, i, j, gridded.p_impact, gridded.expected_casualties_cell, kde_risk.p_casualty_cell)
                 for i, j in chosen]
    return RiskReport(casualty_area, expected_casualties, expected_casualties_se, expected_casualties_uncontrolled,
                      gridded, kde_risk, top_cells)


# ---------------------------------------------------------------------------
# Containment region
# ---------------------------------------------------------------------------
@dataclass
class ContainmentRegion:
    """Highest-density region of the impacts: inside, the density is at least threshold."""

    p: float  # fraction of impacts it is sized to hold [-]
    threshold: float  # density on its boundary [1/m^2]
    area: float  # [m^2]
    p_held_out: float  # fraction of runs inside a region built without them [-]
    p_held_out_se: float  # its standard error [-]
    along_grid: np.ndarray  # (n_grid,) along-track offsets [m]
    cross_grid: np.ndarray  # (n_grid,) cross-track offsets [m]
    density_grid: np.ndarray  # (n_grid, n_grid) density at (along_grid[i], cross_grid[j]) [1/m^2]


def _density_leave_one_out(kde: gaussian_kde) -> np.ndarray:
    """Density at each sample from the kernels of all the other samples.

    kde(x_i) = (1/n) sum_j K(x_i - x_j) includes the sample's own kernel K(0),
    which makes every sample look denser than a new impact at the same spot would.
    """
    n = kde.n
    kernel_peak = 1 / (2 * math.pi * math.sqrt(np.linalg.det(kde.covariance)))
    return (n * kde_density(kde, kde.dataset) - kernel_peak) / (n - 1)


def _held_out_coverage(kde: gaussian_kde, p: float, n_folds: int = CONTAINMENT_FOLDS) -> tuple[float, float]:
    """Fraction of runs inside a region built without them, and its standard error.

    The region's threshold is sized from the runs themselves, so counting those
    same runs gives p by construction and checks nothing. Here each run is scored
    against the region of the other folds (k-fold cross-validation), as a new
    impact would be.
    """
    n = kde.n
    inside = np.zeros(n, dtype=bool)
    for k in range(min(n_folds, n)):
        held = np.arange(k, n, n_folds)
        kde_rest = gaussian_kde(np.delete(kde.dataset, held, axis=1))
        threshold = np.quantile(_density_leave_one_out(kde_rest), 1 - p)
        inside[held] = kde_density(kde_rest, kde.dataset[:, held]) >= threshold
    p_inside = float(np.mean(inside))
    return p_inside, math.sqrt(p_inside * (1 - p_inside) / n)


def containment_region(kde: gaussian_kde, azimuth_nominal: float, p: float = P_CONTAINMENT,
                       n_grid: int = 300) -> ContainmentRegion:
    """Region holding fraction p of impacts: a density contour of the impact kernel density.

    The boundary is the density with fraction p of the samples above it, using
    leave-one-out densities (without that, the region comes out too small and
    holds ~96% of new impacts instead of 97%). It follows whatever shape the
    footprint has, a thin curved arc here, unlike the normal-approximation
    ellipse. It is mapped on an along/cross-track grid, where the arc is easy
    to resolve.
    """
    threshold = float(np.quantile(_density_leave_one_out(kde), 1 - p))

    along, cross = along_cross_from_ls(kde.dataset[0], kde.dataset[1], azimuth_nominal)
    turn = np.array(along_cross_from_ls(np.array([1.0, 0.0]), np.array([0.0, 1.0]), azimuth_nominal))  # (e, n) -> (a, c)
    margin = 4 * np.sqrt(np.diag(turn @ kde.covariance @ turn.T))
    along_grid = np.linspace(along.min() - margin[0], along.max() + margin[0], n_grid)
    cross_grid = np.linspace(cross.min() - margin[1], cross.max() + margin[1], n_grid)
    along_mesh, cross_mesh = np.meshgrid(along_grid, cross_grid, indexing="ij")
    east_mesh, north_mesh = ls_from_along_cross(along_mesh, cross_mesh, azimuth_nominal)
    density_grid = kde_density(kde, np.vstack((east_mesh.ravel(), north_mesh.ravel()))).reshape(along_mesh.shape)

    cell_area = (along_grid[1] - along_grid[0]) * (cross_grid[1] - cross_grid[0])
    p_held_out, p_held_out_se = _held_out_coverage(kde, p)
    return ContainmentRegion(
        p=p,
        threshold=threshold,
        area=float(np.count_nonzero(density_grid >= threshold) * cell_area),
        p_held_out=p_held_out,
        p_held_out_se=p_held_out_se,
        along_grid=along_grid,
        cross_grid=cross_grid,
        density_grid=density_grid,
    )
