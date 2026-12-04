"""Step 3: turn the Monte Carlo impact footprint into 14 CFR Part 450 risk numbers.

One intact vehicle reaches the ground; everyone is unsheltered. A person is a
casualty (14 CFR 401.7: serious injury or death) if the vehicle lands within
the casualty area A_c around them.

  Collective risk, 450.101(b)(1)(i):  E_c = E[population density at impact] * A_c <= 1e-4
  Individual risk, 450.101(b)(2)(i):  P_c(x) = (impact probability per m^2 at x) * A_c <= 1e-6
  Containment, 450.101(f):            the region holding 97% of impacts

E_c is computed three ways, as cross-checks:
  sample   the Monte Carlo average of density(impact) * A_c, with its standard error
  gridded  sum over cells of P(impact in cell) * density * A_c, P from a 2D histogram
           (the same quantity binned independently, and per cell, which gives the
           population centers 450.135(c) asks for)
  kde      sum over cells of people * P_c, with P_c from a kernel density estimate of
           the impacts (smooth: nonzero in cells no sample happened to hit)

One kernel density estimate (impact_kde, over Ls east/north) serves both the
individual risk and the containment region.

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
from scipy.stats import gaussian_kde

from geo import R_EARTH, along_cross_from_ls, ls_from_along_cross, ls_offsets
from population import PopulationGrid

AREA_VEHICLE = 5.0  # intact vehicle's projected area [m^2]
AREA_PERSON = 0.36  # a standing person's projected area, 0.6 m x 0.6 m [m^2]
LIMIT_EXPECTED_CASUALTIES = 1e-4  # collective public risk, 450.101(b)(1)(i) [casualties]
LIMIT_P_CASUALTY = 1e-6  # individual public risk, 450.101(b)(2)(i) [-]
P_CONTAINMENT = 0.97  # 450.101(f) [-]
N_TOP_CELLS = 10  # population centers reported, 450.135(c)
N_SUB = 8  # sub-points per cell side when averaging the impact density over a cell
KDE_REACH = 5.0  # cells farther than this many kernel widths beyond every impact are skipped


def intact_casualty_area(area_vehicle: float = AREA_VEHICLE, area_person: float = AREA_PERSON) -> float:
    """A_c = (sqrt(A_vehicle) + sqrt(A_person))^2 [m^2] for one intact object.

    The vehicle hits a person if their centers come closer than the sum of their
    half-widths, so the widths add: square object plus square person.
    """
    return (math.sqrt(area_vehicle) + math.sqrt(area_person)) ** 2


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


def expected_casualties_gridded(lat_impact, lon_impact, grid: PopulationGrid, casualty_area: float) -> GriddedRisk:
    """E_c = sum over cells of P(impact in cell) * density * A_c, P from a 2D histogram of the impacts.

    The histogram bins against the cell edges with np.histogram2d, independently of
    PopulationGrid.cell_index, which the sample average uses to look up densities.
    """
    lon_edges = np.arange(grid.count.shape[1] + 1) * grid.cell_size  # east of the grid's western edge
    hits, _, _ = np.histogram2d(np.asarray(lat_impact, dtype=float), grid.lon_east_of_west_edge(lon_impact),
                                bins=(grid.lat_edges(), lon_edges))
    p_impact = hits / len(np.atleast_1d(lat_impact))
    expected_casualties_cell = p_impact * grid.density() * casualty_area

    i_hit, j_hit = np.nonzero(hits)
    order = np.argsort(-expected_casualties_cell[i_hit, j_hit], kind="stable")
    cells = [_cell_risk(grid, i, j, p_impact, expected_casualties_cell) for i, j in zip(i_hit[order], j_hit[order])]
    return GriddedRisk(float(expected_casualties_cell.sum()), p_impact, expected_casualties_cell, cells)


# ---------------------------------------------------------------------------
# Kernel density of the impacts: individual risk
# ---------------------------------------------------------------------------
def impact_kde(east: np.ndarray, north: np.ndarray) -> gaussian_kde:
    """Impact probability density [1/m^2] over Ls ground offsets, Scott's-rule bandwidth.

    Each impact becomes a small normal bump shaped like the whole footprint's
    covariance, scaled down by n^(-1/6); their average is the density.
    """
    return gaussian_kde(np.vstack((east, north)))


@dataclass
class KdeRisk:
    p_casualty_max: float  # largest individual risk of anyone in the grid [-]
    lat_max: float  # cell center where it occurs [rad]
    lon_max: float  # [rad]
    expected_casualties: float  # smoothed E_c: sum of people * p_casualty [casualties]
    p_casualty_cell: np.ndarray  # (n_lat, n_lon) individual risk in each cell, 0 where not evaluated [-]


def cell_risk_kde(kde: gaussian_kde, lat_nominal: float, lon_nominal: float, grid: PopulationGrid,
                  casualty_area: float) -> KdeRisk:
    """Individual risk P_c = (impact density averaged over the cell) * A_c for each populated cell.

    kde is impact_kde of the impacts' Ls offsets from (lat_nominal, lon_nominal).
    Averaging over the cell is the risk of a resident placed uniformly in it; a
    cell-center value could miss a footprint narrower than the cell. Only cells
    within reach of the impacts (KDE_REACH kernel widths beyond the farthest one)
    are evaluated; beyond that the density is negligible.
    """
    kernel_width = math.sqrt(np.linalg.eigvalsh(kde.covariance)[-1])
    reach = (np.hypot(kde.dataset[0], kde.dataset[1]).max() + KDE_REACH * kernel_width
             + grid.cell_size * R_EARTH * math.sqrt(2))

    lat_c, lon_c = np.meshgrid(grid.lat_centers(), grid.lon_centers(), indexing="ij")
    east_c, north_c = ls_offsets(lat_c, lon_c, lat_nominal, lon_nominal)
    i_cell, j_cell = np.nonzero((grid.count > 0) & (np.hypot(east_c, north_c) <= reach))
    p_casualty_cell = np.zeros(grid.count.shape)
    if len(i_cell) == 0:
        return KdeRisk(0.0, math.nan, math.nan, 0.0, p_casualty_cell)

    lat_sub, lon_sub = grid.sub_points(i_cell, j_cell, N_SUB)
    east_sub, north_sub = ls_offsets(lat_sub, lon_sub, lat_nominal, lon_nominal)
    density_impact = kde(np.vstack((east_sub.ravel(), north_sub.ravel()))).reshape(east_sub.shape).mean(axis=1)
    p_casualty_cell[i_cell, j_cell] = density_impact * casualty_area

    i_max, j_max = np.unravel_index(np.argmax(p_casualty_cell), p_casualty_cell.shape)
    return KdeRisk(
        p_casualty_max=float(p_casualty_cell[i_max, j_max]),
        lat_max=float(lat_c[i_max, j_max]),
        lon_max=float(lon_c[i_max, j_max]),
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
    gridded: GriddedRisk
    kde: KdeRisk
    top_cells: list[CellRisk]  # 450.135(c): top ten, plus any above 1% / 10% of the limits


def assess_risk(impacts: Impacts, kde: gaussian_kde, grid: PopulationGrid, casualty_area: float) -> RiskReport:
    """Collective and individual risk of one batch of impacts over a population grid.

    Population centers (cells) are ranked by their gridded E_c contribution. Cells
    beyond the top ten are added if their E_c exceeds 1% of the collective limit or
    their P_c exceeds 10% of the individual limit (450.135(c)).
    """
    expected_casualties, expected_casualties_se = expected_casualties_sample(
        grid.density_at(impacts.lat, impacts.lon), casualty_area)
    gridded = expected_casualties_gridded(impacts.lat, impacts.lon, grid, casualty_area)
    kde_risk = cell_risk_kde(kde, impacts.lat_nominal, impacts.lon_nominal, grid, casualty_area)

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
    return RiskReport(casualty_area, expected_casualties, expected_casualties_se, gridded, kde_risk, top_cells)


# ---------------------------------------------------------------------------
# Containment region
# ---------------------------------------------------------------------------
@dataclass
class ContainmentRegion:
    """Highest-density region of the impacts: inside, the density is at least threshold."""

    p: float  # fraction of impacts it is sized to hold [-]
    threshold: float  # density on its boundary [1/m^2]
    area: float  # [m^2]
    p_samples: float  # fraction of the runs inside it [-]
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
    return (n * kde(kde.dataset) - kernel_peak) / (n - 1)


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
    turn = np.array([[math.sin(azimuth_nominal), math.cos(azimuth_nominal)],
                     [math.cos(azimuth_nominal), -math.sin(azimuth_nominal)]])  # (east, north) -> (along, cross)
    margin = 4 * np.sqrt(np.diag(turn @ kde.covariance @ turn.T))
    along_grid = np.linspace(along.min() - margin[0], along.max() + margin[0], n_grid)
    cross_grid = np.linspace(cross.min() - margin[1], cross.max() + margin[1], n_grid)
    along_mesh, cross_mesh = np.meshgrid(along_grid, cross_grid, indexing="ij")
    east_mesh, north_mesh = ls_from_along_cross(along_mesh, cross_mesh, azimuth_nominal)
    density_grid = kde(np.vstack((east_mesh.ravel(), north_mesh.ravel()))).reshape(along_mesh.shape)

    cell_area = (along_grid[1] - along_grid[0]) * (cross_grid[1] - cross_grid[0])
    return ContainmentRegion(
        p=p,
        threshold=threshold,
        area=float(np.count_nonzero(density_grid >= threshold) * cell_area),
        p_samples=float(np.mean(kde(kde.dataset) >= threshold)),
        along_grid=along_grid,
        cross_grid=cross_grid,
        density_grid=density_grid,
    )
