"""Tests for risk.py and population.py: casualty area, population grids, E_c,
individual risk and the 97% containment region. Known answers wherever possible.
"""
import math

import numpy as np
import pytest

from geo import R_EARTH, lat_lon_from_ls
from population import City, PopulationGrid, load_gpw_asc, synthetic_grid
from risk import (
    AREA_PERSON,
    AREA_VEHICLE,
    Impacts,
    Verdict,
    assess_risk,
    cell_risk_kde,
    containment_region,
    expected_casualties_gridded,
    expected_casualties_sample,
    impact_kde,
    intact_casualty_area,
    verdict,
)

DEG = math.radians(1.0)


# --- casualty area and verdicts --------------------------------------------------
def test_casualty_area_known_answer():
    # (sqrt(5) + 0.6)^2 = 5 + 0.36 + 2 * sqrt(1.8)
    assert intact_casualty_area(5.0, 0.36) == pytest.approx(5.36 + 2 * math.sqrt(1.8), rel=1e-12)
    assert intact_casualty_area() == intact_casualty_area(AREA_VEHICLE, AREA_PERSON)


def test_verdict_is_unsure_within_two_standard_errors_of_the_limit():
    assert verdict(0.5e-4, 1e-4) is Verdict.PASS
    assert verdict(2e-4, 1e-4) is Verdict.FAIL
    assert verdict(0.9e-4, 1e-4, value_se=0.1e-4) is Verdict.UNSURE
    assert verdict(1.3e-4, 1e-4, value_se=0.1e-4) is Verdict.FAIL


# --- population grids ------------------------------------------------------------
def test_global_cell_areas_sum_to_the_sphere():
    grid = synthetic_grid(cell_size=DEG)
    assert grid.cell_area().sum() * grid.count.shape[1] == pytest.approx(4 * math.pi * R_EARTH**2, rel=1e-12)


def test_uniform_grid_density_everywhere_and_zero_outside():
    rho = 2e-5  # 20 people per km^2
    grid = synthetic_grid(cell_size=DEG, rural_density=rho, lat_south=-10 * DEG, lat_north=10 * DEG,
                          lon_west=170 * DEG, lon_east=190 * DEG)  # crosses the antimeridian
    lat = np.array([0.0, 5 * DEG, 5 * DEG, 20 * DEG, 0.0])
    lon = np.array([175 * DEG, -175 * DEG, 185 * DEG, 175 * DEG, 0.0])
    np.testing.assert_allclose(grid.density_at(lat, lon), [rho, rho, rho, 0.0, 0.0], rtol=1e-12)


def test_synthetic_city_holds_its_people():
    city = City(lat=10 * DEG, lon=20 * DEG, people=1e6, sigma=15e3)
    grid = synthetic_grid(cell_size=0.05 * DEG, cities=[city], lat_south=8 * DEG, lat_north=12 * DEG,
                          lon_west=18 * DEG, lon_east=22 * DEG)
    assert grid.count.sum() == pytest.approx(1e6, rel=1e-3)


def test_sub_points_lie_inside_their_cell():
    grid = synthetic_grid(cell_size=DEG, lat_south=-10 * DEG, lat_north=10 * DEG, lon_west=170 * DEG,
                          lon_east=190 * DEG)
    lat_sub, lon_sub = grid.sub_points(np.array([3, 15]), np.array([2, 14]), n_sub=4)
    i_cell, j_cell, inside = grid.cell_index(lat_sub, lon_sub)
    assert inside.all()
    np.testing.assert_array_equal(i_cell, [[3] * 16, [15] * 16])
    np.testing.assert_array_equal(j_cell, [[2] * 16, [14] * 16])


def test_load_gpw_asc_flips_rows_south_first_and_zeroes_nodata(tmp_path):
    path = tmp_path / "tiny.asc"
    path.write_text(
        "ncols 3\nnrows 2\nxllcorner -180\nyllcorner -90\ncellsize 90\nNODATA_value -9999\n"
        "1 2 3\n4 -9999 6\n"
    )
    grid = load_gpw_asc(path)
    np.testing.assert_array_equal(grid.count, [[4, 0, 6], [1, 2, 3]])
    assert grid.lat_south == pytest.approx(-math.pi / 2)
    assert grid.lon_west == pytest.approx(-math.pi)
    assert grid.cell_size == pytest.approx(math.pi / 2)


# --- collective expected casualties --------------------------------------------
def test_sample_average_of_uniform_density_is_exact_with_zero_error():
    density_impact = np.full(500, 3e-5)
    ec, ec_se = expected_casualties_sample(density_impact, casualty_area=8.0)
    assert ec == pytest.approx(3e-5 * 8.0, rel=1e-12)
    assert ec_se == pytest.approx(0.0, abs=1e-20)


def test_sample_average_and_standard_error_known_answer():
    density_impact = np.array([0.0, 0.0, 0.0, 4e-4])  # one run in four hits people
    ec, ec_se = expected_casualties_sample(density_impact, casualty_area=10.0)
    # values 0, 0, 0, 4e-3: mean 1e-3, sample std (ddof=1) 2e-3, standard error 2e-3 / sqrt(4)
    assert ec == pytest.approx(1e-3, rel=1e-12)
    assert ec_se == pytest.approx(1e-3, rel=1e-12)


def test_sample_average_needs_two_runs():
    with pytest.raises(ValueError):
        expected_casualties_sample(np.array([1e-5]), casualty_area=8.0)


def test_uniform_density_gives_density_times_casualty_area_both_ways():
    rho = 2e-5
    grid = synthetic_grid(cell_size=DEG, rural_density=rho)
    rng = np.random.default_rng(1)
    lat = rng.uniform(-1.0, 1.0, 300)
    lon = rng.uniform(-math.pi, math.pi, 300)
    ec_sample, _ = expected_casualties_sample(grid.density_at(lat, lon), casualty_area=8.0)
    ec_gridded = expected_casualties_gridded(lat, lon, grid, casualty_area=8.0).expected_casualties
    assert ec_sample == pytest.approx(rho * 8.0, rel=1e-9)
    assert ec_gridded == pytest.approx(rho * 8.0, rel=1e-9)


def test_gridded_and_sample_average_agree_on_a_lumpy_population():
    rng = np.random.default_rng(2)
    grid = PopulationGrid(count=rng.uniform(0, 1e5, (18, 36)), lat_south=-math.pi / 2, lon_west=-math.pi,
                          cell_size=10 * DEG)
    lat = rng.uniform(-1.4, 1.4, 400)
    lon = rng.uniform(-math.pi, math.pi, 400)
    ec_sample, _ = expected_casualties_sample(grid.density_at(lat, lon), casualty_area=8.0)
    ec_gridded = expected_casualties_gridded(lat, lon, grid, casualty_area=8.0).expected_casualties
    assert ec_gridded == pytest.approx(ec_sample, rel=1e-9)


def test_gridded_ranks_the_cell_that_takes_the_hits_first():
    grid = synthetic_grid(cell_size=DEG, rural_density=1e-6)
    grid.count[95, 200] = 1e6  # a city in one cell
    lat_city, lon_city = grid.lat_centers()[95], grid.lon_centers()[200]
    lat = np.array([lat_city, lat_city, 0.0, 0.1])
    lon = np.array([lon_city, lon_city, 0.0, 0.1])
    gridded = expected_casualties_gridded(lat, lon, grid, casualty_area=8.0)
    top = gridded.cells[0]
    assert (top.lat, top.lon) == pytest.approx((lat_city, lon_city))
    assert top.p_impact == pytest.approx(0.5)


# --- individual risk (kernel density) ---------------------------------------------
def gaussian_impacts(sigma_east, sigma_north, n, lat0, lon0, seed=3):
    rng = np.random.default_rng(seed)
    east = rng.normal(0.0, sigma_east, n)
    north = rng.normal(0.0, sigma_north, n)
    lat, lon = lat_lon_from_ls(east, north, lat0, lon0)
    return Impacts(lat, lon, east, north, lat0, lon0, azimuth_nominal=0.0)


def box_grid(rho):
    return synthetic_grid(cell_size=0.1 * DEG, rural_density=rho, lat_south=-3 * DEG, lat_north=3 * DEG,
                          lon_west=-3 * DEG, lon_east=3 * DEG)


def test_kde_individual_risk_peak_matches_the_normal_density():
    sigma = 20e3
    rho = 1e-6
    lat0, lon0 = 0.05 * DEG, 0.05 * DEG  # a cell center, so the peak isn't split between cells
    impacts = gaussian_impacts(sigma, sigma, 2000, lat0, lon0)
    kde = impact_kde(impacts.east, impacts.north)
    kde_risk = cell_risk_kde(kde, lat0, lon0, box_grid(rho), casualty_area=8.0)

    # The kernels widen the normal: variance sigma^2 (1 + h^2), h = Scott's factor n^(-1/6).
    sigma_smoothed_sq = sigma**2 * (1 + kde.factor**2)
    assert kde_risk.p_casualty_max == pytest.approx(8.0 / (2 * math.pi * sigma_smoothed_sq), rel=0.12)
    # Every impact lands among people of density rho, so the smoothed E_c is rho * A_c.
    assert kde_risk.expected_casualties == pytest.approx(rho * 8.0, rel=0.03)


def test_kde_individual_risk_is_zero_where_nobody_lives():
    lat0, lon0 = 0.05 * DEG, 0.05 * DEG
    impacts = gaussian_impacts(20e3, 20e3, 500, lat0, lon0)
    kde_risk = cell_risk_kde(impact_kde(impacts.east, impacts.north), lat0, lon0, box_grid(0.0), casualty_area=8.0)
    assert kde_risk.p_casualty_max == 0.0
    assert kde_risk.expected_casualties == 0.0


def test_assess_risk_lists_top_ten_cells_by_gridded_casualties_with_their_individual_risk():
    lat0, lon0 = 0.05 * DEG, 0.05 * DEG
    impacts = gaussian_impacts(20e3, 20e3, 1000, lat0, lon0)
    grid = box_grid(1e-6)
    report = assess_risk(impacts, impact_kde(impacts.east, impacts.north), grid, casualty_area=8.0)

    contributions = [cell.expected_casualties for cell in report.top_cells[:10]]
    assert contributions == sorted(contributions, reverse=True)
    assert contributions[0] == pytest.approx(report.gridded.expected_casualties_cell.max())
    assert all(cell.p_casualty > 0.0 for cell in report.top_cells)
    assert report.expected_casualties == pytest.approx(report.gridded.expected_casualties, rel=1e-9)


# --- 97% containment region ------------------------------------------------------
def region_and_fresh_coverage(draw, p=0.97, n=3000, seed=4):
    """Containment region from n draws (east, north), and the fraction of 20,000 fresh draws inside it."""
    east, north = draw(np.random.default_rng(seed), n)
    kde = impact_kde(east, north)
    region = containment_region(kde, azimuth_nominal=0.0, p=p)  # along = north, cross = east
    east_new, north_new = draw(np.random.default_rng(seed + 100), 20000)
    return region, float(np.mean(kde(np.vstack((east_new, north_new))) >= region.threshold))


def test_containment_region_of_a_normal_cloud_holds_p_of_new_impacts_and_matches_the_ellipse_area():
    sigma_along, sigma_cross, p = 100e3, 10e3, 0.97
    region, p_fresh = region_and_fresh_coverage(
        lambda rng, n: (rng.normal(0.0, sigma_cross, n), rng.normal(0.0, sigma_along, n)), p)

    assert p_fresh == pytest.approx(p, abs=0.01)
    k_squared = -2 * math.log(1 - p)
    assert region.area == pytest.approx(math.pi * k_squared * sigma_along * sigma_cross, rel=0.15)


def test_containment_region_of_a_curved_arc_holds_p_of_new_impacts():
    def banana(rng, n):
        along = rng.normal(0.0, 300e3, n)
        return 2e-8 * along**2 + rng.normal(0.0, 2e3, n), along

    _, p_fresh = region_and_fresh_coverage(banana)
    assert p_fresh == pytest.approx(0.97, abs=0.01)


def test_containment_region_grid_is_along_cross_track_for_any_heading():
    rng = np.random.default_rng(6)
    along, cross = rng.normal(0.0, 100e3, 2000), rng.normal(0.0, 5e3, 2000)
    azimuth = math.radians(110.0)
    east = along * math.sin(azimuth) + cross * math.cos(azimuth)
    north = along * math.cos(azimuth) - cross * math.sin(azimuth)
    region = containment_region(impact_kde(east, north), azimuth)
    i_peak, j_peak = np.unravel_index(np.argmax(region.density_grid), region.density_grid.shape)
    assert abs(region.along_grid[i_peak]) < 20e3 and abs(region.cross_grid[j_peak]) < 2e3
    assert np.ptp(region.along_grid) > 10 * np.ptp(region.cross_grid)
