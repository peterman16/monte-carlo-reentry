"""Tests for risk.py and population.py: casualty area, population grids, E_c,
individual risk and the 97% containment region. Known answers wherever possible.
"""
import math

import numpy as np
import pytest

from reentry_mc.geo import R_EARTH, lat_lon_from_ls
from reentry_mc.population import City, PopulationGrid, load_gpw_asc, synthetic_grid
from reentry_mc.risk import (
    AREA_PERSON,
    AREA_VEHICLE,
    Impacts,
    Verdict,
    assess_risk,
    casualty_area,
    cell_risk_kde,
    containment_region,
    expected_casualties_from_runs,
    expected_casualties_gridded,
    expected_casualties_sample,
    fraction_of_time_below,
    impact_kde,
    kde_density,
    intact_casualty_area,
    run_expected_casualties,
    uncontrolled_impact_density,
    verdict,
)

DEG = math.radians(1.0)


# --- casualty area and verdicts --------------------------------------------------
def test_casualty_area_known_answer():
    # (sqrt(5) + 0.6)^2 = 5 + 0.36 + 2 * sqrt(1.8)
    assert intact_casualty_area(5.0, 0.36) == pytest.approx(5.36 + 2 * math.sqrt(1.8), rel=1e-12)
    assert intact_casualty_area() == intact_casualty_area(AREA_VEHICLE, AREA_PERSON)
    assert casualty_area(0.25) == pytest.approx((0.5 + 0.6) ** 2)  # any object, here a 0.5 m square
    assert intact_casualty_area() == casualty_area(AREA_VEHICLE)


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
    return Impacts(lat, lon, east, north, lat0, lon0, azimuth_nominal=0.0, n_runs=n, inclination=math.radians(51.6))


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


def test_kde_risk_of_a_wide_footprint_matches_uniform_density_without_sub_points():
    # Kernels far wider than a cell: one point per cell is enough, and E_c is still rho * A_c.
    rho = 1e-6
    lat0, lon0 = 0.5 * DEG, 0.5 * DEG
    impacts = gaussian_impacts(400e3, 400e3, 500, lat0, lon0)
    grid = synthetic_grid(cell_size=DEG, rural_density=rho, lat_south=-40 * DEG, lat_north=40 * DEG,
                          lon_west=-40 * DEG, lon_east=40 * DEG)
    kde_risk = cell_risk_kde(impact_kde(impacts.east, impacts.north), lat0, lon0, grid, casualty_area=8.0)
    assert kde_risk.expected_casualties == pytest.approx(rho * 8.0, rel=0.03)


def test_kde_risk_reaches_people_along_a_long_arc_but_not_far_from_it():
    # A 4,000 km arc of impacts heading north, with towns beside its far end and far off to the side.
    rng = np.random.default_rng(8)
    north = rng.uniform(0.0, 4000e3, 400)
    east = 3e-8 * north**2 + rng.normal(0.0, 5e3, 400)
    lat0, lon0 = 0.0, 0.0
    lat, lon = lat_lon_from_ls(east, north, lat0, lon0)
    town_on_arc = City(*lat_lon_from_ls(3e-8 * 3800e3**2, 3800e3, lat0, lon0), people=1e5, sigma=10e3)
    town_off_arc = City(*lat_lon_from_ls(-3000e3, 1000e3, lat0, lon0), people=1e5, sigma=10e3)
    grid = synthetic_grid(cell_size=0.25 * DEG, cities=[town_on_arc, town_off_arc], lat_south=-10 * DEG,
                          lat_north=45 * DEG, lon_west=-40 * DEG, lon_east=20 * DEG)
    kde_risk = cell_risk_kde(impact_kde(east, north), lat0, lon0, grid, casualty_area=8.0)

    i_on, j_on, _ = grid.cell_index(town_on_arc.lat, town_on_arc.lon)
    i_off, j_off, _ = grid.cell_index(town_off_arc.lat, town_off_arc.lon)
    assert kde_risk.p_casualty_cell[i_on, j_on] > 0.0
    assert kde_risk.p_casualty_cell[i_off, j_off] == 0.0


# --- uncontrolled reentry ---------------------------------------------------------
def test_time_below_latitude_matches_sampling_a_circular_orbit():
    inclination = math.radians(51.6)
    u = np.random.default_rng(7).uniform(0.0, 2 * math.pi, 200_000)  # argument of latitude, uniform in time
    lat = np.arcsin(math.sin(inclination) * np.sin(u))
    for lat_check in np.radians([-50.0, -30.0, 0.0, 20.0, 45.0, 51.0]):
        assert fraction_of_time_below(lat_check, inclination) == pytest.approx(np.mean(lat < lat_check), abs=0.004)
    assert fraction_of_time_below(math.radians(60.0), inclination) == 1.0


def test_uncontrolled_impact_density_integrates_to_one_and_stays_inside_the_inclination():
    grid = synthetic_grid(cell_size=DEG)
    inclination = math.radians(51.6)
    p_cell = uncontrolled_impact_density(grid, inclination) * grid.cell_area()[:, None]
    assert p_cell.sum() == pytest.approx(1.0, rel=1e-12)
    assert p_cell[np.abs(grid.lat_centers()) > math.radians(52.0)].sum() == 0.0


def test_runs_left_in_orbit_add_the_band_average_risk():
    rho = 2e-5
    grid = synthetic_grid(cell_size=DEG, rural_density=rho)
    lat0, lon0 = 0.5 * DEG, 0.5 * DEG
    landed = gaussian_impacts(20e3, 20e3, 300, lat0, lon0)
    impacts = Impacts(landed.lat, landed.lon, landed.east, landed.north, lat0, lon0, 0.0,
                      n_runs=400, inclination=math.radians(51.6))  # 100 runs never landed
    report = assess_risk(impacts, impact_kde(impacts.east, impacts.north), grid, casualty_area=8.0)

    # Uniform people everywhere: every run, landed or not, meets density rho.
    assert report.expected_casualties == pytest.approx(rho * 8.0, rel=1e-9)
    assert report.expected_casualties_uncontrolled == pytest.approx(0.25 * rho * 8.0, rel=1e-9)
    assert report.gridded.expected_casualties + report.expected_casualties_uncontrolled == pytest.approx(
        report.expected_casualties, rel=1e-9)



def test_runs_left_in_orbit_meet_only_the_people_inside_the_orbits_latitude_band():
    count = np.zeros((180, 360))
    count[90 + 20, :] = 1e6  # 20-21 deg N: inside the 51.6 deg band
    count[90 + 70, :] = 1e6  # 70-71 deg N: outside it
    grid = PopulationGrid(count, -90 * DEG, -180 * DEG, DEG)
    landed = gaussian_impacts(20e3, 20e3, 300, 0.5 * DEG, 0.5 * DEG)  # at sea, nobody there
    impacts = Impacts(landed.lat, landed.lon, landed.east, landed.north, 0.5 * DEG, 0.5 * DEG, 0.0,
                      n_runs=400, inclination=math.radians(51.6))
    only_inside = PopulationGrid(np.where(np.arange(180)[:, None] == 110, count, 0.0), -90 * DEG, -180 * DEG, DEG)

    both = assess_risk(impacts, impact_kde(impacts.east, impacts.north), grid, casualty_area=8.0)
    inside = assess_risk(impacts, impact_kde(impacts.east, impacts.north), only_inside, casualty_area=8.0)

    assert inside.expected_casualties_uncontrolled > 0
    assert both.expected_casualties_uncontrolled == pytest.approx(inside.expected_casualties_uncontrolled, rel=1e-12)
    assert both.expected_casualties == pytest.approx(both.expected_casualties_uncontrolled, rel=1e-12)

# --- 97% containment region ------------------------------------------------------
def region_and_fresh_coverage(draw, p=0.97, n=3000, seed=4):
    """Containment region from n draws (east, north), and the fraction of 20,000 fresh draws inside it."""
    east, north = draw(np.random.default_rng(seed), n)
    kde = impact_kde(east, north)
    region = containment_region(kde, azimuth_nominal=0.0, p=p, n_grid=120)  # along = north, cross = east
    east_new, north_new = draw(np.random.default_rng(seed + 100), 20000)
    return region, float(np.mean(kde_density(kde, np.vstack((east_new, north_new))) >= region.threshold))


def test_containment_region_of_a_normal_cloud_holds_p_of_new_impacts_and_matches_the_ellipse_area():
    sigma_along, sigma_cross, p = 100e3, 10e3, 0.97
    region, p_fresh = region_and_fresh_coverage(
        lambda rng, n: (rng.normal(0.0, sigma_cross, n), rng.normal(0.0, sigma_along, n)), p)

    assert p_fresh == pytest.approx(p, abs=0.01)
    # Runs left out of the region are scored like new impacts: about p, and not p by construction.
    assert region.p_held_out == pytest.approx(p_fresh, abs=3 * region.p_held_out_se)
    assert region.p_held_out_se > 0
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
    region = containment_region(impact_kde(east, north), azimuth, n_grid=120)
    i_peak, j_peak = np.unravel_index(np.argmax(region.density_grid), region.density_grid.shape)
    assert abs(region.along_grid[i_peak]) < 20e3 and abs(region.cross_grid[j_peak]) < 2e3
    assert np.ptp(region.along_grid) > 10 * np.ptp(region.cross_grid)


# --- debris: many objects per run ---------------------------------------------------
def test_run_casualties_sum_each_runs_fragments_and_count_runs_with_none():
    run = np.array([0, 0, 2])
    density_impact = np.array([1e-4, 2e-4, 3e-4])
    area = np.array([2.0, 1.0, 4.0])
    np.testing.assert_allclose(run_expected_casualties(run, density_impact, area, n_runs=4),
                               [4e-4, 0.0, 1.2e-3, 0.0])


def test_expected_casualties_from_runs_is_the_mean_and_its_standard_error():
    run_casualties = np.array([1.0, 2.0, 3.0, 6.0])
    expected, standard_error = expected_casualties_from_runs(run_casualties)
    assert expected == pytest.approx(3.0)
    assert standard_error == pytest.approx(np.std(run_casualties, ddof=1) / 2)


def test_compiled_kernel_density_matches_scipy():
    rng = np.random.default_rng(4)
    kde = impact_kde(rng.normal(0, 5e3, 500), rng.normal(0, 1e3, 500) + 0.3 * rng.normal(0, 5e3, 500))
    points = np.vstack((rng.normal(0, 8e3, 300), rng.normal(0, 3e3, 300)))
    np.testing.assert_allclose(kde_density(kde, points), kde(points), rtol=1e-10)
