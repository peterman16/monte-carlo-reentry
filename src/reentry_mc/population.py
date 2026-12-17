"""Population grids: people per cell on a regular latitude/longitude grid.

Real grids are GPW v4.11 population counts in ESRI ASCII (.asc), downloaded by
the user into data/. Synthetic grids (a uniform rural density plus normal-shaped
cities) are for tests and toy cases. Counts, not densities, are stored, so that
summing over cells conserves people; density comes from each cell's area on the
sphere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from reentry_mc.geo import R_EARTH, great_circle_distance, wrap_lon


@dataclass
class PopulationGrid:
    """People per cell on a regular latitude/longitude grid. Row 0 is the southernmost."""

    count: np.ndarray  # (n_lat, n_lon) people in each cell [-]
    lat_south: float  # southern edge of row 0 [rad]
    lon_west: float  # western edge of column 0 [rad]
    cell_size: float  # cell width in latitude and in longitude [rad]

    def lat_edges(self) -> np.ndarray:
        return self.lat_south + np.arange(self.count.shape[0] + 1) * self.cell_size

    def lat_centers(self) -> np.ndarray:
        return self.lat_south + (np.arange(self.count.shape[0]) + 0.5) * self.cell_size

    def lon_centers(self) -> np.ndarray:
        return wrap_lon(self.lon_west + (np.arange(self.count.shape[1]) + 0.5) * self.cell_size)

    def lon_east_of_west_edge(self, lon) -> np.ndarray:
        """Longitude [rad] measured eastward from the grid's western edge, in [0, 2 pi)."""
        return np.remainder(np.asarray(lon, dtype=float) - self.lon_west, 2 * np.pi)

    def cell_area(self) -> np.ndarray:
        """Area of one cell in each row [m^2]: R^2 dlon (sin lat_north - sin lat_south)."""
        return R_EARTH**2 * self.cell_size * np.diff(np.sin(self.lat_edges()))

    def density(self) -> np.ndarray:
        """People per m^2 in each cell."""
        return self.count / self.cell_area()[:, None]

    def cell_index(self, lat, lon):
        """Row, column and inside-the-grid flag of points (lat, lon) [rad]."""
        lat = np.asarray(lat, dtype=float)
        n_lat, n_lon = self.count.shape
        i_cell = np.floor((lat - self.lat_south) / self.cell_size).astype(int)
        j_cell = np.floor(self.lon_east_of_west_edge(lon) / self.cell_size).astype(int)
        inside = (i_cell >= 0) & (i_cell < n_lat) & (j_cell < n_lon)
        return np.clip(i_cell, 0, n_lat - 1), np.clip(j_cell, 0, n_lon - 1), inside

    def density_at(self, lat, lon) -> np.ndarray:
        """People per m^2 at points (lat, lon) [rad]; zero outside the grid."""
        i_cell, j_cell, inside = self.cell_index(lat, lon)
        return np.where(inside, self.density()[i_cell, j_cell], 0.0)

    def sub_points(self, i_cell: np.ndarray, j_cell: np.ndarray, n_sub: int):
        """n_sub x n_sub evenly spaced points inside each cell: (lat, lon) [rad], each (n_cells, n_sub**2)."""
        fraction = (np.arange(n_sub) + 0.5) / n_sub
        frac_lat, frac_lon = (f.ravel() for f in np.meshgrid(fraction, fraction, indexing="ij"))
        lat_sub = self.lat_south + (np.asarray(i_cell)[:, None] + frac_lat) * self.cell_size
        lon_sub = self.lon_west + (np.asarray(j_cell)[:, None] + frac_lon) * self.cell_size
        return lat_sub, wrap_lon(lon_sub)


@dataclass
class City:
    """A synthetic city: people spread as a 2D normal distribution around a center."""

    lat: float  # [rad]
    lon: float  # [rad]
    people: float  # [-]
    sigma: float  # [m]


def synthetic_grid(
    cell_size: float,
    rural_density: float = 0.0,
    cities: Sequence[City] = (),
    lat_south: float = -math.pi / 2,
    lat_north: float = math.pi / 2,
    lon_west: float = -math.pi,
    lon_east: float = math.pi,
) -> PopulationGrid:
    """A grid with a uniform rural density [people/m^2] plus normal-shaped cities."""
    n_lat = round((lat_north - lat_south) / cell_size)
    n_lon = round((lon_east - lon_west) / cell_size)
    grid = PopulationGrid(np.zeros((n_lat, n_lon)), lat_south, lon_west, cell_size)
    area = grid.cell_area()[:, None]
    grid.count += rural_density * area
    lat_c, lon_c = np.meshgrid(grid.lat_centers(), grid.lon_centers(), indexing="ij")
    for city in cities:
        distance = great_circle_distance(lat_c, lon_c, city.lat, city.lon)
        density_city = city.people * np.exp(-distance**2 / (2 * city.sigma**2)) / (2 * math.pi * city.sigma**2)
        grid.count += density_city * area
    return grid


def load_gpw_asc(path: str | Path) -> PopulationGrid:
    """Read a GPW v4 (or any ESRI ASCII) population-count grid. NODATA becomes 0 people."""
    header = {}
    with open(path, encoding="utf-8") as file:
        for _ in range(6):
            key, value = file.readline().split()
            header[key.lower()] = float(value)
    if "xllcorner" not in header or "yllcorner" not in header:
        raise ValueError(f"{path}: expected xllcorner/yllcorner in the header, got {sorted(header)}")
    values = np.loadtxt(path, skiprows=6, ndmin=2)
    values[values == header.get("nodata_value", -9999.0)] = 0.0
    return PopulationGrid(
        count=np.flipud(values),  # the file's first row is the northernmost
        lat_south=math.radians(header["yllcorner"]),
        lon_west=math.radians(header["xllcorner"]),
        cell_size=math.radians(header["cellsize"]),
    )
