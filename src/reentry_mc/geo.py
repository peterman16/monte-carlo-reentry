"""Spherical-Earth ground geometry: Ls offsets, great-circle distance, coastlines.

The Earth is a sphere of radius R_EARTH with geocentric latitude, as in
reentry.py, which takes R_EARTH from here.

Ls is the landing-site frame (east, north, up) at the nominal impact
(lat_ls, lon_ls). Offsets along the ground use the azimuthal equidistant
projection: an offset's length is the great-circle distance from the landing
site and its direction is the bearing seen from it. Along/cross-track offsets
are the same offsets turned to the nominal arrival heading (cross-track + to
the right).

Coastlines: Natural Earth 1:110m (public domain), data/ne_110m_coastline.geojson.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R_EARTH = 6371e3  # mean Earth radius [m]
# data/ is at the repo root (src/reentry_mc/ is two levels down): install with `pip install -e .`
COASTLINE_PATH = Path(__file__).resolve().parents[2] / "data" / "ne_110m_coastline.geojson"


def wrap_lon(lon):
    """Longitude [rad] wrapped into [-pi, pi)."""
    return np.remainder(np.asarray(lon, dtype=float) + np.pi, 2 * np.pi) - np.pi


def _u_point_Ls(lat, lon, lat_ls: float, lon_ls: float) -> np.ndarray:
    """Unit vectors toward points (lat, lon) [rad], in Ls; components stacked on axis 0."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    dlon = lon - lon_ls
    return np.stack((
        np.cos(lat) * np.sin(dlon),
        np.cos(lat_ls) * np.sin(lat) - np.sin(lat_ls) * np.cos(lat) * np.cos(dlon),
        np.sin(lat_ls) * np.sin(lat) + np.cos(lat_ls) * np.cos(lat) * np.cos(dlon),
    ))


def great_circle_distance(lat, lon, lat_ref: float, lon_ref: float):
    """Ground distance [m] from (lat_ref, lon_ref) to points (lat, lon) [rad]. No frame involved."""
    u_point_Ls = _u_point_Ls(lat, lon, lat_ref, lon_ref)
    return R_EARTH * np.arctan2(np.hypot(u_point_Ls[0], u_point_Ls[1]), u_point_Ls[2])


def ls_offsets(lat, lon, lat_ls: float, lon_ls: float):
    """East and north ground offsets [m] in Ls of points (lat, lon) [rad]."""
    u_point_Ls = _u_point_Ls(lat, lon, lat_ls, lon_ls)
    distance = R_EARTH * np.arctan2(np.hypot(u_point_Ls[0], u_point_Ls[1]), u_point_Ls[2])
    bearing = np.arctan2(u_point_Ls[0], u_point_Ls[1])  # from north toward east
    return distance * np.sin(bearing), distance * np.cos(bearing)


def lat_lon_from_ls(east, north, lat_ls: float, lon_ls: float):
    """Inverse of ls_offsets: latitude and longitude [rad] of Ls ground offsets [m]."""
    east, north = np.asarray(east, dtype=float), np.asarray(north, dtype=float)
    angle = np.hypot(east, north) / R_EARTH  # great-circle angle from the landing site
    bearing = np.arctan2(east, north)
    lat = np.arcsin(np.sin(lat_ls) * np.cos(angle) + np.cos(lat_ls) * np.sin(angle) * np.cos(bearing))
    lon = lon_ls + np.arctan2(np.sin(bearing) * np.sin(angle) * np.cos(lat_ls),
                              np.cos(angle) - np.sin(lat_ls) * np.sin(lat))
    return lat, wrap_lon(lon)


def along_cross_from_ls(east, north, azimuth: float):
    """Along/cross-track offsets [m] from Ls east/north, for a track heading azimuth [rad] from north."""
    return (east * np.sin(azimuth) + north * np.cos(azimuth),
            east * np.cos(azimuth) - north * np.sin(azimuth))


def ls_from_along_cross(along, cross, azimuth: float):
    """Inverse of along_cross_from_ls: Ls east/north offsets [m]."""
    return (along * np.sin(azimuth) + cross * np.cos(azimuth),
            along * np.cos(azimuth) - cross * np.sin(azimuth))


def break_at_antimeridian(lon_deg: np.ndarray) -> np.ndarray:
    """Longitudes [deg] of a track with nan where it wraps across +-180 deg, so a plotted line breaks there."""
    lon_deg = np.asarray(lon_deg, dtype=float)
    return np.where(np.abs(np.diff(lon_deg, prepend=lon_deg[0])) > 180, np.nan, lon_deg)


def load_coastlines(path: Path = COASTLINE_PATH) -> list[np.ndarray]:
    """Coastline polylines, each an (n, 2) array of [longitude, latitude] in degrees."""
    with open(path, encoding="utf-8") as file:
        collection = json.load(file)
    lines = []
    for feature in collection["features"]:
        geometry = feature["geometry"]
        parts = [geometry["coordinates"]] if geometry["type"] == "LineString" else geometry["coordinates"]
        lines.extend(np.array(part, dtype=float) for part in parts)
    return lines


def plot_coastlines(ax) -> None:
    """Draw coastlines on a longitude/latitude [deg] axes without changing its limits."""
    for line in load_coastlines():
        ax.plot(line[:, 0], line[:, 1], color="0.45", linewidth=0.6, zorder=0, scalex=False, scaley=False)
