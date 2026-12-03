"""Earth orientation adapter: astropy -> gnc-conventions (§5.1, §7.2, §8, §11).

Provides, in spec conventions:
  t_tt_from_time(epoch)     float seconds past J2000.0 TT (the kernel time, §8.2)
  earth_orientation(epoch)  C_EN (DCM mapping N = GCRF components to E = ITRF)
                            and w_EN_N (Earth's angular velocity, in N)
  C_EN_at(C_EN, dt)         fast propagation of C_EN by dt seconds
  R3(angle)                 frame rotation about z (§7.4)

Earth-orientation data (IERS): astropy's bundled tables only, no downloads
(project decision). The bundled predictions in astropy 8.0 run to late 2027;
past that astropy falls back to long-term averages and warns. The resulting
error is tens of metres on the ground at most.

Fast propagation: precession, nutation and polar motion change by well under
0.01 arcsec over a reentry, so during flight E is rotated about its own z axis
at W_EARTH from the exact C_EN at the burn. adapters/test_earth_orientation.py
pins this against a full astropy transform one hour later.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from astropy import units as u
from astropy.coordinates import GCRS, ITRS, CartesianRepresentation
from astropy.time import Time
from astropy.utils import iers

iers.conf.auto_download = False

W_EARTH = 7.292115e-5  # Earth rotation rate, IERS nominal [rad/s]
J2000_TT = Time("2000-01-01 12:00:00", scale="tt")


def R3(angle: float) -> np.ndarray:
    """Frame (passive) rotation about z: C for a frame rotated +angle about z (§7.4)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def t_tt_from_time(epoch: Time) -> float:
    """Seconds past J2000.0 in the TT scale (§8.2 kernel time)."""
    return float((epoch.tt - J2000_TT).to_value(u.s))


@lru_cache(maxsize=64)
def _earth_orientation_cached(jd1_tt: float, jd2_tt: float) -> tuple[np.ndarray, np.ndarray]:
    epoch = Time(jd1_tt, jd2_tt, format="jd", scale="tt")
    # Transform N's three unit axes. GCRS and ITRS are both geocentric, so the
    # transform of these vectors is the pure rotation between the frames, and
    # the transformed axes are the columns of C_EN.
    axes_N = CartesianRepresentation(np.eye(3) * u.m)
    axes_E = GCRS(axes_N, obstime=epoch).transform_to(ITRS(obstime=epoch))
    C_EN = axes_E.cartesian.xyz.to_value(u.m)
    # Earth spins about E's z axis (ITRF pole; the 0.3 arcsec polar-motion
    # offset from the true spin axis is negligible here).
    w_EN_N = C_EN.T @ np.array([0.0, 0.0, W_EARTH])
    C_EN.setflags(write=False)
    w_EN_N.setflags(write=False)
    return C_EN, w_EN_N


def earth_orientation(epoch: Time) -> tuple[np.ndarray, np.ndarray]:
    """C_EN and w_EN_N at an instant. Results are cached per instant."""
    epoch_tt = epoch.tt
    return _earth_orientation_cached(float(epoch_tt.jd1), float(epoch_tt.jd2))


def C_EN_at(C_EN: np.ndarray, dt: float | np.ndarray) -> np.ndarray:
    """Propagate C_EN by dt seconds: E keeps rotating about its own z axis.

    dt may be a scalar (returns 3x3) or an array of n values (returns n x 3 x 3).
    """
    angle = W_EARTH * np.asarray(dt, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    zero, one = np.zeros_like(angle), np.ones_like(angle)
    C_rot = np.array([[c, s, zero], [-s, c, zero], [zero, zero, one]])  # R3 for each dt
    C_rot = np.moveaxis(C_rot, (0, 1), (-2, -1))
    return C_rot @ C_EN
