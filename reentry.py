"""Deterministic 3D reentry of a point-mass vehicle over a rotating Earth.

Model:
  * Integrated in N (GCRF, inertial), state layout REENTRY_X: r_BN_N, v_BN_N.
  * Point-mass gravity on a spherical Earth, exponential atmosphere,
    ballistic-coefficient drag, no lift.
  * The atmosphere rotates with the Earth (frame E = ITRF), so drag acts on the
    air-relative velocity v_BE_N__dE = v_BN_N - w_EN_N x r_BN_N.
  * Earth orientation comes from adapters/earth_orientation.py (astropy).
  * Kernel time is t_tt, seconds past J2000.0 TT; the boundary takes an
    astropy Time (Params.epoch_burn).

Scenario: circular orbit, instantaneous deorbit burn at argument of latitude
arglat_burn, then coast + reentry until the vehicle reaches the ground.

Names follow gnc-conventions v1.1 (docs/gnc-conventions/CONVENTIONS.md).

Run:
    python reentry.py           nominal case: print results and plot
    python reentry.py --check   no-drag sanity check of gravity and the state layout in f()
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field

import numpy as np
from astropy.time import Time
from scipy.integrate import solve_ivp

import reentry_kernel
from adapters.earth_orientation import C_EN_at, earth_orientation, t_tt_from_time
from geo import R_EARTH, plot_coastlines

MU = 3.986004418e14  # Earth gravitational parameter [m^3/s^2]
G0 = 9.80665  # standard gravity, for reporting decelerations in g0 [m/s^2]


class REENTRY_X:
    """Reentry state, 6 elements, SI units.

    r_BN_N  position of the vehicle (B) relative to Earth's center, in N [m]
    v_BN_N  inertial velocity of B relative to Earth's center, in N [m/s]
    """

    r_BN_N = slice(0, 3)
    v_BN_N = slice(3, 6)
    SIZE = 6


def _default_epoch_burn() -> Time:
    return Time("2026-12-02 00:00:00", scale="utc")


@dataclass
class Params:
    epoch_burn: Time = field(default_factory=_default_epoch_burn)  # nominal burn instant
    dt_burn_offset: float = 0.0  # burn timing error: burn happens this long after epoch_burn [s]
    altitude: float = 400e3  # initial circular orbit altitude [m]
    i: float = math.radians(51.6)  # orbit inclination to N's equator [rad]
    # raan and arglat_burn are solved by tools/target_impact.py so the nominal
    # impact lands at Point Nemo (48.8767 S, 123.3933 W) for the default epoch_burn.
    raan: float = math.radians(71.399900)  # right ascension of ascending node, in N [rad]
    arglat_burn: float = math.radians(91.037075)  # argument of latitude at the nominal burn [rad]
    dvmag_burn: float = 100.0  # deorbit burn magnitude [m/s]
    burn_angle: float = 0.0  # burn tilt from retrograde, + toward radially outward [rad]
    burn_angle_oop: float = 0.0  # burn tilt from retrograde, + toward the orbit normal [rad]
    beta: float = 300.0  # ballistic coefficient m / (Cd * A) [kg/m^2]
    rho0: float = 1.225  # sea-level density [kg/m^3]
    density_factor: float = 1.0  # multiplies rho0: atmospheric density uncertainty [-]
    scale_height: float = 7.2e3  # atmosphere scale height H [m]
    earth_rotation: bool = True  # False: Earth and atmosphere fixed in N (regression case)
    dt_max: float = 4 * 3600.0  # give up integrating this long after the burn [s]
    rtol: float = 1e-8  # solver relative tolerance [-]
    atol: float = 1e-3  # solver absolute tolerance, on m and m/s alike [m, m/s]
    solver: str = "numba"  # "numba": compiled RK45 (reentry_kernel.py); else a solve_ivp method, e.g. "RK45"


@dataclass
class Result:
    impacted: bool  # True if the run ended at the ground (not at dt_max or an altitude stop)
    downrange: float  # Earth-fixed ground arc from the start (the burn, for simulate) to the final point [m]
    dt_flight: float  # time from the start (the burn, for simulate) to the end of the run [s]
    peak_decel_g0: float  # max non-gravitational acceleration [g0]
    lat_impact: float  # geocentric latitude of the final point [rad]
    lon_impact: float  # longitude of the final point, east positive [rad]
    azimuth_impact: float  # ground-track heading arriving at the final point, from north toward east [rad]
    vmag_impact_BE__dE: float  # speed relative to the ground (Earth-relative) at the final point [m/s]
    r_impact_BE_E: np.ndarray = field(repr=False)  # final position in E [m]
    t_tt_hist: np.ndarray = field(repr=False)  # [s past J2000 TT]
    x_reentry_hist: np.ndarray = field(repr=False)  # shape (REENTRY_X.SIZE, n)
    altitude_hist: np.ndarray = field(repr=False)  # [m]
    downrange_hist: np.ndarray = field(repr=False)  # [m]
    vmag_hist_BN: np.ndarray = field(repr=False)  # inertial speed [m/s]
    lat_hist: np.ndarray = field(repr=False)  # geocentric latitude [rad]
    lon_hist: np.ndarray = field(repr=False)  # longitude [rad]
    reached_altitude_stop: bool = False  # True if the run ended at fly_from's altitude_stop


# ---------------------------------------------------------------------------
# Equations of motion
# ---------------------------------------------------------------------------
def _cross(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """w x r for a 3-vector w and r of shape (3,) or (3, n).

    Written out by component: np.cross is general but slow for small arrays,
    and this sits inside f, which the solver calls ~600 times per run.
    """
    return np.array([w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2], w[0] * r[1] - w[1] * r[0]])


def f(t_tt: float, x_reentry: np.ndarray, params: Params, w_EN_N: np.ndarray) -> np.ndarray:
    """Equations of motion: return d(x_reentry)/dt in the REENTRY_X layout.

    Frame: N, inertial. w_EN_N is Earth's angular velocity in N (zero when
    Earth rotation is off). The atmosphere moves with the Earth, so drag uses
    the velocity relative to Earth: v_BE_N__dE = v_BN_N - w_EN_N x r_BN_N.

    x_reentry may be one state, shape (6,), or many states side by side,
    shape (6, n). The result has the same shape.
    """
    r_BN_N = x_reentry[REENTRY_X.r_BN_N]
    v_BN_N = x_reentry[REENTRY_X.v_BN_N]
    rmag_BN = np.sqrt(np.sum(r_BN_N * r_BN_N, axis=0))  # np.linalg.norm, without its overhead

    # Exponential atmosphere: rho = rho0 * exp(-h / H), with h = |r| - R_EARTH.
    altitude = rmag_BN - R_EARTH
    rho = params.density_factor * params.rho0 * np.exp(-altitude / params.scale_height)

    # Point-mass gravity, pointing at Earth's center.
    a_grav_N = -MU * r_BN_N / rmag_BN**3

    # Drag acts against the velocity relative to the co-rotating air.
    v_BE_N__dE = v_BN_N - _cross(w_EN_N, r_BN_N)
    vmag_BE__dE = np.sqrt(np.sum(v_BE_N__dE * v_BE_N__dE, axis=0))
    a_drag_N = -rho * vmag_BE__dE * v_BE_N__dE / (2 * params.beta)

    xdot_reentry = np.empty_like(x_reentry)
    xdot_reentry[REENTRY_X.r_BN_N] = v_BN_N
    xdot_reentry[REENTRY_X.v_BN_N] = a_grav_N + a_drag_N
    return xdot_reentry


# ---------------------------------------------------------------------------
# Scaffold
# ---------------------------------------------------------------------------
def orbit_axes_N(params: Params, arglat: float) -> np.ndarray:
    """C_HN for the circular orbit at argument of latitude arglat.

    Rows are the H (RIC) axes expressed in N: radial, in-track, orbit normal.
    """
    c_raan, s_raan = math.cos(params.raan), math.sin(params.raan)
    c_i, s_i = math.cos(params.i), math.sin(params.i)
    c_u, s_u = math.cos(arglat), math.sin(arglat)
    u_radial_N = [c_raan * c_u - s_raan * s_u * c_i, s_raan * c_u + c_raan * s_u * c_i, s_u * s_i]
    u_intrack_N = [-c_raan * s_u - s_raan * c_u * c_i, -s_raan * s_u + c_raan * c_u * c_i, c_u * s_i]
    u_normal_N = [s_raan * s_i, -c_raan * s_i, c_i]
    return np.array([u_radial_N, u_intrack_N, u_normal_N])


def initial_state(params: Params) -> np.ndarray:
    """State in N just after the deorbit burn.

    A late burn (dt_burn_offset > 0) happens further along the orbit. The burn
    points away from retrograde by burn_angle toward radially outward and by
    burn_angle_oop toward the orbit normal (directions in H).
    """
    rmag_BN = R_EARTH + params.altitude
    vmag_circ = math.sqrt(MU / rmag_BN)
    arglat = params.arglat_burn + vmag_circ / rmag_BN * params.dt_burn_offset
    C_HN = orbit_axes_N(params, arglat)

    a, b = params.burn_angle, params.burn_angle_oop
    u_burn_H = np.array([math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b)])
    u_burn_N = C_HN.T @ u_burn_H

    x_reentry = np.empty(REENTRY_X.SIZE)
    x_reentry[REENTRY_X.r_BN_N] = rmag_BN * C_HN[0]
    x_reentry[REENTRY_X.v_BN_N] = vmag_circ * C_HN[1] + params.dvmag_burn * u_burn_N
    return x_reentry


@dataclass(frozen=True)
class EarthAtBurn:
    """Earth's orientation for one flight: E at the burn, then rotating about its z axis."""

    t_tt_burn: float  # burn instant [s past J2000 TT]
    C_burn_EN: np.ndarray  # C_EN at the burn
    w_EN_N: np.ndarray  # Earth's angular velocity in N, zero with rotation off [rad/s]

    def C_EN(self, t_tt: float | np.ndarray) -> np.ndarray:
        """C_EN at t_tt (3x3), or at each of n instants (n x 3 x 3)."""
        if not self.w_EN_N.any():  # rotation off: E stays where it was at the burn
            return np.broadcast_to(self.C_burn_EN, np.shape(t_tt) + (3, 3))
        return C_EN_at(self.C_burn_EN, np.asarray(t_tt) - self.t_tt_burn)


def earth_at_burn(params: Params) -> EarthAtBurn:
    """Earth's orientation at the (possibly late) burn of params, for the whole flight."""
    C_epoch_EN, w_EN_N = earth_orientation(params.epoch_burn)
    t_tt_burn = t_tt_from_time(params.epoch_burn) + params.dt_burn_offset
    if not params.earth_rotation:
        return EarthAtBurn(t_tt_burn, C_epoch_EN, np.zeros(3))
    return EarthAtBurn(t_tt_burn, C_EN_at(C_epoch_EN, params.dt_burn_offset), w_EN_N)


def simulate(params: Params) -> Result:
    """Fly params from just after the deorbit burn to the ground (or dt_max)."""
    earth = earth_at_burn(params)
    return fly_from(params, earth, earth.t_tt_burn, initial_state(params))


def fly_from(params: Params, earth: EarthAtBurn, t_tt_start: float, x_reentry_start: np.ndarray,
             altitude_stop: float | None = None, t_tt_extra: np.ndarray | None = None) -> Result:
    """Fly from any state until the ground, altitude_stop (falling through it) or dt_max after t_tt_start.

    earth is the flight's Earth orientation (earth_at_burn of the parent flight), so
    a fragment released partway through sees the same Earth as the vehicle it came
    from. t_tt_extra: instants to include in the histories exactly (those inside
    the flight), e.g. candidate breakup times. Downrange and dt_flight are measured
    from t_tt_start.
    """
    w_EN_N = earth.w_EN_N
    if params.solver == "numba":
        sol = _solve_compiled(params, w_EN_N, t_tt_start, x_reentry_start, altitude_stop)
    else:
        sol = _solve_scipy(params, w_EN_N, t_tt_start, x_reentry_start, altitude_stop)
    if sol.status == -1:
        raise RuntimeError(f"Integration failed: {sol.message}")
    impacted = sol.t_events[0].size > 0
    reached_altitude_stop = altitude_stop is not None and sol.t_events[1].size > 0 and not impacted
    return _result(params, earth, sol, impacted, reached_altitude_stop, t_tt_extra)


class _CompiledSolution:
    """The parts of solve_ivp's result that fly_from uses, from reentry_kernel.integrate."""

    def __init__(self, t_tt_steps, x_reentry_steps, h_steps, Q_steps, status, event):
        self.t = t_tt_steps
        self.y = x_reentry_steps.T
        self._h_steps, self._Q_steps, self._x_reentry_steps = h_steps, Q_steps, x_reentry_steps
        self.status = status
        self.message = "step size became too small" if status == reentry_kernel.STATUS_FAILED else ""
        self.t_events = [np.array([t_tt_steps[-1]]) if event == k else np.empty(0)
                         for k in (reentry_kernel.EVENT_GROUND, reentry_kernel.EVENT_STOP)]

    def sol(self, t_tt):
        t_tt = np.asarray(t_tt, dtype=float)
        x_reentry = reentry_kernel.dense_many(self.t, self._x_reentry_steps, self._h_steps, self._Q_steps,
                                              np.atleast_1d(t_tt))
        return x_reentry[:, 0] if t_tt.ndim == 0 else x_reentry


def _solve_compiled(params: Params, w_EN_N: np.ndarray, t_tt_start: float, x_reentry_start: np.ndarray,
                    altitude_stop: float | None) -> _CompiledSolution:
    return _CompiledSolution(*reentry_kernel.integrate(
        float(t_tt_start), np.asarray(x_reentry_start, dtype=float), float(t_tt_start + params.dt_max),
        params.rtol, params.atol, MU, R_EARTH, params.density_factor * params.rho0, params.scale_height,
        params.beta, np.asarray(w_EN_N, dtype=float), math.nan if altitude_stop is None else float(altitude_stop)))


def _solve_scipy(params: Params, w_EN_N: np.ndarray, t_tt_start: float, x_reentry_start: np.ndarray,
                 altitude_stop: float | None):
    def rhs(t_tt, x_reentry):
        return f(t_tt, x_reentry, params, w_EN_N)

    def ground(t_tt, x_reentry):
        r_BN_N = x_reentry[REENTRY_X.r_BN_N]
        return math.sqrt(r_BN_N @ r_BN_N) - R_EARTH

    ground.terminal = True
    ground.direction = -1
    events = [ground]
    if altitude_stop is not None:
        def stop(t_tt, x_reentry):
            return ground(t_tt, x_reentry) - altitude_stop

        stop.terminal = True
        stop.direction = -1
        events.append(stop)

    return solve_ivp(
        rhs,
        (t_tt_start, t_tt_start + params.dt_max),
        x_reentry_start,
        method=params.solver,
        events=events,
        rtol=params.rtol,
        atol=params.atol,
        dense_output=True,
    )


def _result(params: Params, earth: EarthAtBurn, sol, impacted: bool, reached_altitude_stop: bool,
            t_tt_extra: np.ndarray | None) -> Result:
    """Histories and summary numbers of a solved flight."""
    w_EN_N = earth.w_EN_N

    # Histories on the solver's own steps plus a fixed HIST_DT grid (dense output),
    # so ground-track quantities such as downrange don't depend on step size.
    t_tt_hist = np.union1d(sol.t, np.arange(sol.t[0], sol.t[-1], HIST_DT))
    if t_tt_extra is not None:
        t_tt_extra = np.asarray(t_tt_extra, dtype=float)
        t_tt_hist = np.union1d(t_tt_hist, t_tt_extra[(t_tt_extra >= sol.t[0]) & (t_tt_extra <= sol.t[-1])])
    x_reentry_hist = sol.sol(t_tt_hist)
    x_reentry_hist[:, 0], x_reentry_hist[:, -1] = sol.y[:, 0], sol.y[:, -1]
    r_hist_BN_N = x_reentry_hist[REENTRY_X.r_BN_N]
    v_hist_BN_N = x_reentry_hist[REENTRY_X.v_BN_N]
    altitude_hist = np.linalg.norm(r_hist_BN_N, axis=0) - R_EARTH

    # Ground track in E.
    C_hist_EN = earth.C_EN(t_tt_hist)  # (n, 3, 3)
    r_hist_BE_E = np.einsum("nij,jn->in", C_hist_EN, r_hist_BN_N)
    u_hist_BE_E = r_hist_BE_E / np.linalg.norm(r_hist_BE_E, axis=0)
    lat_hist = np.arcsin(u_hist_BE_E[2])
    lon_hist = np.arctan2(u_hist_BE_E[1], u_hist_BE_E[0])

    # Downrange: Earth-fixed ground arc, summed step by step so it can exceed half the globe.
    sin_step = np.linalg.norm(np.cross(u_hist_BE_E[:, :-1], u_hist_BE_E[:, 1:], axis=0), axis=0)
    cos_step = np.sum(u_hist_BE_E[:, :-1] * u_hist_BE_E[:, 1:], axis=0)
    downrange_hist = R_EARTH * np.concatenate(([0.0], np.cumsum(np.arctan2(sin_step, cos_step))))

    v_end_BE_N__dE = v_hist_BN_N[:, -1] - _cross(w_EN_N, r_hist_BN_N[:, -1])
    return Result(
        impacted=impacted,
        downrange=float(downrange_hist[-1]),
        dt_flight=float(t_tt_hist[-1] - t_tt_hist[0]),
        peak_decel_g0=_peak_decel_g0(sol, t_tt_hist, altitude_hist, params, w_EN_N),
        lat_impact=float(lat_hist[-1]),
        lon_impact=float(lon_hist[-1]),
        azimuth_impact=_arrival_azimuth(u_hist_BE_E, altitude_hist),
        vmag_impact_BE__dE=float(np.linalg.norm(v_end_BE_N__dE)),
        r_impact_BE_E=r_hist_BE_E[:, -1],
        t_tt_hist=t_tt_hist,
        x_reentry_hist=x_reentry_hist,
        altitude_hist=altitude_hist,
        downrange_hist=downrange_hist,
        vmag_hist_BN=np.linalg.norm(v_hist_BN_N, axis=0),
        lat_hist=lat_hist,
        lon_hist=lon_hist,
        reached_altitude_stop=reached_altitude_stop,
    )


AZIMUTH_ALTITUDE = 80e3  # ground-track heading is measured from this altitude to the impact [m]


def _arrival_azimuth(u_hist_BE_E: np.ndarray, altitude_hist: np.ndarray) -> float:
    """Ground-track heading arriving at the final point, from north toward east [rad].

    Taken along the great circle from the ground point under the AZIMUTH_ALTITUDE
    crossing to the final point. The velocity at the ground is no use for this:
    the capsule falls almost vertically, and its tiny leftover horizontal
    velocity has been turned around by Earth's rotation.
    """
    below = np.flatnonzero(altitude_hist < AZIMUTH_ALTITUDE)
    k_from = below[0] if below.size else 0
    u_end_E, u_from_E = u_hist_BE_E[:, -1], u_hist_BE_E[:, k_from]
    lat, lon = math.asin(u_end_E[2]), math.atan2(u_end_E[1], u_end_E[0])
    u_east_E = np.array([-math.sin(lon), math.cos(lon), 0.0])
    u_north_E = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
    # Bearing from the final point back toward where the track came from, reversed.
    bearing_back = math.atan2(u_from_E @ u_east_E, u_from_E @ u_north_E)
    return math.remainder(bearing_back + math.pi, 2 * math.pi)


HIST_DT = 5.0  # spacing of the fixed grid added to the result histories [s]
PEAK_DECEL_ALTITUDE = 150e3  # below this, drag can matter [m]
PEAK_DECEL_DT = 0.5  # sampling interval for the peak-deceleration search [s]


def _peak_decel_g0(sol, t_tt_hist, altitude_hist, params: Params, w_EN_N) -> float:
    """Max non-gravitational acceleration in g0, from the dense solution.

    The solver's own steps can straddle the drag pulse, so the peak is
    searched on a fixed fine grid over the part of the flight below
    PEAK_DECEL_ALTITUDE (plus the solver's own points there).

    Non-gravitational acceleration = total acceleration from f minus gravity.
    With no lift and no thrust after the burn, that is the drag the crew feels.
    """
    low = altitude_hist < PEAK_DECEL_ALTITUDE
    if not low.any():
        return 0.0
    t_tt_start = t_tt_hist[low][0]
    t_tt_grid = np.union1d(np.arange(t_tt_start, t_tt_hist[-1], PEAK_DECEL_DT), t_tt_hist[low])
    x_reentry_grid = sol.sol(t_tt_grid)
    a_total_N = f(t_tt_grid, x_reentry_grid, params, w_EN_N)[REENTRY_X.v_BN_N]
    r_grid_BN_N = x_reentry_grid[REENTRY_X.r_BN_N]
    a_grav_N = -MU * r_grid_BN_N / np.linalg.norm(r_grid_BN_N, axis=0) ** 3
    return float(np.max(np.linalg.norm(a_total_N - a_grav_N, axis=0)) / G0)


def run_check() -> bool:
    """No drag, no burn, one orbit: altitude must stay constant."""
    params = Params(beta=1e30, dvmag_burn=0.0)
    params.dt_max = 2 * math.pi * math.sqrt((R_EARTH + params.altitude) ** 3 / MU)
    result = simulate(params)
    drift = float(np.max(np.abs(result.altitude_hist - params.altitude)))
    ok = not result.impacted and drift < 1.0
    print(f"No-drag circular orbit, one period: max altitude drift = {drift:.3g} m")
    print("PASS" if ok else "FAIL: gravity, altitude or state layout in f() is off")
    return ok


def plot(result: Result) -> None:
    import matplotlib.pyplot as plt

    dt_burn_hist = result.t_tt_hist - result.t_tt_hist[0]
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16, 4.5))
    lon_deg = np.degrees(result.lon_hist)
    # Break the line where the track wraps across +-180 deg longitude.
    lon_deg = np.where(np.abs(np.diff(lon_deg, prepend=lon_deg[0])) > 180, np.nan, lon_deg)
    ax0.plot(lon_deg, np.degrees(result.lat_hist))
    ax0.plot(np.degrees(result.lon_impact), np.degrees(result.lat_impact), "rx", markersize=10)
    ax0.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude [deg]", ylabel="Latitude [deg]",
            title=f"Ground track ({dt_burn_hist[-1] / 60:.0f} min)")
    plot_coastlines(ax0)
    ax1.plot(result.downrange_hist / 1e3, result.altitude_hist / 1e3)
    ax1.set(xlabel="Downrange [km]", ylabel="Altitude [km]", title="Altitude vs downrange")
    ax2.plot(result.vmag_hist_BN / 1e3, result.altitude_hist / 1e3)
    ax2.set(xlabel="Inertial speed [km/s]", ylabel="Altitude [km]", title="Altitude vs speed")
    for ax in (ax0, ax1, ax2):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the no-drag sanity check")
    args = parser.parse_args(argv)

    if args.check:
        return 0 if run_check() else 1

    result = simulate(Params())
    print(f"Impacted:       {result.impacted}")
    print(f"Impact point:   {math.degrees(result.lat_impact):+.3f} deg lat, "
          f"{math.degrees(result.lon_impact):+.3f} deg lon")
    print(f"Downrange:      {result.downrange / 1e3:,.0f} km")
    print(f"Flight time:    {result.dt_flight / 60:,.1f} min")
    print(f"Peak decel:     {result.peak_decel_g0:.2f} g0")
    plot(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
