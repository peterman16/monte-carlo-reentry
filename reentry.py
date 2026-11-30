"""Step 1: deterministic planar reentry of a point-mass vehicle.

Model: Earth-centered inertial frame N (GCRF), restricted to its x-y plane.
State layout REENTRY_X: r_BN_N, v_BN_N (2 components each), SI units.
Point-mass gravity, exponential atmosphere, ballistic-coefficient drag.
No lift, no Earth rotation.

Scenario: circular orbit, instantaneous retrograde deorbit burn,
then coast + reentry until the vehicle reaches the ground.

Names follow gnc-conventions v1.0 (docs/gnc-conventions/CONVENTIONS.md).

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
from scipy.integrate import solve_ivp

MU = 3.986004418e14  # Earth gravitational parameter [m^3/s^2]
R_EARTH = 6371e3  # mean Earth radius [m]
G0 = 9.80665  # standard gravity, for reporting decelerations in g0 [m/s^2]


class REENTRY_X:
    """Planar reentry state, 4 elements, in N's x-y plane, SI units.

    r_BN_N  position of the vehicle (B) relative to Earth's center, in N [m]
    v_BN_N  inertial velocity of B relative to Earth's center, in N [m/s]
    """

    r_BN_N = slice(0, 2)
    v_BN_N = slice(2, 4)
    SIZE = 4


@dataclass
class Params:
    altitude: float = 400e3  # initial circular orbit altitude [m]
    dvmag_burn: float = 100.0  # deorbit burn magnitude [m/s]
    burn_angle: float = 0.0  # burn tilt from retrograde, + toward radially outward [rad]
    beta: float = 300.0  # ballistic coefficient m / (Cd * A) [kg/m^2]
    rho0: float = 1.225  # sea-level density [kg/m^3]
    density_factor: float = 1.0  # multiplies rho0: atmospheric density uncertainty [-]
    scale_height: float = 7.2e3  # atmosphere scale height H [m]
    dt_max: float = 4 * 3600.0  # give up integrating this long after the burn [s]
    rtol: float = 1e-8  # solver relative tolerance [-]
    atol: float = 1e-3  # solver absolute tolerance, on m and m/s alike [m, m/s]


@dataclass
class Result:
    impacted: bool  # True if the run ended at the ground, not at dt_max
    downrange: float  # ground arc from burn point to final point [m]
    dt_flight: float  # time from burn to end of run [s]
    peak_decel_g0: float  # max non-gravitational acceleration [g0]
    dt_burn_hist: np.ndarray = field(repr=False)  # time since burn [s]
    x_reentry_hist: np.ndarray = field(repr=False)  # shape (REENTRY_X.SIZE, n)
    altitude_hist: np.ndarray = field(repr=False)  # [m]
    downrange_hist: np.ndarray = field(repr=False)  # [m]
    vmag_hist_BN: np.ndarray = field(repr=False)  # speed [m/s]


# ---------------------------------------------------------------------------
# Equations of motion
# ---------------------------------------------------------------------------
def f(dt_burn: float, x_reentry: np.ndarray, params: Params) -> np.ndarray:
    """Equations of motion: return d(x_reentry)/dt in the REENTRY_X layout.

    Frame: N, Earth-centered and non-rotating (inertial). The atmosphere is
    assumed not to rotate either, so the air-relative velocity is v_BN_N.

    rmag_BN = |r_BN_N|, vmag_BN = |v_BN_N| (CONVENTIONS.md §15 item 2).

    x_reentry may be one state, shape (4,), or many states side by side,
    shape (4, n). The result has the same shape. The solver passes one state;
    post-processing passes a whole time history in a single call.
    """
    r_BN_N = x_reentry[REENTRY_X.r_BN_N]
    v_BN_N = x_reentry[REENTRY_X.v_BN_N]
    rmag_BN = np.linalg.norm(r_BN_N, axis=0)
    vmag_BN = np.linalg.norm(v_BN_N, axis=0)

    # Exponential atmosphere: rho = rho0 * exp(-h / H), with h = |r| - R_EARTH.
    altitude = rmag_BN - R_EARTH
    rho = params.density_factor * params.rho0 * np.exp(-altitude / params.scale_height)

    # Point-mass gravity, pointing at Earth's center.
    a_grav_N = -MU * r_BN_N / rmag_BN**3
    a_drag_N = -rho * vmag_BN * v_BN_N / (2 * params.beta)

    xdot_reentry = np.empty_like(x_reentry)
    xdot_reentry[REENTRY_X.r_BN_N] = v_BN_N
    xdot_reentry[REENTRY_X.v_BN_N] = a_grav_N + a_drag_N
    return xdot_reentry


# ---------------------------------------------------------------------------
# Scaffold
# ---------------------------------------------------------------------------
def initial_state(params: Params) -> np.ndarray:
    """Circular orbit on N's +x axis, moving counterclockwise, after the deorbit burn.

    At that point radially outward is +x and retrograde is -y. The burn points
    burn_angle away from retrograde, toward radially outward when positive.
    """
    rmag_BN = R_EARTH + params.altitude
    vmag_circ = math.sqrt(MU / rmag_BN)
    u_burn_N = np.array([math.sin(params.burn_angle), -math.cos(params.burn_angle)])
    x_reentry = np.empty(REENTRY_X.SIZE)
    x_reentry[REENTRY_X.r_BN_N] = [rmag_BN, 0.0]
    x_reentry[REENTRY_X.v_BN_N] = np.array([0.0, vmag_circ]) + params.dvmag_burn * u_burn_N
    return x_reentry


def simulate(params: Params) -> Result:
    def rhs(dt_burn, x_reentry):
        return f(dt_burn, x_reentry, params)

    def ground(dt_burn, x_reentry):
        r_BN_N = x_reentry[REENTRY_X.r_BN_N]
        return math.hypot(*r_BN_N) - R_EARTH

    ground.terminal = True
    ground.direction = -1

    sol = solve_ivp(
        rhs,
        (0.0, params.dt_max),
        initial_state(params),
        method="RK45",
        events=ground,
        rtol=params.rtol,
        atol=params.atol,
        dense_output=True,
    )
    if sol.status == -1:
        raise RuntimeError(f"Integration failed: {sol.message}")

    # SciPy names the time history `sol.t` and the state history `sol.y`.
    dt_burn_hist, x_reentry_hist = sol.t, sol.y
    r_hist_BN_N = x_reentry_hist[REENTRY_X.r_BN_N]
    v_hist_BN_N = x_reentry_hist[REENTRY_X.v_BN_N]
    altitude_hist = np.hypot(*r_hist_BN_N) - R_EARTH
    # Ground arc: unwrapped polar angle swept since the burn, times Earth radius.
    theta_hist = np.unwrap(np.arctan2(r_hist_BN_N[1], r_hist_BN_N[0]))
    downrange_hist = (theta_hist - theta_hist[0]) * R_EARTH

    return Result(
        impacted=sol.status == 1,
        downrange=float(downrange_hist[-1]),
        dt_flight=float(dt_burn_hist[-1]),
        peak_decel_g0=_peak_decel_g0(sol, dt_burn_hist, altitude_hist, params),
        dt_burn_hist=dt_burn_hist,
        x_reentry_hist=x_reentry_hist,
        altitude_hist=altitude_hist,
        downrange_hist=downrange_hist,
        vmag_hist_BN=np.hypot(*v_hist_BN_N),
    )


PEAK_DECEL_ALTITUDE = 150e3  # below this, drag can matter [m]
PEAK_DECEL_DT = 0.5  # sampling interval for the peak-deceleration search [s]


def _peak_decel_g0(sol, dt_burn_hist: np.ndarray, altitude_hist: np.ndarray, params: Params) -> float:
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
    dt_start = dt_burn_hist[low][0]
    dt_grid = np.union1d(np.arange(dt_start, dt_burn_hist[-1], PEAK_DECEL_DT), dt_burn_hist[low])
    x_reentry_grid = sol.sol(dt_grid)
    a_total_N = f(dt_grid, x_reentry_grid, params)[REENTRY_X.v_BN_N]
    r_grid_BN_N = x_reentry_grid[REENTRY_X.r_BN_N]
    a_grav_N = -MU * r_grid_BN_N / np.hypot(*r_grid_BN_N) ** 3
    return float(np.max(np.hypot(*(a_total_N - a_grav_N))) / G0)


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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(result.downrange_hist / 1e3, result.altitude_hist / 1e3)
    ax1.set(xlabel="Downrange [km]", ylabel="Altitude [km]", title="Altitude vs downrange")
    ax2.plot(result.vmag_hist_BN / 1e3, result.altitude_hist / 1e3)
    ax2.set(xlabel="Speed [km/s]", ylabel="Altitude [km]", title="Altitude vs speed")
    for ax in (ax1, ax2):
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
    print(f"Downrange:      {result.downrange / 1e3:,.0f} km")
    print(f"Flight time:    {result.dt_flight / 60:,.1f} min")
    print(f"Peak decel:     {result.peak_decel_g0:.2f} g0")
    plot(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
