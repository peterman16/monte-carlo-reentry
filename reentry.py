"""Step 1: deterministic planar reentry of a point-mass vehicle.

Model: 2D Earth-centered frame, state [r_x, r_y, v_x, v_y] in SI units.
Point-mass gravity, exponential atmosphere, ballistic-coefficient drag.
No lift, no Earth rotation.

Scenario: circular orbit, instantaneous retrograde deorbit burn,
then coast + reentry until the vehicle reaches the ground.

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
G0 = 9.80665  # standard gravity, for reporting decelerations in g [m/s^2]


@dataclass
class Params:
    altitude: float = 400e3  # initial circular orbit altitude [m]
    dv: float = 100.0  # retrograde deorbit burn magnitude [m/s]
    beta: float = 300.0  # ballistic coefficient m / (Cd * A) [kg/m^2]
    rho0: float = 1.225  # sea-level density [kg/m^3]
    scale_height: float = 7.2e3  # atmosphere scale height H [m]
    t_max: float = 4 * 3600.0  # give up integrating after this long [s]


@dataclass
class Result:
    impacted: bool  # True if the run ended at the ground, not at t_max
    downrange_m: float  # ground arc from burn point to final point [m]
    flight_time_s: float  # time from burn to end of run [s]
    peak_g: float  # max non-gravitational acceleration, in g
    t: np.ndarray = field(repr=False)  # time history [s]
    states: np.ndarray = field(repr=False)  # shape (4, N): r_x, r_y, v_x, v_y
    altitude: np.ndarray = field(repr=False)  # altitude history [m]
    downrange: np.ndarray = field(repr=False)  # downrange history [m]
    speed: np.ndarray = field(repr=False)  # speed history [m/s]


# ---------------------------------------------------------------------------
# Equations of motion
# ---------------------------------------------------------------------------
def f(t: float, state: np.ndarray, params: Params) -> np.ndarray:
    """Equations of motion: return d(state)/dt for state = [r_x, r_y, v_x, v_y].

    Frame: Earth-centered and non-rotating (inertial). The atmosphere is
    assumed not to rotate either, so the air-relative velocity is just v.

    Naming convention in this file:
      state  the full 4-vector
      r      position vector  = state[:2]   (rMag = |r|)
      v      velocity vector  = state[2:]   (vMag = |v|)
    """
    r = state[:2]
    v = state[2:]
    rMag = np.linalg.norm(r)
    vMag = np.linalg.norm(v)

    # Exponential atmosphere: rho = rho0 * exp(-h / H), with h = |r| - R_EARTH.
    altitude = rMag - R_EARTH
    rho = params.rho0 * np.exp(-altitude / params.scale_height)

    # Point-mass gravity, pointing at Earth's center.
    a_grav = -MU * r / rMag**3
    a_drag = -rho * vMag * v / (2 * params.beta)

    return np.concatenate((v, a_grav + a_drag))


# ---------------------------------------------------------------------------
# Scaffold
# ---------------------------------------------------------------------------
def initial_state(params: Params) -> np.ndarray:
    """Circular orbit at +x, moving counterclockwise, after a retrograde burn."""
    r_mag = R_EARTH + params.altitude
    v_circ = math.sqrt(MU / r_mag)
    return np.array([r_mag, 0.0, 0.0, v_circ - params.dv])


def simulate(params: Params) -> Result:
    def rhs(t, state):
        return f(t, state, params)

    def ground(t, state):
        r = state[:2]
        return math.hypot(*r) - R_EARTH

    ground.terminal = True
    ground.direction = -1

    sol = solve_ivp(
        rhs,
        (0.0, params.t_max),
        initial_state(params),
        method="RK45",
        events=ground,
        rtol=1e-10,
        atol=1e-6,
        dense_output=True,
    )
    if sol.status == -1:
        raise RuntimeError(f"Integration failed: {sol.message}")

    # SciPy calls the solution history `sol.y`; here it is the state history.
    t, states = sol.t, sol.y
    r = states[:2]  # position history, shape (2, N)
    v = states[2:]  # velocity history, shape (2, N)
    r_mag = np.hypot(*r)
    altitude = r_mag - R_EARTH
    # Ground arc: unwrapped polar angle swept since the burn, times Earth radius.
    theta = np.unwrap(np.arctan2(r[1], r[0]))
    downrange = (theta - theta[0]) * R_EARTH
    speed = np.hypot(*v)

    peak_g = _peak_g(sol, t, altitude, params)

    return Result(
        impacted=sol.status == 1,
        downrange_m=float(downrange[-1]),
        flight_time_s=float(t[-1]),
        peak_g=peak_g,
        t=t,
        states=states,
        altitude=altitude,
        downrange=downrange,
        speed=speed,
    )


PEAK_G_ALTITUDE = 150e3  # below this, drag can matter [m]
PEAK_G_STEP = 0.5  # sampling interval for the peak-g search [s]


def _peak_g(sol, t: np.ndarray, altitude: np.ndarray, params: Params) -> float:
    """Max non-gravitational acceleration in g, from the dense solution.

    The solver's own steps can straddle the drag pulse, so the peak is
    searched on a fixed fine grid over the part of the flight below
    PEAK_G_ALTITUDE (plus the solver's own points there).

    Non-gravitational acceleration = total acceleration from f minus gravity.
    With no lift and no thrust after the burn, that is the drag the crew feels.
    """
    low = altitude < PEAK_G_ALTITUDE
    if not low.any():
        return 0.0
    t_start = t[low][0]
    t_grid = np.union1d(np.arange(t_start, t[-1], PEAK_G_STEP), t[low])
    states = sol.sol(t_grid)
    accel = np.array([f(ti, si, params)[2:] for ti, si in zip(t_grid, states.T)]).T
    r = states[:2]
    grav = -MU * r / np.hypot(*r) ** 3
    return float(np.max(np.hypot(*(accel - grav))) / G0)


def run_check() -> bool:
    """No drag, no burn, one orbit: altitude must stay constant."""
    params = Params(beta=1e30, dv=0.0)
    params.t_max = 2 * math.pi * math.sqrt((R_EARTH + params.altitude) ** 3 / MU)
    result = simulate(params)
    drift = float(np.max(np.abs(result.altitude - params.altitude)))
    ok = not result.impacted and drift < 1.0
    print(f"No-drag circular orbit, one period: max altitude drift = {drift:.3g} m")
    print("PASS" if ok else "FAIL: gravity, altitude or state layout in f() is off")
    return ok


def plot(result: Result) -> None:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(result.downrange / 1e3, result.altitude / 1e3)
    ax1.set(xlabel="Downrange [km]", ylabel="Altitude [km]", title="Altitude vs downrange")
    ax2.plot(result.speed / 1e3, result.altitude / 1e3)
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
    print(f"Downrange:      {result.downrange_m / 1e3:,.0f} km")
    print(f"Flight time:    {result.flight_time_s / 60:,.1f} min")
    print(f"Peak decel:     {result.peak_g:.2f} g")
    plot(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
