"""Step 4: breakup of the vehicle into debris, and each fragment's flight to the ground.

Two kinds of breakup:

  natural  heating and loads tear the vehicle apart at the end of every reentry, at an
           altitude sampled in ALTITUDE_BREAKUP (DAS/ORSAT-style analyses use 78 km).
           Pieces separate gently (up to DVMAG_BREAKUP_MAX).
  early    an in-flight failure breaks the vehicle up at a chosen time after the burn,
           before its natural breakup; pieces separate harder (up to DVMAG_EXPLOSION_MAX).
           Sweeping that time along the reentry gives a debris footprint for each
           instant: where the debris would land if the vehicle broke up right then.

There is no heating model: FRAGMENT_CLASSES lists only the pieces that survive to
the ground, as a demise analysis (DAS, ORSAT, DRAMA) would report them. Each
fragment flies on its own from the breakup state with its own ballistic coefficient
(dispersed, since a tumbling piece's drag is uncertain) and a separation velocity
in a random direction. Fragments landing with less than KINETIC_ENERGY_HAZARD
cannot cause a casualty (the 15 J threshold of NASA-STD-8719.14 and FAA practice).

The catalog, the vehicle mass and the separation speeds are ILLUSTRATIVE, not data
for a real vehicle. Plain SI snake_case for quantities with no gnc-conventions token
(ROADMAP.md, Conventions).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from reentry_mc.monte_carlo import map_runs, sample_params
from reentry_mc.reentry import REENTRY_X, EarthAtBurn, Params, earth_at_burn, fly_from, initial_state

VEHICLE_MASS = 2000.0  # [kg] (illustrative); with beta = 300 kg/m^2 and 5 m^2 this is C_D = 1.33
ALTITUDE_BREAKUP = (72e3, 84e3)  # natural breakup altitude, uniform [m]
DVMAG_BREAKUP_MAX = 10.0  # natural breakup: separation speed uniform on [0, this] [m/s]
DVMAG_EXPLOSION_MAX = 50.0  # early breakup from a failure: [0, this] [m/s] (illustrative)
SIGMA_LN_BETA_FRAGMENT = 0.2  # each fragment's beta, lognormal about its class value [-]
KINETIC_ENERGY_HAZARD = 15.0  # fragments landing with less can't cause a casualty [J]


@dataclass(frozen=True)
class FragmentClass:
    """Identical surviving pieces of one kind."""

    name: str
    count: int  # pieces per breakup
    mass: float  # each [kg]
    beta: float  # ballistic coefficient, tumbling [kg/m^2]
    area: float  # projected area, tumbling average [m^2]


# Surviving pieces of a 2 t vehicle (illustrative; about 8% of its mass reaches the ground).
# beta = mass / (C_D * area) with C_D about 1 for a tumbling piece.
FRAGMENT_CLASSES = (
    FragmentClass("main engine", 1, 60.0, 120.0, 0.5),
    FragmentClass("propellant tank", 1, 40.0, 35.0, 1.1),
    FragmentClass("reaction wheel", 4, 6.0, 110.0, 0.06),
    FragmentClass("battery module", 2, 15.0, 190.0, 0.08),
    FragmentClass("structural fitting", 6, 2.0, 60.0, 0.03),
    FragmentClass("small debris", 6, 0.3, 25.0, 0.01),
    FragmentClass("insulation", 6, 0.05, 8.0, 0.006),
)


def fragment_list(classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES) -> np.ndarray:
    """Class index of each fragment of one breakup, each class repeated by its count."""
    return np.repeat(np.arange(len(classes)), [c.count for c in classes])


@dataclass
class Fragments:
    """The fragments of one breakup, one entry per fragment."""

    fragment_class: np.ndarray  # index into the catalog
    impacted: np.ndarray  # False: still in orbit at dt_max (reenters uncontrolled later)
    lat: np.ndarray  # impact [rad], nan if not impacted
    lon: np.ndarray  # [rad]
    kinetic_energy: np.ndarray  # at impact, Earth-relative [J], nan if not impacted


def hazardous(fragments: Fragments) -> np.ndarray:
    """Fragments that can cause a casualty: landing with at least KINETIC_ENERGY_HAZARD, or still in orbit.

    A fragment still up at dt_max is counted as hazardous: its energy when it does land is unknown.
    """
    return ~fragments.impacted | (fragments.kinetic_energy >= KINETIC_ENERGY_HAZARD)


def sample_fragment_dispersions(rng: np.random.Generator, fragment_class: np.ndarray,
                                classes: tuple[FragmentClass, ...], dvmag_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Each fragment's beta and separation velocity: (beta [kg/m^2], dv_breakup_N (3, n) [m/s]).

    beta is lognormal about its class value. The separation velocity points in a
    uniformly random direction (a normalized 3D normal draw) with a magnitude
    uniform on [0, dvmag_max].
    """
    beta_class = np.array([c.beta for c in classes])[fragment_class]
    rng_beta = rng.lognormal(np.log(beta_class), SIGMA_LN_BETA_FRAGMENT)
    rng_direction_N = rng.normal(size=(3, len(fragment_class)))
    rng_dvmag_breakup = rng.uniform(0.0, dvmag_max, len(fragment_class))
    u_breakup_N = rng_direction_N / np.linalg.norm(rng_direction_N, axis=0)
    return rng_beta, rng_dvmag_breakup * u_breakup_N


def fly_fragments(params: Params, earth: EarthAtBurn, t_tt_breakup: float, x_reentry_breakup: np.ndarray,
                  beta: np.ndarray, dv_breakup_N: np.ndarray, fragment_class: np.ndarray,
                  classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES) -> Fragments:
    """Fly each fragment from the breakup state, with its own beta and separation velocity, to the ground.

    params supplies the atmosphere (including the run's density dispersion) and the
    solver settings; only beta changes per fragment.
    """
    n = len(fragment_class)
    impacted = np.zeros(n, dtype=bool)
    lat, lon, kinetic_energy = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    mass = np.array([c.mass for c in classes])[fragment_class]
    for k in range(n):
        x_reentry_start = x_reentry_breakup.copy()
        x_reentry_start[REENTRY_X.v_BN_N] += dv_breakup_N[:, k]
        result = fly_from(replace(params, beta=float(beta[k])), earth, t_tt_breakup, x_reentry_start)
        if result.impacted:
            impacted[k] = True
            lat[k], lon[k] = result.lat_impact, result.lon_impact
            kinetic_energy[k] = 0.5 * mass[k] * result.vmag_impact_BE__dE**2
    return Fragments(fragment_class, impacted, lat, lon, kinetic_energy)


def _no_fragments_landed(fragment_class: np.ndarray) -> Fragments:
    n = len(fragment_class)
    return Fragments(fragment_class, np.zeros(n, dtype=bool), np.full(n, np.nan), np.full(n, np.nan),
                     np.full(n, np.nan))


@dataclass
class BreakupRun:
    """One breakup: where and when the vehicle came apart, and where its pieces landed."""

    natural: bool  # True: heating and loads at the end of reentry; False: early, from a failure
    broke_up: bool  # False: the vehicle was still in orbit at dt_max (its pieces reenter uncontrolled)
    altitude_breakup: float  # [m]
    dt_breakup: float  # burn to breakup [s], nan if it never broke up
    lat_breakup: float  # vehicle position at breakup [rad], nan if it never broke up
    lon_breakup: float  # [rad]
    dvmag_breakup_max: float  # separation speeds were uniform on [0, this] [m/s]
    fragments: Fragments


def fly_breakup_sweep(rng: np.random.Generator, nominal_params: Params, dt_breakups: np.ndarray,
                      classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES) -> list[BreakupRun]:
    """One dispersed flight, broken up at each of dt_breakups after its burn: one BreakupRun per time.

    A time before the flight's natural breakup is an early breakup there; a time at
    or after it is just the natural breakup (flown once, shared by those times).
    Draws, in this order: the usual dispersions (sample_params), the natural breakup
    altitude, the natural fragments' dispersions, then each time's early fragments'.
    """
    params = sample_params(rng, nominal_params)
    rng_altitude_breakup = rng.uniform(*ALTITUDE_BREAKUP)
    fragment_class = fragment_list(classes)
    natural_dispersions = sample_fragment_dispersions(rng, fragment_class, classes, DVMAG_BREAKUP_MAX)
    early_dispersions = [sample_fragment_dispersions(rng, fragment_class, classes, DVMAG_EXPLOSION_MAX)
                         for _ in dt_breakups]

    earth = earth_at_burn(params)
    t_tt_breakups = earth.t_tt_burn + np.asarray(dt_breakups, dtype=float)
    parent = fly_from(params, earth, earth.t_tt_burn, initial_state(params), altitude_stop=rng_altitude_breakup,
                      t_tt_extra=t_tt_breakups)
    t_tt_end = parent.t_tt_hist[-1]

    natural_run: BreakupRun | None = None
    runs = []
    for t_tt_breakup, (beta, dv_breakup_N) in zip(t_tt_breakups, early_dispersions):
        if t_tt_breakup < t_tt_end:
            k = int(np.searchsorted(parent.t_tt_hist, t_tt_breakup))
            fragments = fly_fragments(params, earth, t_tt_breakup, parent.x_reentry_hist[:, k], beta, dv_breakup_N,
                                      fragment_class, classes)
            runs.append(BreakupRun(False, True, float(parent.altitude_hist[k]), float(t_tt_breakup - earth.t_tt_burn),
                                   float(parent.lat_hist[k]), float(parent.lon_hist[k]), DVMAG_EXPLOSION_MAX,
                                   fragments))
            continue
        if natural_run is None:
            if parent.reached_altitude_stop:
                fragments = fly_fragments(params, earth, t_tt_end, parent.x_reentry_hist[:, -1], *natural_dispersions,
                                          fragment_class, classes)
                natural_run = BreakupRun(True, True, rng_altitude_breakup, float(t_tt_end - earth.t_tt_burn),
                                         parent.lat_impact, parent.lon_impact, DVMAG_BREAKUP_MAX, fragments)
            else:
                natural_run = BreakupRun(True, False, rng_altitude_breakup, np.nan, np.nan, np.nan, DVMAG_BREAKUP_MAX,
                                         _no_fragments_landed(fragment_class))
        runs.append(natural_run)
    return runs


def fly_breakup(rng: np.random.Generator, nominal_params: Params,
                classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES) -> BreakupRun:
    """One dispersed flight with its natural breakup.

    The same draws, in the same order, as the natural part of fly_breakup_sweep.
    """
    return fly_breakup_sweep(rng, nominal_params, np.array([np.inf]), classes)[0]


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------
def _breakup_chunk(nominal_params: Params, classes: tuple[FragmentClass, ...],
                   seeds: list[np.random.SeedSequence]) -> list[BreakupRun]:
    return [fly_breakup(np.random.default_rng(seed), nominal_params, classes) for seed in seeds]


def _sweep_chunk(nominal_params: Params, dt_breakups: np.ndarray, classes: tuple[FragmentClass, ...],
                 seeds: list[np.random.SeedSequence]) -> list[list[BreakupRun]]:
    return [fly_breakup_sweep(np.random.default_rng(seed), nominal_params, dt_breakups, classes) for seed in seeds]


def run_breakup_batch(n: int, seed: int | list[int], nominal_params: Params, workers: int = 1,
                      classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES) -> list[BreakupRun]:
    """n dispersed flights with their natural breakup, run k from stream k (monte_carlo.map_runs)."""
    return map_runs(n, seed, partial(_breakup_chunk, nominal_params, classes), workers)


def run_breakup_sweep(n: int, seed: int | list[int], nominal_params: Params, dt_breakups: np.ndarray,
                      workers: int = 1, classes: tuple[FragmentClass, ...] = FRAGMENT_CLASSES
                      ) -> list[list[BreakupRun]]:
    """n dispersed flights, each broken up at every one of dt_breakups: result[run][time]."""
    return map_runs(n, seed, partial(_sweep_chunk, nominal_params, np.asarray(dt_breakups, dtype=float), classes),
                    workers)


@dataclass
class Debris:
    """The fragments of a batch of breakups, one entry per fragment."""

    run: np.ndarray  # which run (breakup) each fragment came from
    fragment_class: np.ndarray
    impacted: np.ndarray
    lat: np.ndarray  # [rad]
    lon: np.ndarray  # [rad]
    kinetic_energy: np.ndarray  # [J]
    hazardous: np.ndarray  # can cause a casualty (hazardous())
    n_runs: int


def debris_from_runs(runs: list[BreakupRun]) -> Debris:
    """Flatten a batch of breakups into one entry per fragment, numbered by run."""
    def joined(name):
        return np.concatenate([getattr(run.fragments, name) for run in runs])

    run = np.concatenate([np.full(len(r.fragments.lat), k) for k, r in enumerate(runs)])
    every = Fragments(joined("fragment_class"), joined("impacted"), joined("lat"), joined("lon"),
                      joined("kinetic_energy"))
    return Debris(run, every.fragment_class, every.impacted, every.lat, every.lon, every.kinetic_energy,
                  hazardous(every), len(runs))
