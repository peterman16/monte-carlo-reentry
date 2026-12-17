# Reentry Monte Carlo and Casualty Risk

[![tests](https://github.com/peterman16/monte-carlo-reentry/actions/workflows/tests.yml/badge.svg)](https://github.com/peterman16/monte-carlo-reentry/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A 3D reentry simulation over a rotating Earth, with a Monte Carlo harness, breakup and debris
modeling, and FAA Part 450-style casualty risk scored against real world population data.

[![A spacecraft reentering over the Gulf of Mexico, with the debris footprint of a breakup at that instant](https://media.schmittpictures.com/projects/monte-carlo-reentry/breakup-sweep-poster.webp)](https://schmittpictures.com/aerospace/monte-carlo-reentry/)

*Click the image for the video and the full write-up. At every instant, the orange cloud shows where
the debris would land if the vehicle broke up right then, and the red outline holds 97% of it.*

> **A learning project.** The vehicle, its fragment list and the failure probabilities are
> illustrative, not data for a real spacecraft.

## Why

When a spacecraft is brought down on purpose, the operator has to show that it is unlikely to hurt
anyone on the ground. In the US that rule is the FAA's
[14 CFR Part 450](https://www.ecfr.gov/current/title-14/chapter-III/subchapter-C/part-450). Tools like
NASA's DAS and ESA's DRAMA do this analysis. I wanted to understand what goes on under the hood, so
I built the chain myself, one step at a time.

The limits it works toward:

| Measure | Limit |
|---|---|
| **Collective risk, E<sub>c</sub>** (§450.101(b)(1)): expected number of people hurt, per reentry | 1 × 10⁻⁴ |
| **Individual risk, P<sub>c</sub>** (§450.101(b)(2)): chance that any one person is hurt, per reentry | 1 × 10⁻⁶ |
| **High-consequence events** (§450.101(c)): expected casualties *given* a foreseeable failure | 1 × 10⁻³ |
| **Hazard areas** (§450.133): regions that contain all hazardous debris from a normal flight | 97% probability |

## What it does

1. **Fly one reentry** (`reentry.py`). A 400 km circular orbit at 51.6°, an instantaneous deorbit
   burn, then point-mass gravity, an exponential atmosphere and ballistic drag down to the ground.
   The state is integrated in GCRF, the Earth's real orientation comes from astropy, and the
   atmosphere turns with the Earth. A targeting tool aims the nominal impact; the default is Point
   Nemo.
2. **Fly thousands** (`monte_carlo.py`). Each run disperses the burn magnitude, pointing and timing,
   the ballistic coefficient and the atmospheric density. Every run has its own random stream from one
   seed, so a batch reproduces on any number of cores.
3. **Turn impacts into risk** (`risk.py`, `population.py`). Impacts are scored against the GPW v4.11
   2020 world population grid: E<sub>c</sub> three ways (sample average, gridded, kernel density),
   P<sub>c</sub> per populated cell, and the 97% containment region, checked on held-out runs.
4. **Failure modes** (`failure_modes.py`). Underburn, overburn and attitude failure, each with its
   own batch, conditional E<sub>c</sub> and a probability-weighted total per flight.
5. **Break it apart** (`debris.py`, `breakup.py`). A natural breakup at 72–84 km into 26 surviving
   pieces, each flying its own dispersed trajectory, plus a sweep of early breakups along the whole
   reentry.
6. **Visualize** (`viz_plotly/`, `viz_cesium/`). An interactive Plotly globe, and a CesiumJS
   animation of the breakup sweep that records itself to MP4.

The flight runs in a Numba port of SciPy's RK45 (`reentry_kernel.py`). It matches SciPy to the
millimetre with the same steps and runs 17–37× faster, about 1.5 ms per flight.

| ![1,000 dispersed impacts, their 97% containment region and convergence](https://media.schmittpictures.com/projects/monte-carlo-reentry/dispersion-footprint.webp) |
|---|
| 1,000 dispersed reentries aimed at Point Nemo: footprint, 97% containment region and convergence. |

| ![Expected casualties given breakup against time after the burn](https://media.schmittpictures.com/projects/monte-carlo-reentry/ec-given-breakup.webp) |
|---|
| Expected casualties if the vehicle broke up at each instant of a reentry aimed off Florida. |

## Quick start

Needs Python 3.12 or newer. Tested on Windows and, in CI, on Linux.

```bash
git clone https://github.com/peterman16/monte-carlo-reentry.git
cd monte-carlo-reentry
python -m pip install -e ".[dev]"   # editable install, plus pytest

reentry-flight                      # one nominal reentry: prints results and plots
python -m pytest                    # the test suite (about 30 s)
```

Install editable (`-e`): the package finds `data/` in the repo. For the visualizations, use
`".[dev,viz]"`, which adds `plotly` and `imageio-ffmpeg`; their tests are skipped without them.

The population grid and coastlines are committed in `data/`, so nothing else needs downloading.

## Usage

```bash
# Monte Carlo: 1,000 runs aimed at Point Nemo, with Part 450 risk against world population
reentry-mc --population data/gpw_v4_population_count_rev11_2020_15_min.asc

# Aim somewhere else (--target LAT LON in degrees)
reentry-mc --target -25 134 --population data/gpw_v4_population_count_rev11_2020_15_min.asc

# Failure modes and the total risk of a flight (about 20 s)
reentry-failures

# Natural breakup into debris, plus early breakups swept along the reentry (about 30 s)
reentry-breakup

# Solve for the orbit and burn timing that put the nominal impact on a point
reentry-target --lat -48.8767 --lon -123.3933
```

The batch commands (`reentry-mc`, `reentry-failures`, `reentry-breakup`) all take `--n`, `--seed`,
`--target`, `--population` and `--no-plot`; `--help` lists the rest. Each command is also a
module: `reentry-mc` is `python -m reentry_mc.monte_carlo`. Batches run serially by default;
`--workers N` uses N processes, which only pays off for batches of minutes.

The visualizations have their own instructions: [`viz_plotly/README.md`](viz_plotly/README.md) and
[`viz_cesium/README.md`](viz_cesium/README.md).

## Layout

The simulation is one package, `src/reentry_mc/`:

| Module | What's in it |
|---|---|
| `reentry.py` | Equations of motion, `simulate` and `fly_from`, the nominal scenario |
| `reentry_kernel.py` | The compiled RK45 flight (Numba) |
| `targeting.py`, `target_impact.py` | Aiming the nominal impact |
| `monte_carlo.py` | Dispersions, batches, footprint statistics |
| `risk.py`, `population.py`, `geo.py` | Casualty risk, population grids, geometry and coastlines |
| `failure_modes.py` | Deorbit-burn failure modes and total flight risk |
| `debris.py`, `breakup.py` | Fragment catalog, breakup and debris risk |
| `adapters/` | astropy time and Earth orientation, behind this repo's conventions |

Around it:

| Path | What's in it |
|---|---|
| `tests/` | The test suite; the visualizations keep their tests in their own folders |
| `viz_plotly/`, `viz_cesium/` | Optional visualizations; they import the package, and nothing imports them |
| `data/` | Population grid and coastlines, with sources in [`data/README.md`](data/README.md) |
| `ROADMAP.md` | What's done and what's next |

## Conventions

Names follow a GNC naming convention of my own: `r_BN_N` is the position of the body B relative to
the inertial frame N, expressed in N, so frames, units and rotation directions are always in the name.
`N` is GCRF, `E` is ITRF, `H` is the RIC frame of the burn, and `Ls` is east-north-up at the nominal
impact. Quantities without a registered token use plain SI snake_case.

The convention and its name linter are a git submodule in `docs/gnc-conventions/`. That repository
isn't public yet, so a plain clone leaves the folder empty. Nothing in the simulation or the tests
needs it.

## Limitations and what's next

The physics is deliberately simple: a spherical Earth with point-mass gravity, an exponential
atmosphere with no winds, no lift, an instantaneous burn, and everyone on the ground outdoors.
[`ROADMAP.md`](ROADMAP.md) lists the planned upgrades, among them sheltering, a standard
atmosphere and winds, J2, a heating model per fragment and importance sampling.

## Data

- **Population:** Center for International Earth Science Information Network (CIESIN), Columbia
  University. 2018. *Gridded Population of the World, Version 4 (GPWv4): Population Count,
  Revision 11.* NASA SEDAC. https://doi.org/10.7927/H4JW8BX5
- **Coastlines:** [Natural Earth](https://www.naturalearthdata.com/) 1:110m, public domain.

## License

The code is [MIT licensed](LICENSE). The data in `data/` keeps its own terms, listed in
[`data/README.md`](data/README.md).
