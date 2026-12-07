# Future expansion

Ideas collected while building the project. Rough priority within each section, top first.

## Done

- **3D state** (`REENTRY_X`: 6 elements in N) and **Earth rotation** (co-rotating atmosphere; real GCRF→ITRF orientation from astropy at the burn epoch; impacts as latitude/longitude; burn timing dispersion). Nominal impact targeted at Point Nemo with `tools/target_impact.py`.
- **Step 3, footprint to Part 450 risk** (`risk.py`, `population.py`, `geo.py`, `targeting.py`): intact vehicle, A_c = (√A_vehicle + √A_person)² with everyone unsheltered; collective E_c three ways (sample average with standard error, gridded, kernel density); individual P_c per population cell from a kernel density of the impacts; 97% highest-density containment region (leave-one-out threshold, so it holds 97% of new impacts); top population cells (§450.135(c)); coastlines (Natural Earth 1:110m); `--target` to aim the nominal elsewhere; population from a GPW v4.11 ASCII grid or synthetic.

- **Step 3b, failure modes** (`failure_modes.py`): underburn, overburn and attitude failure during the burn, each with an illustrative probability and its own batch; conditional E_c per mode against 1×10⁻³ (§450.101(c)); total E_c and per-cell individual risk as probability-weighted sums. Runs still in orbit at the end of the simulated time count as uncontrolled reentries spread over the orbit's latitude band.
- **Numba** (2026-12-07): the flight is a compiled port of scipy's RK45 (`reentry_kernel.py`, `Params.solver = "numba"`, scipy's solvers still selectable). It matches scipy to millimetres with the same steps, and `simulate` is 17–37× faster. Kernel-density sums are compiled too (`risk.kde_density`). Measured: a natural breakup 2.2 s → 40 ms; `breakup.py` about 7 min → 31 s; `failure_modes.py` 133 s → 21 s with identical results. Batches now run serially by default (`DEFAULT_WORKERS = 1`), since a worker process takes ~10 s to start.
- **Parallel batches**: process pool with one random stream per run (`SeedSequence(seed).spawn(n)`), so a seed reproduces a batch on any number of cores. This changed the runs a given seed produces, from step 3b on.

- **Step 4, breakup and debris** (`debris.py`, `breakup.py`):
  - natural breakup at a sampled 72–84 km into an illustrative catalog of surviving pieces, each with its own dispersed β, a random separation velocity and A_c = (√A + 0.6)²
  - pieces under 15 J don't count
  - E_c sums each run's pieces, with the runs as the samples
  - individual P_c from one kernel density per fragment class
  - 97% region of hazardous debris
  - early breakup (a failure) swept along the reentry: per breakup time, the debris footprint, its 97% ellipse and E_c given breakup then, plus the mode's E_c for a uniformly random breakup time
  - `reentry.fly_from` restarts a flight from any state
  - the flight is a compiled RK45 (`reentry_kernel.py`, Numba), a port of scipy's that matches it to millimetres and runs 17–37x faster

## Step 4b and on: breakup and debris, continued

- **Animation (goal)**: the vehicle flying the nominal reentry over the globe, with the early-breakup debris footprint (`SweepPoint`: vehicle position, debris, ellipse) moving with it. Needs many more sweep times, so it wants the performance items below first.
- **Sheltering** (§450.135 vulnerability): people in buildings and vehicles, with reduced casualty areas and casualty probabilities by roof class.
- **Fold early breakup into the failure-mode total** (`failure_modes.py`): give it a probability and use the breakup debris instead of an intact vehicle for every outcome.
- **Footprints far from the nominal impact**: kernel densities and ellipses are built in Ls (azimuthal equidistant about the nominal impact), which stretches area by c/sin c at angular distance c. That's about 1.1× at 3,000 km and 3.5× at 15,000 km, so P_c far away is underestimated. This affects early-breakup ellipses and the step 3b overburn and attitude modes. Fix: a local Ls per footprint, or kernels on the sphere.
- **Explosive vs inert debris**: a separate fragment list for an explosion (more, smaller pieces), and the far-field overpressure of any propellant left.
- **Demise**: a lumped-mass heating model per fragment, so the surviving list comes out of the simulation rather than the catalog.
- **Burn timing failures**: minutes off schedule.

## Part 450 items left out of step 3

| Item | Limit | Notes |
|---|---|---|
| Neighboring operations personnel | E_c 2×10⁻⁴, P_c 1×10⁻⁵ (§450.101(b)(1)(ii), (b)(2)(ii)) | Needs a list of who is where |
| Aircraft hazard areas | P(impact) 1×10⁻⁶ (§450.101(b)(3)) | Needs debris and air-traffic data |
| Ships and vessels | §450.135 vulnerability | Ship hazard areas; footprint is mostly ocean |
| Critical assets | 1×10⁻³, critical payload 1×10⁻⁴ (§450.101(b)(4)) | |
| Toxic release, far-field blast | §450.101(b) hazards | Not relevant to an inert intact vehicle |
| Risk-estimate uncertainty | | Importance sampling of the populated tail (see Monte Carlo method) when E_c's standard error is too large |

## Model fidelity

| # | Upgrade | What it adds | Needed for |
|---|---|---|---|
| 3 | Standard atmosphere (US76, then NRLMSISE) | Realistic density profile; altitude-dependent density dispersions instead of one `density_factor` | Credible dispersions |
| 4 | Winds | Lower-atmosphere wind profiles | Light debris drift; Part 450 wind requirements |
| 5 | J2 gravity and oblate Earth | Orbit precession, WGS-84 ground surface, geodetic latitude | Precise impact points |
| 6 | Mach-dependent C_D | β varies through the flight | Accuracy in the dense atmosphere |
| 7 | Lift / bank angle | Guided capsules and lifting bodies | Non-ballistic vehicles |
| 8 | Finite burn | Burn duration, thrust and pointing over time | Realistic deorbit burn errors |
| 11 | Burn direction as a quaternion | Attitude `q_BN` (or `q_BH`) for the burn instead of two angles in H | Real attitude dispersions; finite burns |

## Monte Carlo method

- **Correlated inputs**: e.g. a low-thrust engine that burns longer.
- **`Dispersions` dataclass** instead of module constants, once step 3 needs several vehicle configurations.
- **Convergence-based stopping**: run until a chosen statistic settles instead of a fixed N.
- **Smarter sampling**: Latin hypercube sampling, then importance sampling of the tails. Tail percentiles and Part 450 probabilities (1×10⁻⁴ and below) need far fewer runs this way than with brute force.

## Performance

- **Grazing underburns**: runs whose post-burn perigee sits around 100–135 km dip through the upper atmosphere every orbit for the full `dt_max` and cost about 3× a nominal run. Runs with a higher perigee are already cheap (big solver steps in vacuum), and stopping the grazing ones early would change which of them land, so an early exit doesn't pay. Measured 2026-12-04: risk assessment, not flying, was 90% of a failure analysis until `cell_risk_kde` stopped evaluating every populated cell on Earth.
- **Analytic Kepler coast** to entry interface (~120 km) instead of integrating it. Small gain; the coast is a small share of solver steps.
- **Trim per-run post-processing**: with the flight compiled, most of a run's ~1.5 ms is numpy work in `reentry._result` (histories on the 5 s grid, the 0.5 s peak-deceleration search). Fragments only need the impact point and speed, so a lean `fly_from` mode would roughly halve a breakup again.
- **Kernel density far beyond 10⁴ points**: `risk.kde_density` sums every kernel exactly; past ~10⁴ impacts on a 300×300 grid, add a cutoff at a few kernel widths (k-d tree) or bin and convolve with an FFT.
- **Vectorize across runs**: integrate all N runs at once as an (N, 6) state with a fixed-step RK4 in numpy, freezing each run at the ground (about 50–100×). Needs a step-size study, since there is no adaptive step control per run.
- **Compiled kernel** (C++/Rust/Julia) called from Python: only past ~10⁵–10⁶ runs per analysis, and once the model stops changing.

## Conventions

- Register tokens upstream in gnc-conventions for quantities currently in plain snake_case: `altitude`, `rho`, `beta`, `downrange`, `density_factor`, `burn_angle`, `burn_angle_oop`, `arglat_burn` (argument of latitude: `u` is taken by "unit vector"), `lat_*` / `lon_*`, `azimuth_impact`, `east` / `north`, `along_track` / `cross_track`; from step 3: `casualty_area`, `expected_casualties`, `p_casualty`, `p_impact`, population `count` / `density` / `people` / `rural_density`, `cell_size`, `distance`, `bearing`, `kernel_width`, `threshold`, `p_samples`, `lat_nominal` / `lon_nominal` / `azimuth_nominal`, `lat_ls` / `lon_ls` (Ls origin), `lat_ref` / `lon_ref`; from step 3b: `inclination` (the spec's orbital-element token is `i`), `fraction_landed`, `probability`, `weights`. From step 4: `mass`, `area`, `count`, `fragment_class`, `kinetic_energy`, `altitude_breakup`, `dvmag_breakup` (like `dvmag_burn`), `dv_breakup_N` (separation velocity in N), `run_casualties`, `casualty_area_per_flight`, `solver`.
