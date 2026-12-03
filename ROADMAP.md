# Future expansion

Ideas collected while building the project. Rough priority within each section, top first.

## Done

- **3D state** (`REENTRY_X`: 6 elements in N) and **Earth rotation** (co-rotating atmosphere; real GCRF→ITRF orientation from astropy at the burn epoch; impacts as latitude/longitude; burn timing dispersion). Nominal impact targeted at Point Nemo with `tools/target_impact.py`.

## Step 3: footprint to Part 450 risk (tabled 2026-12-02)

Decisions already made, to pick up from:

- One intact vehicle reaching the ground (fragments later, item 9 below).
- Synthetic population profile first; real population grids need lat/lon impacts, which now exist.
- E_c computed two ways as a cross-check: the Monte Carlo average of (population density at impact) × casualty area, and a gridded P(impact in cell) × density × A_c (which also gives the top-ten population centers §450.135(c) asks for).
- Casualty area A_c = (√A_vehicle + √A_person)², A_person = 0.36 m², A_vehicle = 5 m², as named constants; everyone unsheltered for now.
- Outputs: collective E_c against 1×10⁻⁴ (§450.101(b)(1)(i)) and the 97% containment region (§450.101(f)). Failure modes with conditional E_c (§450.101(c), §450.135(b)) as step 3b.
- Individual risk (1×10⁻⁶ per reentry, §450.101(b)(2)) was waiting on 3D, which is now done.
- **Coastlines on the footprint and ground-track plots** (definitely part of step 3).
- **Empirical containment region**: the normal-approximation 97% ellipse holds only ~95% of the actual impacts, because the footprint is a thin curved arc rather than a normal blob. Step 3 should report the region from the samples themselves.

## Model fidelity

| # | Upgrade | What it adds | Needed for |
|---|---|---|---|
| 3 | Standard atmosphere (US76, then NRLMSISE) | Realistic density profile; altitude-dependent density dispersions instead of one `density_factor` | Credible dispersions |
| 4 | Winds | Lower-atmosphere wind profiles | Light debris drift; Part 450 wind requirements |
| 5 | J2 gravity and oblate Earth | Orbit precession, WGS-84 ground surface, geodetic latitude | Precise impact points |
| 6 | Mach-dependent C_D | β varies through the flight | Accuracy in the dense atmosphere |
| 7 | Lift / bank angle | Guided capsules and lifting bodies | Non-ballistic vehicles |
| 8 | Finite burn | Burn duration, thrust and pointing over time | Realistic deorbit burn errors |
| 9 | Breakup and fragments | Debris list, each fragment with its own β | §450.121 debris analysis |
| 10 | Population and casualty model | Casualty areas, population grid, E_c | §450.135 debris risk analysis (step 3) |
| 11 | Burn direction as a quaternion | Attitude `q_BN` (or `q_BH`) for the burn instead of two angles in H | Real attitude dispersions; finite burns |

## Monte Carlo method

- **Correlated inputs**: e.g. a low-thrust engine that burns longer.
- **`Dispersions` dataclass** instead of module constants, once step 3 needs several vehicle configurations.
- **Convergence-based stopping**: run until a chosen statistic settles instead of a fixed N.
- **Smarter sampling**: Latin hypercube sampling, then importance sampling of the tails. Tail percentiles and Part 450 probabilities (1×10⁻⁴ and below) need far fewer runs this way than with brute force.

## Performance

- **Run batches in parallel** across CPU cores with a process pool (8 logical cores here: about 5–7×, so a 1,000-run batch from ~23 s to ~4 s). Give each run its own random stream with `np.random.SeedSequence(seed).spawn(n)` so a seed still reproduces a batch exactly and results don't depend on the number of cores. Changes the numbers produced by a given seed.
- **Analytic Kepler coast** to entry interface (~120 km) instead of integrating it. Small gain; the coast is a small share of solver steps.
- **Numba or a hand-written integrator**: large effort, only if the above isn't enough.

## Conventions

- Register tokens upstream in gnc-conventions for quantities currently in plain snake_case: `altitude`, `rho`, `beta`, `downrange`, `density_factor`, `burn_angle`, `burn_angle_oop`, `arglat_burn` (argument of latitude: `u` is taken by "unit vector"), `lat_*` / `lon_*`, `azimuth_impact`, `east` / `north`, `along_track` / `cross_track`.
