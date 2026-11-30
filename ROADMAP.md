# Future expansion

Ideas collected while building steps 1 and 2. Rough priority within each section, top first.

## Model fidelity

| # | Upgrade | What it adds | Needed for |
|---|---|---|---|
| 1 | 3D state | Crossrange motion, out-of-plane burn errors | Real 2D footprints (ellipses) |
| 2 | Earth rotation | Atmosphere co-rotates, so drag uses `v − ω×r`; impacts as latitude/longitude; burn timing error starts to matter | Placing the footprint on a map |
| 3 | Standard atmosphere (US76, then NRLMSISE) | Realistic density profile; altitude-dependent density dispersions instead of one `density_factor` | Credible dispersions |
| 4 | Winds | Lower-atmosphere wind profiles | Light debris drift; Part 450 wind requirements |
| 5 | J2 gravity and oblate Earth | Orbit precession, WGS-84 ground surface | Precise impact points |
| 6 | Mach-dependent C_D | β varies through the flight | Accuracy in the dense atmosphere |
| 7 | Lift / bank angle | Guided capsules and lifting bodies | Non-ballistic vehicles |
| 8 | Finite burn | Burn duration, thrust and pointing over time | Realistic deorbit burn errors |
| 9 | Breakup and fragments | Debris list, each fragment with its own β | §450.121 debris analysis |
| 10 | Population and casualty model | Casualty areas, population grid, E_c | §450.135 debris risk analysis (step 3) |

## Monte Carlo method

- **Correlated inputs**: e.g. a low-thrust engine that burns longer.
- **`Dispersions` dataclass** instead of module constants, once step 3 needs several vehicle configurations.
- **Convergence-based stopping**: run until a chosen statistic settles instead of a fixed N.
- **Smarter sampling**: Latin hypercube sampling, then importance sampling of the tails. Tail percentiles and Part 450 probabilities (1×10⁻⁴ and below) need far fewer runs this way than with brute force.

## Performance

- **Run batches in parallel** across CPU cores with a process pool (8 logical cores here: about 5–7×, so a 1,000-run batch from ~20 s to ~3–4 s). Give each run its own random stream with `np.random.SeedSequence(seed).spawn(n)` so a seed still reproduces a batch exactly and results don't depend on the number of cores. Changes the numbers produced by a given seed.
- **Analytic Kepler coast** to entry interface (~120 km) instead of integrating it. Small gain; the coast is a small share of solver steps.
- **Numba or a hand-written integrator**: large effort, only if the above isn't enough.

## Conventions

- Register tokens upstream in gnc-conventions for quantities currently in plain snake_case: `altitude`, `rho`, `beta`, `downrange`, `density_factor`, `burn_angle`.
- Switch simulation time from `dt_burn` to `t_tt` once Earth rotation needs an epoch.
