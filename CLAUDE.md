# Monte Carlo Sim

Learning project: a 3D ballistic reentry simulation over a rotating Earth (`reentry.py`) and a Monte Carlo dispersion harness on top of it (`monte_carlo.py`), working toward FAA 14 CFR Part 450 style risk analysis. Future work is in `ROADMAP.md`.

The code is one package, `src/reentry_mc/`, installed editable with `pip install -e ".[dev,viz]"`; module names below are inside it, and imports are absolute (`from reentry_mc.reentry import simulate`). Tests are in `tests/`; `viz_plotly/` and `viz_cesium/` sit outside the package and import it. `data/` stays at the repo root, found from the source tree, so the package only works as an editable install.

## GNC conventions

This repo follows gnc-conventions, vendored as a git submodule at `docs/gnc-conventions/`.

@docs/gnc-conventions/AGENTS_EXCERPT.md

For anything the rules above don't cover, read `docs/gnc-conventions/CONVENTIONS.md` before writing code. Do not invent frame, unit or quantity tokens; ask instead.

### Project-specific additions

- Vehicle nadir frame (`Rnad`): not used in this project.
- Additional registered frames: none. The state is `r_BN_N` / `v_BN_N` in N (GCRF); the burn is defined in `H` (RIC); impact footprints use `Ls` (ENU at the nominal impact).
- `E` is the real ITRF: `C_EN` comes from astropy at the burn epoch, then E rotates about its own z axis during flight (pinned against astropy by an adapter test).
- Library adapters live in: `reentry_mc/adapters/` (`earth_orientation.py`: astropy time and frames). IERS data: astropy's bundled tables only, no downloads.
- Time: the boundary takes an astropy `Time` (`Params.epoch_burn`); the kernel uses `t_tt`. `dt_*` names are durations.
- Magnitudes follow CONVENTIONS.md §15 open item 2: `rmag_BN`, `vmag_BN`, `dvmag_burn`.
- Quantities with no registered token use plain SI snake_case (list in `ROADMAP.md`, Conventions). Candidates to register upstream.
- Check names with: `python docs/gnc-conventions/lint/check_names.py .`
- Retarget the nominal impact with: `reentry-target --lat <deg> --lon <deg>`
- Step 3 risk lives in `risk.py` (E_c, P_c, containment region), `population.py` (population grids) and `geo.py` (`R_EARTH`, Ls offsets, great-circle distance, coastlines). Ls is only ever centered on the nominal impact; distances from other points use `great_circle_distance`. The GPW v4.11 2020 15′ population count (ESRI ASCII) and the Natural Earth coastlines are committed in `data/`, with sources and citation in `data/README.md`. Other GPW grids need an Earthdata account to download.
- Step 3b failure modes live in `failure_modes.py` (command: `reentry-failures [--target LAT LON] [--n N]`). Failure probabilities there are illustrative, not reliability data.
- Step 4 breakup lives in `debris.py` (fragment catalog, breakup dispersions, flying fragments with `reentry.fly_from`) and `breakup.py` (command: `reentry-breakup [--target LAT LON] [--n N] [--sweep-n N] [--times K]`). The catalog, vehicle mass and separation speeds are illustrative. Debris E_c treats runs, not fragments, as the samples.
- The flight runs in `reentry_kernel.py`, a Numba port of scipy's RK45 for this model (`Params.solver = "numba"`; any solve_ivp method name selects scipy instead). A change to the equations of motion must go in both `reentry.f` and `reentry_kernel.f_kernel`; `tests/test_reentry.py` checks that the kernel matches scipy. Kernel densities are evaluated with `risk.kde_density`, not `kde(points)`.
- `run_batch` gives each run its own stream from `SeedSequence(seed).spawn(n)`; `monte_carlo.map_runs` does the same for any per-run function (debris batches use it). Batches are serial by default (`DEFAULT_WORKERS = 1`: workers take ~10 s to start). With `workers > 1` samplers must be picklable (module-level functions or `functools.partial`). Scripts that call `main()` of either harness need an `if __name__ == "__main__":` guard (Windows spawns worker processes).
- `failure_modes.total_expected_casualties` is the user's own code: don't change it unless asked.
