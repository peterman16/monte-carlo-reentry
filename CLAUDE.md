# Monte Carlo Sim

Learning project: a planar ballistic reentry simulation (`reentry.py`) and a Monte Carlo dispersion harness on top of it, working toward FAA 14 CFR Part 450 style risk analysis.

## GNC conventions

This repo follows gnc-conventions, vendored as a git submodule at `docs/gnc-conventions/`.

@docs/gnc-conventions/AGENTS_EXCERPT.md

For anything the rules above don't cover, read `docs/gnc-conventions/CONVENTIONS.md` before writing code. Do not invent frame, unit or quantity tokens; ask instead.

### Project-specific additions

- Vehicle nadir frame (`Rnad`): not used in this project.
- Additional registered frames: none. The planar model uses the x-y plane of `N`; 2-element `r_BN_N` / `v_BN_N` are the in-plane components.
- Library adapters live in: none yet (no rotation or time libraries are used).
- Magnitudes follow CONVENTIONS.md §15 open item 2: `rmag_BN`, `vmag_BN`, `dvmag_burn`.
- Quantities with no registered token use plain SI snake_case: `altitude`, `rho`, `beta`, `downrange`, `density_factor`, `burn_angle`. Candidates to register upstream.
- Simulation time is a duration since the deorbit burn, `dt_burn` (no epoch yet; switch to `t_tt` when Earth rotation needs one).
- Check names with: `python docs/gnc-conventions/lint/check_names.py .`
