"""Reentry Monte Carlo and Part 450-style casualty risk.

Modules, in the order the analysis builds up:
  reentry, reentry_kernel   one flight over a rotating Earth (compiled RK45)
  targeting                 aiming the nominal impact
  monte_carlo               dispersions and batches
  risk, population, geo     casualty risk, population grids, geometry
  failure_modes             deorbit-burn failure modes and total flight risk
  debris, breakup           breakup into fragments and debris risk

Names follow gnc-conventions v1.1 (docs/gnc-conventions/CONVENTIONS.md).
"""
