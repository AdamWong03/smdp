# PHYSICS_REGRESSION_TESTS

Known-answer tests for the Round-6 evaluation code. Run:

```bash
python code/test_physics_regressions.py
```

Result: **9 tests, all passed** (`OK`).

| test | known answer | result |
|---|---|---|
| rigid translation changes neither RDF nor shape (non-orthogonal cell) | identical g(r) to 1e-12 | pass |
| rigid translation leaves Si structure factor invariant | identical S_Si to 1e-12 | pass |
| reciprocal vectors satisfy `g·a_j = 2π n_j` | integer dot products | pass |
| PBC wrapping leaves tetrahedral Kabsch angle unchanged | 23.0° | pass |
| adding a global velocity leaves internal KE/T unchanged | identical to 1e-14 | pass |
| known crystal distortion is detected | S_Si drops below 0.8× initial | pass |
| diffusion dimensions/units | random walk D = σ²/(2Δt), 6Dt fit | pass |
| internal MSD invariant under rigid translation | identical MSD | pass |
| orthogonal-cell RDF translation invariance | identical g(r) | pass |

The diffusion test uses a synthetic 3D Brownian walk with per-coordinate step
standard deviation `σ = 0.01 Å` and `Δt = 0.005 ps`, so the known answer is
`D = σ²/(2Δt) = 0.01 Å²/ps`; the fitted `MSD/(6t)` must match within 8%.

The crystal-distortion test applies Gaussian displacements of `σ = 0.45 Å` to
the official Quartz frame and verifies that `S_Si` falls by more than 20%.
