# PHYSICS_REGRESSION_TESTS

Known-answer tests for the Round-6/7 evaluation code. Run:

```bash
python code/test_physics_regressions.py
```

Result: **13 tests, all passed** (`OK`).

Core physics (9):

| test | known answer |
|---|---|
| rigid translation changes neither RDF nor shape (non-orthogonal cell) | identical g(r) |
| rigid translation leaves Si structure factor invariant | identical S_Si |
| reciprocal vectors satisfy `g·a_j = 2π n_j` | integer dot products |
| PBC wrapping leaves tetrahedral Kabsch angle unchanged | 23.0° |
| global velocity leaves internal temperature unchanged | identical KE |
| known crystal distortion is detected | S_Si drops >20% |
| diffusion dimensions/units | D = σ²/(2Δt), 6Dt fit |
| internal MSD invariant under rigid translation | identical MSD |
| orthogonal-cell RDF translation invariance | identical g(r) |

Energy/unit regressions (4):

| test | known answer |
|---|---|
| kcal/mol ↔ eV | 1/23.060548 = 0.0433641 |
| LAMMPS Water KE vs Python `0.5 Σ m v²` | agrees within 2% |
| equipartition at 300 K | target KE in `5–8 eV` for 192/162 atoms |
| subsampled drift rate | invariant for stride 2/5/10 |

Water LAMMPS `real` PE/KE is in kcal/mol and is converted by
`1/23.060548`; Quartz `metal` eV is not converted.
