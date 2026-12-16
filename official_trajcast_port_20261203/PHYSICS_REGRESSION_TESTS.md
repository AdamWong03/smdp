# PHYSICS_REGRESSION_TESTS

Known-answer tests for the Round-6/7 evaluation code. Run:

```bash
python code/test_physics_regressions.py
```

Result: **17 tests, all passed** (`OK`).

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

Reference-MD regressions (3):

| test | known answer |
|---|---|
| orthogonal and nonorthogonal dump roundtrip | true cell recovered to `1e-7 Å` |
| restricted-triclinic bounds inversion | non-zero tilt bounds map back to input cell |
| `extra_dof`/time/thermo/VDOS | dof = `3N−extra_dof`, step time axis, production block split, true VDOS sampling |

Energy/unit regressions (4):

| test | known answer |
|---|---|
| kcal/mol ↔ eV | 1/23.060548 = 0.0433641 |
| LAMMPS Water KE vs Python `0.5 Σ m v²` | agrees within 2% |
| equipartition at 300 K | target KE in `5–8 eV` for 192/162 atoms |
| subsampled drift rate | invariant for stride 2/5/10 |
| LAMMPS dump roundtrip (orthogonal + triclinic) | cell, positions, types recovered |
| restricted-triclinic bounds inversion | true cell recovered from bounds with tilts |
| Reference `extra_dof`, time axis, thermo split, VDOS dt | `T ∝ 1/dof`; step/dump time axis; last block = production; Nyquist uses true frame dt |

Water LAMMPS `real` PE/KE is in kcal/mol and is converted by
`1/23.060548`; Quartz `metal` eV is not converted.

Round-9 additions (17 total):

- `code/test_supercell_labels.py` (2/2): continuous Reference MD raw-frame
  labels equal generated pair labels; `AtomicGraphDataset` preserves the
  absolute-velocity contract; model velocity output matches absolute target
  better than velocity increment.
- `code/test_physics_regressions.py` (17/17): adds supercell Quartz MSD
  multi-boundary PBC continuity test (`unwrap_trajectory` + `msd_3d`).
- `code/test_spectral_fixed_physical.py` (7/7): training-cell equivalence,
  primitive→supercell mode mapping/odd-mode cancellation, exact tiling
  residual equality, full-model tiling consistency, symmetry/batch/cache
  tests.
