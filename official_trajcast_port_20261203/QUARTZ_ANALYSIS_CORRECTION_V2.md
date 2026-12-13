# QUARTZ_ANALYSIS_CORRECTION_V2

Status: correction issued during Round 5 (2026-12-13). Supersedes the
Quartz rotation/structure-factor/MSD interpretation in
`QUARTZ_RESULTS_V2.md` and `QUARTZ_ABC_ABLATION_V2.md` where noted.

## 1. Reciprocal-vector bug in the structure factor

The old `code/analyze_quartz_instability.py` built reciprocal vectors as

```python
rec = 2*np.pi*np.linalg.inv(cell).T
g = rec @ n
```

For a row-vector cell this gives `g = 2*pi*inv(cell)^T n`, which does not
satisfy `g . a_j = 2*pi*n_j` unless the cell is orthogonal. The Quartz cell is
hexagonal (`b` has an `x` component), so several components were not reciprocal
lattice vectors. The resulting “structure factor” was not translation
invariant: it changed when the whole configuration drifted, even though a real
Bragg peak cannot.

Correct construction:

```python
rec = 2*np.pi*np.linalg.inv(cell)
g = rec @ n          # columns of inv(cell)
```

Checked numerically: for all tested `n`, `g . a_j / 2pi` is an integer.

The old reflection set `(1,0,0), (0,1,0), (0,0,1), ...` is also systematically
absent or weak for quartz. The corrected audit uses the strong allowed
reflections `(0,2,0), (0,2,3), (3,0,0), (3,0,3), (3,2,0), (3,2,3)` and
normalizes `S = |sum exp(i g.r)|^2 / N^2` per reflection, averaged. For the
official Quartz VAL frame at 0 ps this gives `S_Si = 0.276`. A stable 1 ns
trajectory keeps `S_Si = 0.269–0.276`; the old numbers around `1.0` were not a
Bragg order parameter.

## 2. Tetrahedral rotation corrupted by COM drift

The old code computed the Kabsch vectors as raw wrapped positions:

```python
b = q[n0] - q[i]
```

When the whole configuration acquires a total linear momentum, wrapped
positions are translated by different lattice images and the vectors become
effectively random. The reported rotation then approaches 90–115° even though
the local tetrahedra are intact.

Corrected audit applies the minimum-image convention to both reference and
current tetrahedral vectors. With this fix, the same trajectory gives
physically meaningful librational angles.

## 3. Total linear momentum drift

The corrected audit adds the mass-weighted COM velocity. Two regimes exist:

| run | COM velocity at 1 ns | internal structure |
|---|---:|---|
| original Quartz B VAL0 | `~4e-4 Å/fs` | stable |
| independent-seed Quartz B VAL0 | `~4e-3 Å/fs` | stable after COM subtraction |

A rigid COM drift does not by itself destroy the crystal, but it invalidates
raw absolute-position MSD, the old rotation metric and any structure factor
computed with non-reciprocal vectors. It is a genuine momentum-conservation
defect of the integrated model and must be reported separately from structural
stability.

## 4. What this changes

- The previous Quartz A “collapse at 0.2–0.5 ns”, read from 95–117° rotations
  and `S` dropping to 0.5–0.8, is not supported by the corrected metrics. On
  the combined A VAL150 trajectory the corrected rotation is `6–7°`,
  `S_Si = 0.270–0.274` and the COM-subtracted internal MSD is `0.135 Å²` over
  1 ns. A is less accurate than B on RDF, but the claimed structural collapse
  was an analysis artifact.
- The B/C 15 ns comparison based on raw MSD and rotation must be re-evaluated
  with COM-subtracted MSD. Until the corrected reruns land, the Round-3/4
  “A 3/8, B 8/8, C 8/8” table is marked **superseded, pending corrected
  rerun**.
- The endpoint and RDF results are unaffected: they do not use the reciprocal
  vectors, and RDF uses MIC distances.

## 5. Corrected audit script

`code/analyze_quartz_stability_v2.py` computes:

- COM-subtracted internal MSD and internal diffusion slope;
- MIC tetrahedral rotation, neighbor persistence and intact fraction;
- `S_Si` on the strong allowed reflections with the correct reciprocal vectors;
- COM velocity mean/max/end.

All Round-5 Quartz stability statements use this script.
