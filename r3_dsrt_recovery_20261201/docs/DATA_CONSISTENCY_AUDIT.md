# Data consistency audit

Date: 2026-12-01  
Scope: original 5 fs TRAIN transitions and the expanded TRAIN set.

## 1. Summary

A concrete label defect was found in the original cached transition files:

- `positions_midpoint_A` is exactly `0.5 * (positions_initial_A + positions_final_A)`.
- `velocities_midpoint_A_per_fs` is exactly `0.5 * (velocities_initial + velocities_final)`.
- This holds for TRAIN, VAL and TEST.
- The cached midpoint is therefore a linear interpolation, not the genuine
  reference state at 2.5 fs.

The new expanded transitions were constructed from raw `f+5` frames and have
genuine midpoint labels. The original cached graphs and new graphs therefore
use different midpoint conventions. This was not a tail-selection effect.

## 2. Source-chain checks

Original TRAIN metadata:

| check | result |
|---|---|
| n samples | 5,000 |
| trajectories | train_01, train_02, train_03 |
| counts | 1,667 / 1,667 / 1,666 |
| source frame range | 24–99,984 / 22–99,975 / 183–99,839 |
| stored time vs frame × 0.5 fs | max error `0.0` |
| atom identities/order | 192 atoms, O,H,H groups, consistent |
| species/masses/cell | exact in reconstruction |
| positions initial | equal to raw `positions_unwrapped_A[f]` |
| positions final | equal to raw `positions_unwrapped_A[f+10]` |
| displacement | equals raw `q[f+10]-q[f]`, max error `7.5e-9 Å` |
| graph edges/shifts/edge vectors | exact |

The raw files store 0.5 fs frames; the transition horizon is 10 frames = 5 fs,
and midpoint is 5 frames = 2.5 fs. Neither construction path shifts the COM
of the stored positions; both use the same cell/masses and rely on the model's
conservation layer for momentum handling.

## 3. Original reconstructed graphs

Stratified 60-sample reconstruction (10 low-speed + 10 high-speed frames per
TRAIN trajectory) using the new data-generation implementation:

| field | max absolute difference |
|---|---:|
| `pos` | 0.0 |
| `velocities` | 0.0 |
| `displacements` | 7.45e-9 Å |
| `update_velocities` | 0.0 |
| `mid_displacements` | **0.09885 Å** |
| `mid_update_velocities` | **0.05931 Å/fs** |
| edges/shifts/edge vectors | 0.0 |
| cell / species / masses | 0.0 |

The only discrepancy is the midpoint state.

## 4. Direct midpoint check

For the same 60 original samples:

| check | max error |
|---|---:|
| cached midpoint position vs `0.5*(q0+qh)` | `< 5e-7 Å` |
| cached midpoint velocity vs `0.5*(v0+vh)` | `< 2e-9 Å/fs` |
| cached midpoint position vs raw `q[f+5]` | `0.1103 Å` |
| cached midpoint velocity vs raw `v[f+5]` | `0.0770 Å/fs` |

Genuine-vs-cached midpoint reconstruction over all original TRAIN:

| quantity | max | RMSE |
|---|---:|---:|
| position | `0.1103 Å` | `0.01338 Å` |
| velocity | `0.0770 Å/fs` | `0.00835 Å/fs` |

The midpoint displacement RMS used by the original loss is `0.02804 Å`, so the
position discrepancy is about half an RMS unit. The midpoint velocity RMS is
`0.00988 Å/fs`, so the velocity discrepancy is about 0.85 RMS units.

## 5. Expanded data reconstruction

For 60 extra samples (10 ordinary + 10 tail per trajectory), reconstruction
from raw frames matched the cached extra graphs exactly in every field:

```text
pos, velocities, displacements, update_velocities,
mid_displacements, mid_update_velocities, edge_index, shifts,
edge_vectors, cell, species, masses: 0.0
```

The expanded set is internally consistent and uses genuine raw midpoints.

## 6. Interpretation

The original DSRT checkpoints were trained and validated on interpolated
midpoints. The expanded protocol introduced genuine raw midpoints without
correcting the original TRAIN/VAL/TEST caches. The shared static/dynamic
degradation is explained by this convention mismatch and is not evidence that
tail selection itself is harmful.

Corrected datasets were built for the recovery experiment:

```text
data/train_genuine_mid.pt
data/val_genuine_mid.pt
audit/genuine_midpoint_rebuild.json
```

These preserve the original source frames and replace only the midpoint
labels with the genuine raw `f+5` states.
