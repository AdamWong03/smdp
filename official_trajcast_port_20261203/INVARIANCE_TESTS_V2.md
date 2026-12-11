# INVARIANCE_TESTS_V2

## Test commands

```bash
python code/test_spectral_collective.py
python code/test_analysis_v2.py
```

## Module-level tests

All tests use float64 on CPU. The module is tested independently of the local
backbone so numerical tolerances are meaningful.

| test | tolerance | result |
|---|---|---|
| zero-init residual | 1e-12 | pass (exact zeros) |
| output shapes | exact | pass |
| global translation invariance | 1e-9 | pass |
| rotation equivariance (scalar invariant, vector rotates) | 1e-7 | pass |
| reflection equivariance | 1e-7 | pass |
| periodic image invariance (single atom + lattice vector) | 1e-8 | pass |
| atom permutation equivariance | 1e-8 | pass |
| graph-batch isolation | 1e-7 | pass |
| nonorthogonal reciprocal modes, ± pairs, cutoff | 1e-8 | pass |
| batched fast path vs per-graph fallback | 1e-12 | pass |
| smooth periodic-boundary crossing | 1e-8 | pass |
| Galilean / uniform velocity shift | 1e-9 | pass |
| eval mode-cache repeatability | exact | pass |
| flat `[3G,3]` cell layout | 1e-8 | pass |
| finite gradients through positions, velocities, features | finite | pass |

The reciprocal-mode sets are 32 for the 12.4172 Å cubic Water cell and 18 for
the official Quartz cell. The selected maximum magnitude is exactly twice the
minimum nonzero magnitude.

## Integrated propagator tests

Frozen Water v1 checkpoint loaded into `spectral_future` and
`spectral_current` with missing collective keys:

- `displacements` max difference vs v1: **0.0**
- `velocities` max difference vs v1: **0.0**
- missing keys: 18, all under `collective.`

Integrated translation invariance (random nonzero collective weights):

- displacement max difference: `2.98e-8 Å`
- velocity max difference: `7.45e-9 Å/fs`

Integrated gradient check:

- proposal head: 5 gradient tensors, finite, max `1.08`
- correction head: 5 tensors, finite, max `0.80`
- collective module: 18 tensors, finite, max `0.09`

## Checkpoint compatibility

- v1 config + v1 checkpoint + `collective_context=off`: strict load.
- v1 config + v1 checkpoint + `spectral_future`: missing only collective keys,
  zero-init residuals, exact v1 output.
- Trained A/B/C checkpoints + their configured mode: strict load verified.
- The optimized batched implementation loads all existing A/B checkpoints and
  reproduces the per-graph implementation to float64 round-off; no retraining
  is required for the optimization.
- `A` (off) checkpoints load into the same class; their configs omit collective
  keys and preserve v1 behavior.

## Not yet covered

- Integrated rotation/reflection through the full graph builder is not yet
  tested; the module-level tests cover the new spectral path and the existing
  backbone is unchanged. A full-graph rotation test requires rebuilding
  periodic edges and is deferred.
- The smooth-boundary check is module-level; the full rollout uses the same
  sine/cosine phases and was separately checked at the 1 ns/15 ns trajectory
  level for lattice continuity.
