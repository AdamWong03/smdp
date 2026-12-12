# IMPLEMENTATION_AUDIT_V2

## Scope

This audit covers the optimized DSRT-C v2 `spectral_future` implementation
used by B, the shared module code used by C, and the rollout/diagnostics
plumbing. It checks the full model, not only the isolated spectral module.

## Test commands

```bash
python code/test_spectral_collective.py
python code/test_analysis_v2.py
python code/test_full_model_v2.py
```

All three pass. `test_full_model_v2.py` loads the trained B Water and Quartz
checkpoints and real cached graphs.

## Full-model checks

Float64 CPU, Water 6 Å and Quartz 4.5 Å, B checkpoints:

| check | transform | tolerance | result |
|---|---|---|---|
| translation | `q → q + c`, edges/shifts fixed | 1e-8 Å / 1e-8 Å/fs | pass |
| proper rotation | `q,cell,shifts,v → R(·)` | 1e-7 | pass |
| reflection | `diag(-1,1,1)` | 1e-7 | pass |
| atom permutation | node permutation + edge remap | 1e-8 | pass |
| batch vs single | `G=2` PyG batch | 1e-7 | pass |
| graph-major batch | `G=2` contiguous | 1e-7 | pass |
| interleaved batch | labels `0,1,0,1,...` | 1e-7 | pass (fallback) |
| eval cache repeat | same graph, clone | exact | pass |
| old optimized module vs new | full B model | 1e-8 | pass |
| collective gradients | full forward/backward | finite, nonzero | pass |
| nonorthogonal Quartz cell | rotation/reflection/batch | same as Water | pass |

The old/new full-model comparison uses the pre-optimization per-graph module
(`/tmp/spectral_collective_old.py`) with the same B state dict; the maximum
output difference is below `1e-8` in float64. No retraining is required for
the optimization.

## Mode enumeration

`_modes_for_cell_cpu(cell, 4)`, `5`, `6` were compared directly:

| cell | K at max_index 4/5/6 | identical |
|---|---:|---|
| Water 12.4172 Å cubic | 32 / 32 / 32 | yes |
| official Quartz nonorthogonal | 18 / 18 / 18 | yes |

`max_index=4` is sufficient for both production cells; no eligible mode is
missing. The selected cutoff remains exactly `2 × min(|k|)` with complete
± pairs.

## Graph-major guard

The batched fast path assumes PyG’s graph-major concatenation. A custom
interleaved batch would make the `reshape(G,n,...)` silently wrong. The module
has an opt-in `strict_batch_order` check:

```python
if self.strict_batch_order and not torch.equal(
        batch, torch.arange(G).repeat_interleave(n)):
    return None   # per-graph fallback
```

The full-model test enables it for the synthetic interleaved batch and
verifies the fallback. Production leaves it off because a per-step GPU
comparison adds a synchronization to the MD inner loop; PyG `DataLoader`
guarantees graph-major batches. Existing results are unaffected.

## Cache behavior

- Reciprocal modes are cached by rounded cell geometry and by cell stack.
- Eval rollout reuses the mode tensor while the cell tensor identity and
  `_version` are unchanged.
- Radial-filter outputs are cached only in eval; `train()` and
  `_load_from_state_dict()` clear them.
- The filter cache has an explicit invalidation test after a weight change.
- Repeated eval on the same graph is bitwise identical.

## Numerical consistency

- Module-level old/new output difference: `2.8e-17` (float64, equal-size
  batch) and `0.0` for the fallback path.
- Full-model old/new difference: `<1e-8` in displacements and velocities.
- Zero-initialized output projections still reproduce v1 exactly (max diff
  `0.0`).

## RNG/checkpoint plumbing

`run_dsrt_rollout.py` now supports:

- `--save-rng-at-step N --rng-output PATH` — saves CPU and CUDA RNG states
  after step N;
- `--load-rng PATH` — restores both before the rollout;
- `--diagnostics-log PATH --diagnostics-every N` — per-step T, kinetic
  energy, COM momentum and CSVR rescale factor;
- `--zero-linear-every N` — linear momentum removal, combinable with angular
  removal at the same frequency.

A replay from the same Water initial frame and seed diverged from the original
trajectory at frame 100 (`3.7e-4 Å` MIC) and frame 1000 (`5.9 Å`), so exact
event replay is not possible without a bitwise-deterministic execution path.
This is a reproducibility limitation, not a correctness failure. Future
branch runs should save the RNG state and use the same device/process when
bitwise replay is required.

## Residual limitations

- Full-model equivariance is tested by transforming positions, cell, shifts
  and velocities on an existing periodic graph; it does not rebuild the
  neighbour list from scratch after rotation. The graph builder itself is
  unchanged from v1.
- The propagator has no potential-energy head, so energy conservation cannot
  be tested.
- The interleaved-batch fallback is covered by a synthetic batch, not by a
  production dataloader (PyG always emits graph-major batches).

## Affected results

The graph-major guard, cache invalidation and RNG logging are non-invasive.
No trained checkpoint, A/B/C result, Water trajectory or Quartz trajectory
was invalidated. All previous numerical comparisons were rerun on the final
code.
