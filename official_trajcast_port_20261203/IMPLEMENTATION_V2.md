# IMPLEMENTATION_V2

## Files

- `code/h1h2/spectral_collective.py` — periodic spectral module and cached
  reciprocal modes.
- `code/h1h2/relational_transition.py` — optional collective integration.
- `code/h1h2/train_relational.py` — `--init-checkpoint` support.
- `code/h1h2/test_spectral_collective.py` — module invariance/gradient tests.
- `code/test_full_model_v2.py` — full-model equivariance/batch/cache tests.
- `code/diagnose_water_val600.py`, `code/screen_control_fast.py`,
  `code/analyze_transition_outputs.py` — Round-3 diagnostics.
- `code/spectral_collective.py` — published copy for the experiment snapshot.
- Configs:
  - `configs/dsrt_c_v2_water_A_50k.json` (off)
  - `configs/dsrt_c_v2_water_B_50k.json` (spectral_future)
  - `configs/dsrt_c_v2_quartz_A_50k.json` (off)
  - `configs/dsrt_c_v2_quartz_B_50k.json` (spectral_future)
  - `configs/dsrt_c_v2_water_C_50k.json` (spectral_current)
  - `configs/dsrt_c_v2_quartz_C_50k.json` (spectral_current)
- `code/benchmark_spectral_v2.py` — matched off/future/current timing.
- Runs under `runs/dsrt_c_v2_*_50k/`.

## Integration

`RelationalConfig` gains:

```python
collective_context: str = "off"       # off | spectral_future | spectral_current
collective_scalar_channels: int = 16
collective_vector_channels: int = 8
```

`RelationalTransition.__init__` instantiates `SpectralCollective` only when the
mode is not `off`. The module is called once after the proposal head:

```python
ds, dv = self.collective(s, v, q + dq0, v0, q, vel, masses, batch, cell)
s = s + ds
v = v + dv
```

The final scalar/vector output projections are zero-initialized, so v1
checkpoints loaded with `strict=False` reproduce v1 outputs exactly at step 0.
The checkpoint state dict remains namespaced under `collective.*`.

## Cell layout

AtomicGraph stores a batched cell as `[3G,3]`, not `[G,3,3]`. The module
reshapes `[3G,3] → [G,3,3]`; a single `[3,3]` cell is broadcast. Nonorthogonal
cells use `B=2πA^{-T}`.

## Initialization

`train_relational.py --init-checkpoint PATH` loads `payload["model"]` with
`strict=False`. Missing keys are allowed only under `collective.`; unexpected
keys or missing backbone keys raise an error. The missing collective output
projections remain zero.

## Backward compatibility

- Old configs omit `collective_context`; dataclass defaults to `off`.
- Old checkpoints load with `strict=True` when the model is `off`.
- Collective checkpoints load with `strict=True` when the same mode is
  configured.
- No trajectory format or rollout-engine change is required.

## Batched aggregation

The forward path has two mathematically identical routes:

1. **Batched fast path** — when every graph in a PyG batch has the same atom
   count (the normal Water/Quartz case), all Fourier phases, coefficients,
   radial filters and reconstructions are evaluated as `[G,n,K]` /
   `[G,K,C]` tensor contractions. This removes the per-graph Python loop and
   reduces kernel launches by roughly `G`.
2. **Per-graph fallback** — unequal atom counts, cells whose mode counts
   differ, or an interleaved batch when `strict_batch_order=True`, use the
   original per-graph loop. Production leaves `strict_batch_order=False` to
   avoid a per-step GPU synchronization; PyG collation is graph-major by
   contract.

The fast path concatenates scalar and vector feature channels, forms a single
real `[cos, sin]` basis, and computes the coefficients and reconstruction with
two contractions. The vector layout is channels-first `[N,Dv,3]`, matching
`RelationalTransition`. The model still consumes only the real sine/cosine
basis; no complex arithmetic is used.

## Caching

- Reciprocal modes are cached per rounded cell geometry and per cell stack.
- In eval/rollout, the module retains the current cell tensor by identity and
  reuses its mode tensor until the cell version changes. This removes the
  per-step host round-trip in fixed-cell NVT.
- Radial-filter outputs are cached only in eval mode; training always
  recomputes them.
- `_load_from_state_dict` clears both caches.

The optimized batched path matches the per-graph implementation to
`2.8e-17` (float64) on identical random inputs. Zero-initialized projections
still give exactly zero residual, preserving exact v1 recovery.

## Known implementation note

The first uncached mode generator performed ~700 GPU synchronizations per
forward and was unusably slow. The mode set is now generated with one
vectorized candidate evaluation, cached per cell, and reused by the batched
path. Measured overhead before/after is reported in `EFFICIENCY_V2.md`.
