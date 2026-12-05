# Official TrajCast Water 5 fs port — results

Status: complete for the 4.5 Å mass-weighted baseline. A later 6.0 Å
unweighted development run is reported in `DEVELOPMENT_6A.md`; it is the new
best DSRT variant and supersedes the 4.5 Å endpoint/NVE conclusions, while the
published checkpoint remains the external baseline.

## 1. Official checkpoint positive control

### Endpoint, 1,000 official TEST frames

| model | cutoff | disp MAE (Å) | disp RMSE (Å) | vel MAE (Å/fs) | vel RMSE (Å/fs) |
|---|---:|---:|---:|---:|---:|
| published TrajCast | 6 Å | `6.9868e-5` | `1.0033e-4` | `3.4564e-5` | `5.0445e-5` |
| published seed-3 row | 6 Å | `6.99e-5` | `1.00332e-4` | `3.46e-5` | `5.04e-5` |

Per-species (full 1,000 frames): H `9.295e-5 Å / 4.677e-5 Å/fs` MAE;
O `2.370e-5 Å / 1.015e-5 Å/fs` MAE.

### 10 ps NVT (official Forecast, 300 K, Tdamp 50 fs, 6 DOF removed)

| quantity | published checkpoint | official TEST ensemble |
|---|---:|---:|
| production temperature (K) | `300.88 ± 17.09` | `299.1 ± 15.1` |
| translation KE (eV) | 2.480 | 2.463 |
| rotation KE (eV) | 2.437 | 2.478 |
| internal KE (eV) | 2.472 | 2.398 |
| O–H bond (Å) | 1.0343 | 1.0340 |
| H–O–H angle (deg) | 109.15 | 109.15 |
| O–O RDF RMSE (1.2–8 Å) | 0.0397 | — |
| O–H RDF RMSE | 0.0201 | — |
| H–H RDF RMSE | 0.0246 | — |

The theoretical canonical temperature fluctuation is 17.8 K, so the
thermostatted rollout is statistically consistent with the target ensemble.

### 10 ps NVE

The published checkpoint heats: mean 326.7 ± 22.8 K over 10 ps, last-2-ps mean
≈353 K. The kinetic partition and RDF are correspondingly broadened. This is a
property of the published model/initial state, not of the port. Numerical
completion of NVE is therefore not used as a physical-accuracy claim.

## 2. Data provenance

Official splits are temperature-matched near 300 K (298.1/301.5/299.1 K);
the historical self-generated SPC/Fw splits are not (TRAIN replicas
296.8/292.1/287.3 K, VAL 278.4 K, TEST 277.4 K). Official and self-generated
H–O–H angle distributions also differ (~109.1° vs ~107.6–107.8°). Details in
`OFFICIAL_DATA_PROVENANCE.md` and `results/data_provenance_audit.json`.

The historical native TrajCast run (`experiments/water6_reference_20261113/trajcast_native`)
used a self-generated official-format cache, not the official splits. It was
stopped by research decision at epoch 149 / 373,500 updates; its best epoch 145
had self-data position RMSE `1.4399e-4 Å` and velocity RMSE `6.3259e-5 Å/fs`.
It was not converged and cannot serve as an official-data baseline. The
published checkpoint is the external baseline in this report.

The official dataset contains only 5 fs endpoint pairs; it does not contain
genuine 2.5 fs intermediate states. The secondary genuine-midpoint DSRT
candidate is therefore deferred.

## 3. Lightweight DSRT endpoint

Run: 400 epochs / 250,000-update cosine schedule, batch 8, FP32,
2,357,616 parameters, 4.5 Å graph. Selected epoch 395 (246,875 updates) by
official VAL endpoint loss. Actual training time 54,725 s = **15.2 GPU hours**.

Frozen official TEST result (1,000 frames):

| model | cutoff | disp MAE (Å) | disp RMSE (Å) | vel MAE (Å/fs) | vel RMSE (Å/fs) |
|---|---:|---:|---:|---:|---:|
| published TrajCast | 6 Å | `6.9868e-5` | `1.0033e-4` | `3.4564e-5` | `5.0445e-5` |
| Lightweight DSRT | 4.5 Å | `4.7406e-4` | `7.0348e-4` | `1.6923e-4` | `2.5066e-4` |
| DSRT / published | — | 6.78× | 7.01× | 4.90× | 4.97× |

The proposal-only endpoint is worse than the final endpoint (normalized
proposal position MSE `8.78e-4` vs final `1.49e-4`), so the refinement blocks
are contributing. The remaining ~5–7× gap is not attributed to a single cause by this run;
the H/O imbalance points to the mass-weighted objective as one contributor.

Per-species TEST error (full 1,000 frames):

| species | published pos MAE | DSRT pos MAE | published pos RMSE | DSRT pos RMSE | published vel MAE | DSRT vel MAE | published vel RMSE | DSRT vel RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H | `9.295e-5` | `6.631e-4` | `1.209e-4` | `8.572e-4` | `4.677e-5` | `2.364e-4` | `6.108e-5` | `3.054e-4` |
| O | `2.370e-5` | `9.591e-5` | `3.113e-5` | `1.223e-4` | `1.015e-5` | `3.483e-5` | `1.314e-5` | `4.445e-5` |

The error is H-dominated: DSRT O RMSE is ~3.9× worse than published O, while
H is ~7.1× worse. The mass-weighted objective is a likely contributor, but
this run does not isolate it.

Training history: `runs/dsrt_official_water_5fs/history.jsonl`.

## 4. Lightweight DSRT physical behaviour

Both models use the official Forecast engine, the same initial official test
frame, 5 fs steps, 300 K target, `Tdamp=50 fs`, 6 removed DOF and the same
angular-momentum removal.

### 10 ps NVT (seed 42)

| quantity | published | DSRT | official TEST ensemble |
|---|---:|---:|---:|
| production T (K) | 300.88 ± 17.09 | 302.89 ± 17.75 | 299.1 ± 15.1 |
| translation KE (eV) | 2.480 | 2.575 | 2.463 |
| rotation KE (eV) | 2.437 | 2.444 | 2.478 |
| internal KE (eV) | 2.472 | 2.419 | 2.398 |
| O–O RDF RMSE | 0.0397 | **0.0266** | — |
| O–H RDF RMSE | 0.0201 | **0.0177** | — |
| H–H RDF RMSE | 0.0246 | **0.0166** | — |
| O–H bond (Å) | 1.0343 | 1.0341 | 1.0340 |
| H–O–H angle (deg) | 109.15 | 109.06 | 109.15 |
| 10 ps MSD fit D (Å²/ps) | 0.146 | 0.233 | — |
| VACF integral 0–1 ps (fs) | 1.03 | 1.19 | 0.76 (self SPC/Fw 277 K) |

The DSRT NVT trajectory is thermostatted correctly and its RDF is, in this
single 10 ps screen, closer to the official snapshot ensemble than the
published checkpoint's NVT RDF. The diffusion fit has a large intercept
(`0.79 Å²`) and is only a screen.

### Second matched NVT seed (seed 43)

Both models used the same initial frame, thermostat parameters, DOF and random
seed, so the CSVR noise sequence is matched.

| quantity | published seed 43 | DSRT seed 43 |
|---|---:|---:|
| production T (K) | 303.16 ± 17.93 | 301.31 ± 16.37 |
| translation/rotation/internal KE (eV) | 2.592 / 2.523 / 2.330 | 2.509 / 2.381 / 2.510 |
| O–O RDF RMSE | 0.0530 | 0.0338 |
| O–H RDF RMSE | 0.0318 | 0.0232 |
| H–H RDF RMSE | 0.0260 | 0.0195 |
| 10 ps MSD fit D (Å²/ps) | 0.279 | 0.153 |

Two-seed mean RDF RMSE:

| pair | published | DSRT |
|---|---:|---:|
| O–O | 0.0464 | **0.0302** |
| O–H | 0.0260 | **0.0205** |
| H–H | 0.0253 | **0.0181** |

The NVT structural advantage of DSRT over the published checkpoint is
consistent across the two matched seeds. It is a 10 ps, 192-atom screen, not a
converged ensemble comparison. Kinetic partition is slightly closer to the
reference for the published model (especially rotation/internal), so the
structural result does not establish overall physical superiority.

### 10 ps NVE (seed 42)

| quantity | published | DSRT |
|---|---:|---:|
| temperature trend | heats: 302.8 → last-2-ps ≈353 K | **cools: 302.8 → last-2-ps ≈231 K** |
| 10 ps mean T (K) | 326.7 ± 22.8 | 253.9 ± 25.5 |
| translation/rotation/internal KE (eV) | 2.692 / 2.647 / 2.685 | 2.176 / 1.990 / 2.070 |
| VACF integral 0–1 ps (fs) | 1.48 | 0.85 |
| O–O RDF RMSE | 0.0474 | 0.0842 |
| O–H RDF RMSE | 0.0306 | 0.0558 |
| H–H RDF RMSE | 0.0269 | 0.0451 |

Both NVE rollouts are physically invalid, in opposite directions. The published
checkpoint heats; DSRT dissipates energy and over-structures the liquid. The
DSRT NVT result therefore cannot be read as energy-consistent dynamics: a
strong thermostat can mask a dissipative propagator.

### Multi-step reference accuracy is not computable on the official release

The official TEST frames are independent snapshots; there is no contiguous
reference trajectory behind them. A 2/4/8-step reference error would require
inventing intermediate/reference states, which was not done. The 10 ps NVT and
NVE autonomous screens above are therefore the official-data stability/physics
evaluation; they are not a multi-step reference-accuracy benchmark.

### VDOS (same AML estimator, self-generated SPC/Fw 277 K reference)

| rollout | H overlap | O overlap |
|---|---:|---:|
| published NVT | 0.620 | 0.923 |
| DSRT NVT | 0.619 | 0.930 |
| published NVE | 0.611 | 0.909 |
| DSRT NVE | 0.604 | 0.934 |

The spectral shape is essentially indistinguishable between the two models at
this resolution; VDOS does not rescue the endpoint gap, nor does it separate
the two NVE failures.

## 5. Matched inference timing

Model-only forward and neighbor-list rebuild on the same official test frame,
Blackwell GPU, native precisions (published FP64, DSRT FP32), 50 repeats after
warmup.

| quantity | published | DSRT | ratio |
|---|---:|---:|---:|
| parameters | 2,258,856 | 2,357,616 | 1.04× |
| cutoff (Å) | 6.0 | 4.5 | — |
| edges/frame | 17,236 | 7,268 | 0.42× |
| forward mean (s) | 0.2758 | 0.0360 | **7.7× faster** |
| forward steps/s | 3.63 | 27.8 | 7.7× |
| model-only ns/day at 5 fs | 1.57 | 12.01 | 7.7× |
| graph rebuild mean (s) | 0.2088 | 0.3029 | 0.69× |
| peak CUDA (MB) | 2,297 | 121 | 19× lower |

The model-only forward is ~7.7× faster for DSRT, but the full rollout is not:
the official Forecast/`torch_nl` neighbor-list rebuild costs ~0.21–0.30 s per
step for both systems. Observed 10 ps NVT rollouts ran at ~2.7–2.9 steps/s
(published) and ~2.9–3.2 steps/s (DSRT), i.e. only ~1.1× end-to-end. At 192
atoms, graph rebuilding dominates and hides most of the lightweight model's
forward advantage. The graph-rebuild measurement is noisy under shared GPU
load; the forward measurements are stable across 20 and 50 repeats.

## 6. Interpretation

- The official port is a valid positive control: the published checkpoint
  reproduces its published endpoint row exactly and produces a 300 K NVT
  ensemble with the correct fluctuation amplitude and water-like structure.
- DSRT is trainable on the official splits and completes the full 250k-update
  schedule, but its endpoint error is 5–7× worse than the published model,
  with H-dominated error.
- DSRT's 10 ps NVT structure is consistently closer to the official snapshot
  RDF than the published checkpoint's NVT structure across two matched seeds.
  Its kinetic partition is slightly worse (rotation/internal) and its VDOS is
  indistinguishable at this resolution.
- DSRT's 10 ps NVE cools strongly (to ~231 K by the end), while the published
  checkpoint heats (to ~353 K). Both NVE rollouts are physically invalid.
  A strong NVT thermostat masks DSRT's dissipative dynamics.
- Therefore the lightweight model is **not** validated as a competitive
  propagator on official Water 5 fs. The NVT structural result is a real but
  limited observation, not evidence of overall physical superiority.

## 7. What is established

- The official environment reproduces the published endpoint error to the
  published seed-3 row.
- The official Forecast+CSVR protocol produces a 300 K water NVT ensemble with
  the correct fluctuation amplitude and a water-like RDF on the official
  snapshot ensemble.
- The published checkpoint itself is not energy-stable in 10 ps NVE; NVE
  failure alone cannot distinguish architectures. DSRT is also not
  energy-stable, but fails by cooling rather than heating.
- Lightweight DSRT trains on the official splits but is 5–7× worse on endpoint
  prediction; it is not a competitive replacement for the published model.
- DSRT's NVT structure is competitive in two matched 10 ps seeds, while its
  kinetic partition is slightly worse and its NVE dynamics are dissipative.
- Official and historical self-generated data differ in temperature matching
  and molecular geometry; historical numbers are evidence, not a matched
  control.
- The secondary genuine-midpoint candidate is deferred: the official release
  contains only endpoint pairs.
