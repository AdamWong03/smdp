# Lightweight DSRT development run — 6.0 Å, unweighted endpoint objective

Reference foundation: commit `faf6017`. Same architecture; only the graph cutoff
and endpoint objective changed.

## 1. Resolved configuration

- Model: preserved `geometry_gated` DSRT, 2,357,616 parameters, 2 proposal +
  2 refinement blocks, predicted-future relation conditioning, existing hidden
  dimensions/readouts.
- Graph cutoff: **6.0 Å** (17,236 directed edges on the official test frame).
- Objective: ordinary TRAIN-RMS-normalized Cartesian endpoint objective
  (`endpoint_objective`), final + `0.02 × proposal`.
  No mass weighting, no energy, kinetic-partition, consistency, midpoint or
  stability terms.
- Normalization: official TRAIN only, displacement RMS `0.05754249 Å`,
  velocity RMS `0.01304372 Å/fs`.
- Optimizer: AdamW AMSGrad, weight decay 0, batch 8, FP32, peak LR 3e-4,
  initial LR 1e-5, 5,000-step warmup + cosine to 1e-5, gradient clip 10.
- Budget: 250,000 updates / 400 epochs; validation-only selection on official
  VAL; TEST read once after selection.
- Seed: 20261204.

Objective verification (epoch 1): reconstructed
`0.5*(pos_norm_MSE + vel_norm_MSE)` matches the reported final loss to
`5.96e-7`; total matches `final + 0.02*proposal` to the same precision. See
`results/objective_check_6A.json`.

## 2. Training result

- Selected epoch **400** / 250,000 updates.
- Actual training time **48,535.9 s = 13.48 GPU hours**; peak CUDA 7.11 GB.
- Final VAL: position RMSE `4.3598e-4 Å`, velocity RMSE `1.5527e-4 Å/fs`.
- Frozen TEST: position RMSE `4.3230e-4 Å`, velocity RMSE `1.5449e-4 Å/fs`;
  MAE `3.1420e-4 Å` / `1.1261e-4 Å/fs`.

Learning curve (VAL endpoint RMSE):

| epoch | pos RMSE (Å) | vel RMSE (Å/fs) | LR |
|---:|---:|---:|---:|
| 1 | `2.8994e-2` | `7.4524e-3` | `4.62e-5` |
| 10 | `3.291e-3` | `9.70e-4` | `3.0e-4` |
| 50 | `1.021e-3` | `3.60e-4` | `2.92e-4` |
| 100 | `7.42e-4` | `2.29e-4` | `2.62e-4` |
| 200 | `4.91e-4` | `1.71e-4` | `1.60e-4` |
| 300 | `4.45e-4` | `1.59e-4` | `5.41e-5` |
| 400 | `4.36e-4` | `1.55e-4` | `1.0e-5` |

The curve is still slowly improving at 250k but has flattened: the last 100
epochs reduce position RMSE by only ~2%. No automatic continuation is
justified from this curve alone. Full history:
`runs/dsrt_official_water_5fs_6A_unweighted/history.jsonl`.

## 3. Endpoint comparison

| model | cutoff | objective | pos MAE | pos RMSE | vel MAE | vel RMSE |
|---|---:|---|---:|---:|---:|---:|
| published | 6 Å | unweighted | `6.987e-5` | `1.0033e-4` | `3.456e-5` | `5.044e-5` |
| DSRT 4.5 Å | 4.5 Å | mass-weighted | `4.741e-4` | `7.035e-4` | `1.692e-4` | `2.507e-4` |
| **DSRT 6 Å** | **6 Å** | **unweighted** | **`3.142e-4`** | **`4.323e-4`** | **`1.126e-4`** | **`1.545e-4`** |

The 6 Å unweighted model improves over the 4.5 Å mass-weighted model by
**38.5%** in position RMSE and **38.4%** in velocity RMSE. It remains
**4.31× / 3.06×** behind the published checkpoint.

Per-species TEST RMSE:

| species | published pos | DSRT 4.5 pos | DSRT 6 pos | published vel | DSRT 4.5 vel | DSRT 6 vel |
|---|---:|---:|---:|---:|---:|---:|
| H | `1.209e-4` | `8.572e-4` | `5.125e-4` | `6.108e-5` | `3.054e-4` | `1.832e-4` |
| O | `3.113e-5` | `1.223e-4` | `1.880e-4` | `1.314e-5` | `4.445e-5` | `6.708e-5` |

The unweighted objective improves H by ~40% but worsens O by ~54% relative to
the mass-weighted model. The O error is now the larger relative gap to the
published model. This is a loss-balance effect, not a new architecture effect.

## 4. Matched 10 ps physical screens

Protocol: official Forecast, same official test frame 0, 5 fs, 300 K,
`Tdamp=50 fs`, 6 removed DOF, angular momentum removed every 100 steps,
`set_momenta` omitted for both after verifying it is numerically equivalent to
the explicit zero-linear/empty-angular form for the published model. The
initial positions/velocities, cell, species, masses and timestep agree to
float32 representation (`pos max diff 4.7e-7 Å`); the published one-step
`set_momenta` on/off difference is `<4.4e-16 Å` / `<2.8e-17 Å/fs` after
reseeding. See `results/rollout_protocol_audit.json`.

### NVT (10 ps, seed 42)

| quantity | published v2 | DSRT 6 Å | official TEST ensemble |
|---|---:|---:|---:|
| production T (K) | 300.95 ± 17.27 | 304.98 ± 17.23 | 299.1 ± 15.1 |
| translation / rotation / internal KE (eV) | 2.408 / 2.448 / 2.535 | 2.297 / 2.403 / 2.791 | 2.433 / 2.502 / 2.393 |
| O–O RDF RMSE | 0.0290 | 0.0482 | — |
| O–H RDF RMSE | 0.0171 | 0.0296 | — |
| H–H RDF RMSE | 0.0201 | 0.0325 | — |
| 10 ps MSD fit D (Å²/ps, 3D) | 0.142 | 0.188 | — |

### NVE (10 ps, seed 42)

| quantity | published v2 | DSRT 6 Å | DSRT 4.5 (prior) |
|---|---:|---:|---:|
| 10 ps mean T (K) | 328.7 ± 23.3 | **309.5 ± 18.3** | 253.9 ± 25.5 |
| last-2-ps mean T (K) | ~361.5 | **~303.8** | ~231 |
| translation / rotation / internal KE (eV) | 2.666 / 2.668 / 2.738 | 2.822 / 2.593 / 2.187 | 2.176 / 1.990 / 2.070 |
| O–O RDF RMSE | 0.0435 | 0.0599 | 0.0842 |
| O–H RDF RMSE | 0.0293 | 0.0354 | 0.0558 |
| H–H RDF RMSE | 0.0283 | 0.0287 | 0.0451 |

The 6 Å unweighted candidate fixes the 4.5 Å model's strong NVE cooling; it
stays near 304 K at 10 ps while the published model heats to ~362 K. It is not
an equilibrium NVE trajectory, but it is substantially more stable than both
prior models.

## 5. Matched 100 ps NVT with 20 ps thermalization

Protocol identical to the 10 ps NVT, 20,000 steps, production analysis over the
last 80 ps. This is the decisive long-time screen.

| quantity | published | DSRT 6 Å |
|---|---:|---:|
| production T (K) | 299.85 ± 17.75 | 302.94 ± 17.83 |
| 10 ps block T range (K) | 297.7–301.3 | 301.0–304.5 |
| translation / rotation / internal KE (eV) | 2.503 / 2.464 / 2.397 | **1.925 / 2.174 / 3.341** |
| O–O RDF RMSE | 0.0219 | **0.1587** |
| O–H RDF RMSE | 0.0147 | **0.0913** |
| H–H RDF RMSE | 0.0153 | **0.0777** |
| O–H bond (Å) | 1.0339 | 1.0372 |
| 10 ps MSD fit D (Å²/ps, 3D) | 0.2022 | 0.0311 |

Block-resolved DSRT behavior (20 ps thermalization omitted):

| window (ps) | T (K) | translation KE | rotation KE | internal KE | O–O RDF RMSE |
|---|---:|---:|---:|---:|---:|
| 20–30 | 301.0 | 2.18 | 2.19 | 3.02 | 0.094 |
| 30–40 | 302.9 | 1.96 | 2.20 | 3.27 | 0.126 |
| 40–50 | 302.1 | 1.91 | 2.20 | 3.31 | 0.165 |
| 50–60 | 304.0 | 1.85 | 2.26 | 3.36 | 0.176 |
| 60–70 | 304.5 | 1.77 | 2.15 | 3.55 | 0.218 |
| 70–80 | 302.6 | 1.94 | 2.13 | 3.36 | 0.171 |
| 80–90 | 302.0 | 1.93 | 2.12 | 3.36 | 0.132 |
| 90–100 | 304.5 | 1.86 | 2.13 | 3.49 | 0.176 |

Published block statistics are stable: translation/rotation/internal
`~2.5/2.47/2.4 eV`, O–O RDF RMSE `0.040–0.052`, temperature `297.7–301.3 K`.

The DSRT thermostat holds total kinetic energy near 7.4 eV and total
temperature near 303 K, but the energy is progressively transferred into
internal modes while translation is depleted. The liquid over-structures.
This is an equipartition/velocity-readout failure that the 10 ps screen did not
reveal. The published checkpoint remains structurally stable over the same
100 ps protocol.

## 5b. Frozen 4.5 Å mass-weighted DSRT under the same 100 ps NVT protocol

The prior 4.5 Å mass-weighted checkpoint was run through the identical
20,000-step / 20 ps-thermalization protocol to separate a shared DSRT
limitation from a development-configuration effect.

| quantity | published | DSRT 4.5 Å mass | DSRT 6.0 Å unweighted |
|---|---:|---:|---:|
| production T (K) | 299.85 ± 17.75 | 298.83 ± 17.58 | 302.94 ± 17.83 |
| translation / rotation / internal KE (eV) | 2.503 / 2.464 / 2.397 | **2.536 / 2.402 / 2.402** | 1.925 / 2.174 / 3.341 |
| O–O RDF RMSE | 0.0219 | **0.0247** | 0.1587 |
| O–H RDF RMSE | 0.0147 | **0.0160** | 0.0913 |
| H–H RDF RMSE | 0.0153 | **0.0143** | 0.0777 |
| 10 ps MSD fit D (Å²/ps, 3D) | 0.2022 | 0.1959 | 0.0311 |

Block-resolved 4.5 Å behavior is stable: translation/rotation/internal
`~2.5/2.4/2.4 eV`, O–O RDF RMSE `0.039–0.063`, temperature `297.5–299.9 K`.
The 4.5 Å mass-weighted model is therefore the only DSRT variant that passes
the 100 ps NVT structural/equipartition screen; its published-relative endpoint
gap is the price.

This means the 6 Å unweighted failure is not a generic DSRT architecture
failure. The development configuration improved endpoint and 10 ps NVE at the
cost of long-time NVT equipartition. The evidence does not isolate whether the
change is due to the 6 Å cutoff, the unweighted loss, or their interaction;
that is a formal ablation and was not launched.

## 6. Timing

Same hardware, same official test frame, same 6 Å graph (17,236 edges).

### Model-only forward (30 repeats, warmup excluded)

| precision | published | DSRT | ratio |
|---|---:|---:|---:|
| native (published FP64 / DSRT FP32) | `0.0953 s` | `0.0087 s` | **11.0× faster** |
| matched FP64 | `0.0953 s` | `0.0401 s` | **2.38× faster** |
| matched FP32 | invalid* | `0.0087 s` | — |

*The published model converted to FP32 fails inside e3nn's TorchScript tensor
product with a dtype error; FP32 is not a numerically valid published-model
configuration.

Peak CUDA for model-only forward: published `2,297 MB` (FP64), DSRT `346 MB`
(FP64) / `190 MB` (FP32).

### Full Forecast step (model + graph rebuild + thermostat)

| precision | published | DSRT | ratio |
|---|---:|---:|---:|
| native | `0.1463 s` (6.84 steps/s) | `0.0113 s` (88.3 steps/s) | **12.9× faster** |
| matched FP64 | `0.1227 s` (8.15 steps/s) | `0.0438 s` (22.8 steps/s) | **2.80× faster** |

The native speedup is large because DSRT runs in FP32 and the neighbor-list
rebuild is much cheaper in FP32; the matched-FP64 comparison isolates the
architecture/model cost and still favors DSRT by ~2.8×. The 100 ps rollouts
show the same ordering: published `20,000` steps in `43.5 min` (7.66
steps/s), DSRT `20,000` steps in about `5 min` (~66 steps/s). Timing is under
shared-GPU conditions; model-only and full-step numbers above are from the
same process and input.

## 7. Prior TEST exposure

The 4.5 Å mass-weighted model and the published checkpoint were already
evaluated on official TEST in the previous round. This 6 Å run read TEST once,
after epoch 400 was selected on VAL. No TEST-guided tuning was performed.
Any paper claim would still require an independent confirmation split or a
frozen external test set; this development report is not that confirmation.

## 8. Interpretation

- The 6 Å unweighted configuration is a **substantial optimization
  improvement**: 38% lower endpoint error than the 4.5 Å mass-weighted model,
  and much better 10 ps NVE temperature stability.
- It is still **4.3×/3.1× behind** the published model on endpoint accuracy.
- It **fails the 100 ps NVT equipartition test**: internal kinetic energy rises
  from ~3.0 to ~3.5 eV, translation falls below 2 eV, and the O–O RDF RMSE
  grows to ~0.16. The thermostat masks this in total temperature but not in
  the observables.
- The 100 ps failure is configuration-dependent: the frozen 4.5 Å
  mass-weighted DSRT passes the same 100 ps screen (`2.536/2.402/2.402 eV`,
  O–O RDF RMSE `0.0247`), so it is not a generic DSRT architecture failure.
  The 6 Å unweighted configuration traded long-time NVT equipartition for
  endpoint and 10 ps NVE gains. The evidence does not isolate cutoff from loss
  weighting; that formal ablation was not launched.
- The remaining limitations are therefore (i) the residual endpoint gap,
  (ii) the configuration-dependent long-time velocity/energy partition, and
  (iii) the unresolved cutoff-vs-loss attribution. No new architecture,
  bounded V2, additional loss, GLR/GLE, external energy correction or reference
  MD was introduced.
