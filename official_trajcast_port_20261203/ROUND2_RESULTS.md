# Round 2 — accuracy–efficiency frontier

Reference commit: `1cb372c`. Corrected analysis: `ANALYSIS_CORRECTIONS.md`,
`LONG_TIME_4P5.md`, `DEVELOPMENT_6A.md`.

## 1. New 6 Å mass-weighted candidate

- Same 2,357,616-parameter DSRT, 6.0 Å graph.
- Mass-weighted endpoint objective restored (final + 0.02 × proposal), all
  normalization from official TRAIN.
- Same seed `20261204`, FP32, batch 8, AdamW AMSGrad, weight decay 0, peak LR
  `3e-4`, 5,000-step warmup, cosine to `1e-5`, clip 10, 250,000 updates.
- Actual training: **14.49 GPU hours**, peak 7.11 GB, selected epoch 400.
- VAL selection used the unweighted endpoint metric for comparability.

VAL curve (unweighted endpoint RMSE):

| epoch | pos RMSE | vel RMSE | LR |
|---:|---:|---:|---:|
| 1 | `2.9009e-2` | `7.448e-3` | `4.62e-5` |
| 10 | `3.145e-3` | `8.99e-4` | `3.0e-4` |
| 50 | `1.029e-3` | `3.69e-4` | `2.92e-4` |
| 100 | `7.39e-4` | `2.28e-4` | `2.62e-4` |
| 200 | `5.09e-4` | `1.75e-4` | `1.60e-4` |
| 300 | `4.63e-4` | `1.64e-4` | `5.41e-5` |
| 400 | `4.54e-4` | `1.61e-4` | `1.0e-5` |

## 2. Prediction comparison

| model | cutoff | objective | pos RMSE | vel RMSE | mass-w pos RMSE | mass-w vel RMSE | COM d RMSE | COM v RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| published | 6 | unweighted | `1.0033e-4` | `5.044e-5` | `1.224e-4` | `5.855e-5` | `3.30e-6` | `1.154e-5` |
| DSRT 4.5 | 4.5 | mass | `7.035e-4` | `2.507e-4` | `7.573e-4` | `2.706e-4` | `9.96e-6` | `3.014e-5` |
| DSRT 6 unweighted | 6 | unweighted | **`4.323e-4`** | **`1.545e-4`** | `6.041e-4` | `2.157e-4` | `2.08e-5` | `5.82e-5` |
| DSRT 6 mass | 6 | mass | `4.506e-4` | `1.602e-4` | **`4.952e-4`** | **`1.775e-4`** | **`8.79e-6`** | **`2.68e-5`** |

Per-species pos/vel RMSE:

| model | H pos | O pos | H vel | O vel |
|---|---:|---:|---:|---:|
| published | `1.209e-4` | `3.113e-5` | `6.108e-5` | `1.314e-5` |
| DSRT 4.5 | `8.572e-4` | `1.223e-4` | `3.054e-4` | `4.445e-5` |
| DSRT 6 unweighted | `5.125e-4` | `1.880e-4` | `1.832e-4` | `6.708e-5` |
| DSRT 6 mass | `5.482e-4` | **`9.007e-5`** | `1.948e-4` | **`3.360e-5`** |

The 6 Å mass model is slightly worse than 6 Å unweighted on ordinary RMSE but
substantially better on mass-weighted, COM and O-species errors. Its molecular
COM displacement/velocity errors are the closest DSRT values to published:
`8.8e-6 Å` and `2.7e-5 Å/fs` vs published `3.3e-6` and `1.15e-5`.

Molecular-motion KE RMSE (translation/rotation/internal/total, eV):

| model | translation | rotation | internal | total |
|---|---:|---:|---:|---:|
| published | 0.00212 | 0.00172 | 0.00167 | 0.00332 |
| DSRT 4.5 | 0.00321 | 0.00967 | 0.00586 | 0.01195 |
| DSRT 6 unweighted | 0.00616 | 0.00565 | 0.00410 | 0.00958 |
| DSRT 6 mass | **0.00274** | 0.00570 | 0.00420 | **0.00789** |

Mass weighting at 6 Å gives the best DSRT translation and total motion errors.

## 3. 10 ps physical screens (same start, 50 fs CSVR, seed 42)

NVT and NVE RDF RMSE against official source-data MD, 6.2 Å range:

| model | NVT O–O | NVT O–H | NVT H–H | NVE O–O | NVE O–H | NVE H–H |
|---|---:|---:|---:|---:|---:|---:|
| published | 0.0261 | 0.0138 | 0.0203 | 0.0525 | 0.0335 | 0.0317 |
| DSRT 4.5 | 0.0260 | 0.0134 | 0.0209 | 0.0861 | 0.0594 | 0.0493 |
| DSRT 6 unweighted | 0.1768 | 0.1004 | 0.0930 | 0.0720 | 0.0412 | 0.0347 |
| DSRT 6 mass | 0.0609 | 0.0370 | 0.0311 | 0.0372 | 0.0242 | 0.0316 |

10 ps kinetic partition and temperature:

| model | NVT T (K) | NVT trans/rot/int | NVE T (K) | NVE trans/rot/int |
|---|---:|---|---:|---|
| published | 300.95 ± 17.27 | 2.408/2.448/2.535 | 328.7 ± 23.3 | 2.666/2.668/2.738 |
| DSRT 4.5 | 302.89 ± 17.75 | 2.575/2.444/2.419 | 253.9 ± 25.5 | 2.176/1.990/2.070 |
| DSRT 6 unweighted | 304.98 ± 17.23 | 2.297/2.403/2.791 | 309.5 ± 18.3 | 2.822/2.593/2.187 |
| DSRT 6 mass | 305.0 ± 18.5 | 2.307/2.490/2.705 | 314.3 ± 18.3 | 2.491/2.448/2.762 |

The 6 Å mass model substantially improves NVE structure over 4.5 and gives
the best 10 ps NVE RDF among the DSRT variants. Its NVT structure remains worse
than 4.5/published, with elevated internal KE.

## 4. 100 ps NVT

| model | T (K) | trans/rot/int KE | O–O RDF | O–H | H–H | O D 2–8 ps |
|---|---:|---|---:|---:|---:|---:|
| published | 299.85 ± 17.75 | 2.503/2.464/2.397 | 0.0267 | 0.0153 | 0.0148 | 0.0674 |
| DSRT 4.5 | 298.83 ± 17.58 | 2.536/2.402/2.402 | 0.0253 | 0.0151 | 0.0156 | 0.0653 |
| DSRT 6 unweighted | 302.94 ± 17.83 | 1.922/2.176/3.343 | 0.1753 | 0.1012 | 0.0859 | 0.0104 |
| DSRT 6 mass | 300.78 ± 17.78 | 2.350/2.358/2.670 | 0.0444 | 0.0300 | 0.0276 | 0.0460 |

Mass weighting fixes the 6 Å unweighted 100 ps structural collapse, but its
internal KE is already elevated and its O–O RDF remains worse than 4.5.

## 5. 0.5 ns NVT

| model | initial state | T (K) | trans/rot/int | O–O RDF | outcome |
|---|---|---:|---|---:|---|
| published | val0 | 300.63 ± 17.97 | 2.484/2.475/2.401 | 0.0222 | stable |
| DSRT 4.5 | val0 | 299.23 ± 17.38 | 3.331/1.953/2.063 | 0.1413 | fails 220–270 ps |
| DSRT 4.5 | val600 | 298.99 ± 17.38 | 3.314/1.955/2.067 | 0.1195 | fails 270–320 ps |
| DSRT 6 mass | val0 | 300.19 ± 17.75 | 2.343/2.368/2.629 | 0.0328 | **stable through 500 ps** |
| DSRT 6 mass | val600 | 300.01 ± 17.85 | 2.346/2.378/2.618 | 0.0326 | **stable through 500 ps** |

The 6 Å mass model's block partition is stable:
translation `2.22–2.40`, rotation `2.33–2.41`, internal `2.51–2.84 eV`;
O–O block RDF RMSE `0.038–0.052`. Diffusion over 50–400 ps:
`D=0.0522 Å²/ps` (O and COM), block mean `0.0492 ± 0.0139`.
Its internal KE is ~0.23 eV above the reference and H–H RDF RMSE `0.0319`,
so it is not fully equilibrated, but it does not show the late translation
explosion of the 4.5 model.

The second initial state (val600) confirms the result: stable kinetic partition
(`2.346/2.378/2.618 eV`), O–O block RDF RMSE `0.039–0.059`, D
`0.0494 Å²/ps`, temperature `300.01 ± 17.85 K`. A 2.5 ns production run from
val0 was advanced to **1.43 ns continuous** plus a **0.21 ns continuation**
(1.64 ns total) before shared-GPU throughput fell to ~3 steps/s.

### 1.43 ns continuous production (val0)

- T `300.38 ± 17.83 K`.
- translation/rotation/internal `2.314/2.372/2.644 eV`.
- O–O/O–H/H–H RDF RMSE vs official test ensemble: `0.0381/0.0227/0.0228`;
  vs official source-data MD: `0.0400/0.0211/0.0344`.
- VDOS overlap vs source MD: H `0.966`, O `0.980`.
- O D fits: `0.0509` (100–1000 ps), `0.0591` (500–1400 ps),
  `0.0627` (1000–1400 ps).
- 100 ps blocks: translation `2.27–2.35`, rotation `2.34–2.41`,
  internal `2.59–2.71 eV`; O–O RDF RMSE `0.040–0.062`. No failure.

The 2.5 ns target was not completed because the shared GPU dropped to
~3 steps/s at ~66% of the remaining continuation; the concrete remaining cost
was ~171k steps ≈ 16 h at that rate. The completed 1.64 ns is stable, with the
caveat that the last 0.21 ns is a thermostat-RNG restart continuation.

Continuation segment (0.213 ns): T `300.93 ± 17.84 K`, translation/rotation/
internal `2.321/2.377/2.686 eV`, O–O/O–H/H–H RDF RMSE
`0.0516/0.0298/0.0290`, block KE stable; O D `0.031 Å²/ps` over the short
20–200 ps window. No late translation growth appears.

## 6. Robust timing (interleaved, 20 rounds, same 6 Å graph)

| model | native precision | native forward mean | native steps/s | matched FP64 mean | matched steps/s | native peak MB |
|---|---|---:|---:|---:|---:|---:|
| published | FP64 | `0.0934 s` | 10.7 | `0.1029 s` | 9.7 | 2,288 |
| DSRT 4.5 | FP32 | `0.00595 s` | 168.1 | `0.0444 s` | 22.5 | 127 |
| DSRT 6 unweighted | FP32 | `0.00604 s` | 165.6 | `0.0388 s` | 25.8 | 212 |
| DSRT 6 mass | FP32 | `0.00598 s` | 167.3 | `0.0387 s` | 25.8 | 222 |

Graph rebuild: 4.5 Å `0.0035 s`, 6 Å `0.0031 s` (FP32/FP64 similar in this
clean run). Native model-only DSRT is ~16× faster than published; matched FP64
is ~2.3–2.6× faster. Actual full-trajectory throughput from the 0.5 ns runs:
published ~6.1 steps/s (4.3 h); DSRT 6 mass ~69 steps/s (~24 min); DSRT 4.5
~34–67 steps/s depending on contention.

The speed advantage is real but system-size specific; no universal scaling
claim is made from 192 atoms.

## 7. Accuracy–efficiency reading

- 6 Å unweighted: best ordinary endpoint, fastest, but fails 100 ps NVT and
  long-time physical use.
- 4.5 mass: best 100 ps NVT structure/diffusion, but fails 0.5 ns at
  220–270 ps and has the largest endpoint error.
- 6 Å mass: slightly worse ordinary endpoint than 6 Å unweighted, but best
  mass-weighted/COM/motion errors and the only DSRT variant stable through
  0.5 ns so far. Its internal KE and H–H structure are worse than published/4.5.
- Published remains the reference for both accuracy and long-time stability.

The 6 Å mass candidate is the most balanced DSRT configuration to date, but it
is not yet reference-accurate or fully equilibrated. The second 0.5 ns state confirms stability; the 2.5 ns run determines whether
it is a genuine production-scale candidate.
