# Water physical validation

System: 64 H₂O, 192 atoms, 12.4172 Å cubic cell, official TrajCast Water 5 fs
dataset. Primary checkpoint: 6 Å mass-weighted DSRT,
`runs/dsrt_official_water_5fs_6A_mass/best.pt` (SHA-256 `c13b9056…59b7c6`),
2,357,616 trainable parameters, epoch 400 / 250,000 updates.

## Endpoint accuracy (official TEST, single frozen read)

| metric | published | DSRT 6 Å mass | ratio |
|---|---:|---:|---:|
| position RMSE (Å) | 1.0033e-4 | 4.5063e-4 | 4.49× |
| velocity RMSE (Å/fs) | 5.0445e-5 | 1.6022e-4 | 3.18× |
| mass-weighted position RMSE | 1.2244e-4 | 4.9521e-4 | 4.04× |
| mass-weighted velocity RMSE | 5.8553e-5 | 1.7753e-4 | 3.03× |
| COM displacement RMSE (Å) | 2.681e-5 | 7.092e-5 | 2.65× |
| COM velocity RMSE (Å/fs) | 1.154e-5 | 2.679e-5 | 2.32× |
| molecular motion total-KE RMSE (eV) | 0.003318 | 0.007886 | 2.38× |

Per-species position RMSE: H `5.482e-4`, O `9.007e-5 Å`; velocity RMSE:
H `1.948e-4`, O `3.360e-5 Å/fs`. The COM values use the corrected
all-molecule single-frame routine.

## Long-time NVT

The 2.5 ns run is three provenance-preserving segments:

| segment | new frames | duration |
|---|---:|---:|
| part1 continuous | 286,356 | 1.431780 ns |
| continuation2 restart | 42,546 | 0.212730 ns |
| continuation4 restart | 171,099 | 0.855495 ns |
| combined | **500,001 unique** | **2.500000 ns** |

First 250 ps discarded as the paper’s 10% equilibration; 2.25 ns production.
Positions are continuous across both restarts; the CSVR RNG stream restarts.
Frame duplication at both boundaries was verified exactly.

| quantity | 2.25 ns production |
|---|---:|
| T (3N−6) | 300.44 ± 17.84 K |
| T (3N−3 equivalent) | 298.87 K |
| translation / rotation / internal KE | 2.325 / 2.363 / 2.646 eV |
| total KE | 7.334 eV |
| O–H bond / H–O–H angle | 1.0348 Å / 109.12° |
| O–O / O–H / H–H RDF RMSE vs source MD | 0.0404 / 0.0206 / 0.0355 |
| O–O / O–H / H–H RDF RMSE vs TEST ensemble | 0.0389 / 0.0222 / 0.0242 |
| VDOS overlap H / O vs source MD | 0.967 / 0.981 |
| VDOS overlap H / O vs source TrajCast | 0.959 / 0.973 |
| 22 × 100 ps VDOS H vs MD, val0 / val600 | 0.9637 ± 0.0053 / 0.9627 ± 0.0063 |
| 22 × 100 ps VDOS O vs MD, val0 / val600 | 0.9787 ± 0.0038 / 0.9781 ± 0.0047 |
| 22 × 100 ps VACF integral (0–1 ps), val0 / val600 | 0.958 ± 0.082 / 0.926 ± 0.111 fs |

The 100 ps blocks are stable: T 299.3–301.5 K, translation 2.24–2.40 eV,
rotation 2.29–2.44 eV, internal 2.55–2.76 eV; O–O block RDF RMSE 0.040–0.098
with no sustained trend. The persistent signature is an equipartition offset:
translation/rotation are low and internal modes high by ~0.25 eV, while total
KE matches the reference.

## Diffusion (corrected 3D)

| interval | O D (Å²/ps) |
|---|---:|
| 1–10 ps | 0.1327 |
| 2–8 ps | 0.1325 |
| 50–400 ps | 0.1357 |
| 100–1000 ps | 0.1388 |
| 500–2000 ps | 0.1549 |
| 1000–2250 ps | 0.1608 |
| 22 × 100 ps blocks | **0.1285 ± 0.0189** |

COM D is identical within 0.001 Å²/ps. Reference: published 0.5 ns 0.1896,
published 100 ps 0.2032, source MD 0.1845, source TrajCast 0.2175. The DSRT is
~0.61–0.72× the source value and ~0.68–0.85× the published checkpoint.

## Protocol sensitivity

Published-checkpoint 100 ps, corrected 3D D:

| protocol | D (Å²/ps) |
|---|---:|
| main: 3N−6, angular removal, stored velocities | 0.2032 |
| paper A: 3N−3, no angular removal, stored velocities | 0.2471 |
| paper B: A + Gaussian 300 K initial velocities | 0.2403 |
| DSRT paper A: 3N−3, no angular removal, stored velocities | 0.1379 |

The paper protocol raises the published D by ~20% but leaves the DSRT value
essentially unchanged. The DSRT under-diffusion is a model property.

## Matched Current-Only control

The parameter-matched control (only `relation_conditioning` changed) finished
at epoch 400. Its single TEST read:

| metric | Full | Current-Only |
|---|---:|---:|
| position RMSE (Å) | 4.5063e-4 | 4.7236e-4 |
| velocity RMSE (Å/fs) | 1.6022e-4 | 1.7678e-4 |
| COM d RMSE (Å) | 7.092e-5 | 7.562e-5 |
| COM v RMSE (Å/fs) | 2.679e-5 | 2.804e-5 |
| motion total-KE RMSE (eV) | 0.007886 | 0.008513 |

Physical comparison:

| quantity | Full | Current-Only |
|---|---:|---:|
| 100 ps O–O RDF RMSE | 0.0444 | 0.0720 |
| 100 ps O D 2–8 ps | 0.1371 | 0.0919 |
| 0.5 ns val0 O–O RDF RMSE | 0.0328 | 0.0508 |
| 0.5 ns val0 O D 50–400 ps | 0.1567 | 0.0924 |
| 0.5 ns val600 O–O RDF RMSE | 0.0326 | 0.0541 |
| 0.5 ns val600 O D 50–400 ps | 0.1481 | 0.0944 |

Removing predicted-future conditioning degrades final endpoint accuracy by
5–10%, long-time O–O structure by ~55–66%, and diffusion by ~30–41%. The
control's proposal is slightly better, so the future relation acts in the
refinement stage rather than the proposal.

## Second independent 2.5 ns state (VAL 600, seed 43)

| quantity | val0 | val600 |
|---|---:|---:|
| T (K) | 300.44 ± 17.84 | 300.22 ± 17.74 |
| translation/rotation/internal KE | 2.325 / 2.363 / 2.646 | 2.298 / 2.380 / 2.646 |
| O–O/O–H/H–H RDF RMSE vs TEST | 0.0389 / 0.0222 / 0.0242 | 0.0402 / 0.0222 / 0.0226 |
| O D 1–10 ps | 0.1327 | 0.1305 |
| O D 50–400 ps | 0.1357 | 0.1386 |
| 100 ps block D | 0.1285 ± 0.0189 | 0.1278 ± 0.0233 |
| VDOS H/O vs MD | 0.967 / 0.981 | 0.963 / 0.978 |

The short/intermediate diffusion and structure replicate closely across the
two states. The longest-window fit differs (val0 0.161, val600 0.099 at
1000–2250 ps), consistent with slow modes and finite sampling; the block means
agree. Both states are stable and show no translation explosion.

## Current limitations

- ~30–40% under-diffusion relative to reference MD.
- Persistent ~0.25 eV internal-mode excess and translation/rotation deficit.
- 4.5×/3.2× endpoint gap to the published checkpoint.
- 2.5 ns validation is one initial state; val600 0.5 ns is the second state,
  and a second 2.5 ns run is in progress.
- Current-Only physical results are pending.
