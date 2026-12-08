# Frozen 6 Å mass-weighted DSRT: 2.5 ns NVT validation

Checkpoint: `runs/dsrt_official_water_5fs_6A_mass/best.pt`
SHA-256 `c13b90565396d30b07a5734fe90b067f04accb35452d4ca41ab7d4ab3859b7c6`.
Config: `configs/dsrt_official_water_5fs_6A_mass.json`
SHA-256 `786fde214cacf1e9d2d00250e7513137c663df09b1cd1257d8de9c3bcb43da3e`.
2,357,616 trainable parameters; selected epoch 400 / 250,000 updates.

## Protocol

Official Forecast engine, 5 fs, 300 K CSVR, `Tdamp=50 fs`, `extra_dof=6`
(3N−6), angular momentum removed every 100 steps, stored frame velocities,
seed 42. Initial state: official VAL frame 0. This is the **main protocol**
used for the long-time screen; the paper's water protocol differs (3N−3, no
per-step angular removal, Gaussian initial velocities; see `PROTOCOL_AB.md`).

## Provenance

| segment | frames | duration | start |
|---|---:|---:|---|
| part1 `trajectory.extxyz` | 286,356 | 1.431780 ns | official VAL frame 0 |
| continuation2 `.extxyz` | 42,546 new (frame 0 duplicates part1 286,355) | 0.212730 ns | part1 frame 286,355, seed 42 |
| continuation4 `.extxyz` | 171,099 new (frame 0 duplicates continuation2 42,546) | 0.855495 ns | continuation2 frame 42,546, seed 42 |
| combined | **500,001 unique** | **2.500000 ns** | 2 CSVR-RNG restarts; positions continuous |

Frame duplication at both restarts was verified exactly (position and velocity
max difference `0.0`). The first 50,000 frames (250 ps) are discarded as the
paper's 10% equilibration, leaving 2.25 ns of production.

## Temperature and kinetic partition

| quantity | 2.25 ns production | official TEST reference |
|---|---:|---:|
| T, 3N−6 | `300.44 ± 17.84 K` | 299.1 ± 15.1 K |
| T, 3N−3 equivalent | `298.87 K` | — |
| translation KE | `2.325 eV` | 2.463 eV |
| rotation KE | `2.363 eV` | 2.478 eV |
| internal KE | `2.646 eV` | 2.398 eV |
| total KE | `7.334 eV` | 7.339 eV |
| O–H bond | `1.0348 ± 0.0280 Å` | 1.0340 Å |
| H–O–H angle | `109.12 ± 4.59°` | 109.15° |

T is computed from the exact 5 fs series; the KE partition is from 50 fs
motion samples. The total kinetic energy matches the reference. The partition does not:
translation and rotation are low by ~0.12–0.14 eV, internal modes are high by
~0.25 eV. This offset is stable across the full run; it does not grow into the
translation explosion seen for the 4.5 Å model.

## Stability

100 ps blocks (5 fs exact temperature; 50 fs structure):

| window (ps) | T (K) | trans/rot/int KE (eV) | O–O RDF RMSE |
|---|---:|---|---:|
| 250–350 | 299.96 | 2.308 / 2.350 / 2.586 | 0.0624 |
| 350–450 | 300.98 | 2.313 / 2.391 / 2.675 | 0.0724 |
| 450–550 | 299.94 | 2.317 / 2.362 / 2.635 | 0.0600 |
| 550–650 | 300.28 | 2.370 / 2.394 / 2.594 | 0.0563 |
| 650–750 | 300.07 | 2.362 / 2.373 / 2.608 | 0.0624 |
| 750–850 | 301.08 | 2.315 / 2.330 / 2.628 | 0.0763 |
| 850–950 | 300.61 | 2.307 / 2.374 / 2.685 | 0.0585 |
| 950–1050 | 300.09 | 2.249 / 2.352 / 2.647 | 0.0603 |
| 1050–1150 | 301.20 | 2.342 / 2.341 / 2.627 | 0.0485 |
| 1150–1250 | 299.31 | 2.291 / 2.329 / 2.669 | 0.0848 |
| 1250–1350 | 300.17 | 2.325 / 2.291 / 2.611 | 0.0470 |
| 1350–1450 | 300.31 | 2.317 / 2.379 / 2.762 | 0.0629 |
| 1450–1550 | 300.76 | 2.243 / 2.373 / 2.668 | 0.0962 |
| 1550–1650 | 301.46 | 2.304 / 2.436 / 2.675 | 0.0564 |
| 1650–1750 | 300.21 | 2.376 / 2.339 / 2.729 | 0.0610 |
| 1750–1850 | 301.04 | 2.379 / 2.360 / 2.685 | 0.0711 |
| 1850–1950 | 300.07 | 2.397 / 2.387 / 2.552 | 0.0550 |
| 1950–2050 | 300.37 | 2.331 / 2.386 / 2.593 | 0.0701 |
| 2050–2150 | 299.40 | 2.327 / 2.342 / 2.640 | 0.0396 |
| 2150–2250 | 300.89 | 2.317 / 2.362 / 2.643 | 0.0552 |
| 2250–2350 | 300.45 | 2.394 / 2.394 / 2.595 | 0.0684 |
| 2350–2450 | 300.89 | 2.308 / 2.312 / 2.721 | 0.0736 |
| 2450–2500 | 300.74 | 2.263 / 2.403 / 2.616 | 0.0976 |

There is no sustained translation growth, no collapse of rotation/internal
energy, and no structural runaway. The 100 ps block RDF RMSE fluctuates
`0.040–0.098` because each block uses 40 snapshots; the block-to-block changes
are not accompanied by kinetic-partition changes.

## Structure and spectrum

Against the official source-data MD (`fig4d_rdf.csv`, 1.2–5.99 Å):

| observable | value |
|---|---:|
| O–O RDF RMSE | 0.0404 |
| O–H RDF RMSE | 0.0206 |
| H–H RDF RMSE | 0.0355 |
| VDOS overlap H / O vs MD | 0.967 / 0.981 |
| VDOS overlap H / O vs TC | 0.959 / 0.973 |

Against the official TEST snapshot ensemble: O–O/O–H/H–H RMSE
`0.0389/0.0222/0.0242`. The spectrum and local structure remain close to the
reference; the H–H RDF is the largest structural deviation.

## Diffusion (corrected 3D)

| fit interval | O D (Å²/ps) | COM D (Å²/ps) |
|---|---:|---:|
| 1–10 ps | 0.1327 | 0.1320 |
| 2–8 ps | 0.1325 | 0.1318 |
| 50–400 ps | 0.1357 | 0.1357 |
| 100–1000 ps | 0.1388 | 0.1388 |
| 500–2000 ps | 0.1549 | 0.1549 |
| 1000–2250 ps | 0.1608 | 0.1608 |
| 22 × 100 ps blocks, fit 10–90 ps | **0.1285 ± 0.0189** | 0.1286 ± 0.0189 |

Reference values: published 0.5 ns `0.1896 ± 0.0351` (block mean), published
100 ps `0.2032` (fit 1–10 ps), official source MD `0.1845`, official source
TrajCast `0.2175 Å²/ps`. The frozen DSRT is therefore ~0.61–0.72× the source
TrajCast value and ~0.68–0.85× the published checkpoint depending on window.
### Paper-matched 100 ps control

The frozen checkpoint was rerun with the paper's water protocol (3N−3, no
per-step angular removal, stored initial velocities, same seed/frame):

| quantity | value |
|---|---:|
| T, 3N−3 | `300.04 ± 17.52 K` |
| translation / rotation / internal KE | `2.353 / 2.393 / 2.662 eV` |
| O–O / O–H / H–H RDF RMSE vs TEST | `0.0404 / 0.0230 / 0.0228` |
| O–O RDF RMSE vs source MD | `0.0426` |
| VDOS overlap H / O vs MD | `0.965 / 0.978` |
| VDOS overlap H / O vs TC | `0.958 / 0.969` |
| O D 1–10 ps / 2–8 ps | `0.1379 / 0.1373` |
| 5 ps block mean ± std | `0.1423 ± 0.0549` |

The paper protocol changes the published checkpoint's D by ~20% but leaves the
DSRT value essentially unchanged. The under-diffusion is therefore a model
property, not a thermostat-protocol artifact.

## Interpretation

- The frozen 6 Å mass-weighted DSRT is stable for 2.5 ns on the primary VAL
  initial state. It avoids the 4.5 Å late translation explosion and the 6 Å
  unweighted 100 ps structural collapse.
- It is not fully equilibrated: the internal-mode excess (~0.25 eV) persists.
- It is under-diffusive by ~30–40% relative to the official source data.
- The second independent initial state (val600) is stable for 0.5 ns
  (`300.01 ± 17.85 K`, D `0.1481`), but a full 2.5 ns replication is still
  needed for an independent-confirmation paper claim.
- The exact Figure 4 initial frame is not published; the official TEST frame 0
  is a released equilibrated NVE snapshot. This affects the absolute D at the
  ~10% level but not the stable/under-diffusive conclusion.
- No new architecture, auxiliary loss, energy correction or post-processing
  was used.
