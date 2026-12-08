# Published-checkpoint protocol sensitivity (A/B)

Purpose: isolate whether the paper's water thermostat/initialization protocol
changes the published-checkpoint diffusion coefficient after the MSD
normalization was corrected. This is **not** a new model or a tuning run.

## Design

All runs use the verified official checkpoint, the same official TEST frame 0,
5 fs steps, 300 K target, `Tdamp=50 fs`, seed 42, 20,000 steps (100 ps), and the
published Forecast engine.

| run | temperature DOF | angular removal | initial velocities |
|---|---|---|---|
| main 100 ps (prior) | 3N−6 | every 100 steps | stored frame velocities |
| A (paper-matched) | 3N−3 | none | stored frame velocities |
| B (paper-matched + Gaussian init) | 3N−3 | none | Gaussian 300 K, zero net linear/angular momentum |

A and B differ only in the initial velocity sampling. A/B differ from the main
run in the DOF definition and angular-momentum handling. The paper specifies
3N−3, no per-step angular removal, and Gaussian 300 K initial velocities with
zero net linear/angular momentum for water.

## Results (100 ps, 10 ps equilibration, corrected 3D MSD)

| run | T (K, 3N−3) | trans/rot/int KE (eV) | O–O / O–H / H–H RDF RMSE | O D 1–10 ps | O D 2–8 ps | 5 ps block mean ± std |
|---|---:|---|---:|---:|---:|---:|
| main | 299.85 | 2.503 / 2.464 / 2.397 | 0.0267 / 0.0153 / 0.0148 | 0.2032 | 0.2022 | 0.1865 ± 0.0360 |
| A | 301.3 | 2.531 / 2.490 / 2.438 | 0.0288 / 0.0151 / 0.0144 | 0.2471 | 0.2473 | 0.2506 ± 0.0743 |
| B | 301.2 | 2.550 / 2.517 / 2.375 | 0.0319 / 0.0195 / 0.0170 | 0.2403 | 0.2409 | 0.2403 ± 0.0953 |
| DSRT 6 Å mass A | 300.0 | 2.353 / 2.393 / 2.662 | 0.0404 / 0.0230 / 0.0228 | 0.1379 | 0.1373 | 0.1423 ± 0.0549 |

The `T (K, 3N−3)` values are the analyzer's 3N−6 temperatures scaled by
`570/573`; the kinetic partitions are direct. A/B RDF values are against the
official TEST snapshot ensemble.

With 20 ps equilibration (same as the main run) the A/B fits are:

| run | O D 1–10 ps | O D 2–8 ps | O D 10–80 ps | O D 20–80 ps | 5 ps block mean |
|---|---:|---:|---:|---:|---:|
| A | 0.2494 | 0.2511 | 0.2646 | 0.2647 | 0.2488 ± 0.0758 |
| B | 0.2356 | 0.2347 | 0.2278 | 0.2297 | 0.2512 ± 0.0950 |

## Interpretation

- The corrected published-checkpoint D is `0.203–0.251 Å²/ps` across these
  protocol variants. The official source data give MD `0.1845` and TrajCast
  `0.2175 Å²/ps` over 1–10 ps. All values are of the same order; the earlier
  ~3× discrepancy was the MSD normalization, not a thermostat difference.
- The paper-matched A run gives `0.247`, about 14% above the source TrajCast
  value and about 1.3× the main-protocol value. The Gaussian-initialized B run
  gives `0.240`; the initial-velocity choice changes D by only ~5%.
- The main protocol's angular-momentum removal and 3N−6 DOF therefore suppress
  D by ~18% relative to the paper-matched protocol. That is a real but modest
  protocol sensitivity, not a factor of three.
- The 100 ps block mean has a large spread (std `0.036–0.095`); these are
  screens. The 2.5 ns official source value remains the reference for the
  paper claim. The exact Figure 4 initial frame is not published; we use the
  released official TEST frame 0, one of the equilibrated NVE snapshots. A
  ~10% difference from the source D can arise from the initial state and seed
  at this duration.
- Linear momentum is zeroed by the engine/adapter in all runs; A/B test only
  the angular-removal and DOF choices. The paper's Gaussian initialization
  with zero net linear/angular momentum is matched by B.
- The frozen DSRT candidate's paper-matched A run gives `0.1379` (1–10 ps),
  essentially identical to its main-protocol 100 ps value (`0.1379`) and its
  2.5 ns block mean (`0.1285 ± 0.0189`). The published checkpoint's protocol
  shift (0.203 → 0.247) is therefore not reproduced by the DSRT model: the
  DSRT under-diffusion is a model property.
- Under the identical paper-matched A protocol, published `0.2471` vs DSRT
  `0.1379` (ratio 0.56); against source TC `0.2175`, DSRT is 0.63×. The
  accuracy–efficiency trade-off therefore includes a real diffusion deficit,
  not just a thermostat artifact.
- No protocol variant is used for model selection.
