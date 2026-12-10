# Parameter-matched Current-Only control

## Design

The control is trained from the frozen 6 Å mass-weighted DSRT recipe. The only
functional change is the refinement condition:

| field | primary | control |
|---|---|---|
| `model.relation_conditioning` | `predicted_future` (default) | `current_only` |
| cutoff | 6.0 Å | 6.0 Å |
| scalar/vector/edge channels | 192 / 48 / 96 | same |
| proposal/refinement layers | 2 / 2 | same |
| block type | `geometry_gated` | same |
| horizon | 5 fs | same |
| loss | mass-weighted endpoint (+0.02 proposal) | same |
| seed | 20261204 | same |
| batch size / precision | 8 / FP32 | same |
| optimizer | AdamW AMSGrad, wd 0, clip 10 | same |
| LR schedule | 3e-4, 5k warmup, cosine to 1e-5 | same |
| training budget | 250,000 updates / 400 epochs | same |
| selection | official VAL endpoint, no test selection | same |
| data | official Water 5 fs, 5,000/1,250/1,000 | same |

Config: `configs/dsrt_official_water_5fs_6A_mass_current_only.json`
SHA-256 `5b995743c29cae99c16c50877c6b19570b6c5a485ec7acf087dd80cfe087efbd`.
Run directory: `runs/dsrt_official_water_5fs_6A_mass_current_only/`.

The control keeps both the proposal and refinement heads and all blocks; only
the geometric condition of refinement changes from the proposed future
displacement/velocity relation to the current relation. Parameter count is
unchanged (2,357,616 trainable).

## Training and evaluation status

Completed. Launched 2026-12-08 16:13 CST; paused at epoch 40 and resumed from
`last.pt` on a less contended RTX GPU; finished 2026-12-09. Selected epoch
400 / 250,000 updates by the same VAL endpoint rule. The single TEST read is
recorded as a new exposure.

Training logs:
`logs/dsrt_official_water_5fs_6A_mass_current_only.log` and
`logs/dsrt_official_water_5fs_6A_mass_current_only_resume.log`.

## Endpoint results

| metric | Full | Current-Only | control / full |
|---|---:|---:|---:|
| position RMSE (Å) | 4.5063e-4 | 4.7236e-4 | 1.048 |
| velocity RMSE (Å/fs) | 1.6022e-4 | 1.7678e-4 | 1.103 |
| mass-weighted position RMSE | 4.9521e-4 | 5.1984e-4 | 1.050 |
| mass-weighted velocity RMSE | 1.7753e-4 | 1.9437e-4 | 1.095 |
| COM displacement RMSE (Å) | 7.0917e-5 | 7.5622e-5 | 1.066 |
| COM velocity RMSE (Å/fs) | 2.6788e-5 | 2.8035e-5 | 1.047 |
| motion total-KE RMSE (eV) | 0.007886 | 0.008513 | 1.080 |
| motion translation KE RMSE | 0.002743 | 0.002905 | 1.059 |
| motion rotation KE RMSE | 0.005702 | 0.006126 | 1.074 |
| motion internal KE RMSE | 0.004198 | 0.004727 | 1.126 |

### Proposal versus final

| metric | Full proposal | Full final | Current proposal | Current final |
|---|---:|---:|---:|---:|
| position RMSE (Å) | 1.9577e-3 | 4.5063e-4 | 1.8413e-3 | 4.7236e-4 |
| velocity RMSE (Å/fs) | 6.9683e-4 | 1.6022e-4 | 6.2678e-4 | 1.7678e-4 |
| proposal→final position gain | 77.0% | — | 74.4% | — |
| proposal→final velocity gain | 77.0% | — | 71.8% | — |

The Current-Only proposal is slightly better than the Full proposal, but its
final endpoint is worse and its refinement gain is smaller. The future relation
therefore matters specifically for the refinement stage, not for the proposal.

## Long-time physical comparison

100 ps NVT (20 ps equilibration, same initial state and seed):

| quantity | Full | Current-Only |
|---|---:|---:|
| T (K) | 300.78 ± 17.78 | 300.59 ± 17.86 |
| translation/rotation/internal KE (eV) | 2.350 / 2.358 / 2.670 | 2.273 / 2.355 / 2.758 |
| O–O / O–H / H–H RDF RMSE | 0.0444 / 0.0300 / 0.0276 | 0.0720 / 0.0415 / 0.0393 |
| O D 2–8 ps (Å²/ps) | 0.1371 | 0.0919 |
| 5 ps block D mean ± std | 0.1512 ± 0.0641 | 0.0995 ± 0.0510 |

0.5 ns NVT, two matched initial states:

| state | model | T (K) | trans/rot/int KE (eV) | O–O RDF RMSE | O D 50–400 ps | block D |
|---|---|---:|---|---:|---:|---:|
| val0/seed42 | Full | 300.19 ± 17.75 | 2.343 / 2.368 / 2.629 | 0.0328 | 0.1567 | 0.1476 ± 0.0416 |
| val0/seed42 | Current-Only | 300.30 ± 17.98 | 2.275 / 2.383 / 2.714 | 0.0508 | 0.0924 | 0.1032 ± 0.0170 |
| val600/seed43 | Full | 300.01 ± 17.85 | 2.346 / 2.378 / 2.618 | 0.0326 | 0.1481 | 0.1454 |
| val600/seed43 | Current-Only | 300.13 ± 17.84 | 2.272 / 2.364 / 2.727 | 0.0541 | 0.0944 | 0.1069 ± 0.0179 |

NVE 10 ps (same state, seed 42):

| quantity | Full | Current-Only |
|---|---:|---:|
| mean T (K) | 314.3 ± 18.3 | 324.0 ± 20.1 |
| O–O / O–H / H–H RDF RMSE | 0.0372 / 0.0242 / 0.0316 | 0.0589 / 0.0452 / 0.0375 |

The 10 ps NVT screen is mixed (Current-Only O–O is better, H–H is worse), but
the 100 ps and 0.5 ns results are consistent: removing predicted-future
conditioning degrades the long-time propagator.

### Consistent percentage changes (denominators: Full value)

- Final position RMSE: Current-Only is `(4.7236−4.5063)/4.5063 = +4.8%` worse.
- Final velocity RMSE: `(1.7678−1.6022)/1.6022 = +10.3%` worse.
- Proposal position: `(1.8413−1.9577)/1.9577 = −6.0%` (control better).
- Proposal velocity: `(0.6268−0.6968)/0.6968 = −10.0%` (control better).
- Final improvement over proposal (denominator proposal): Full `77.0%`
  position and `77.0%` velocity; Current-Only `74.4%` and `71.8%`.
- val0 0.5 ns O–O RDF: `(0.0508−0.0328)/0.0328 = +54.9%`; D
  `(0.0924−0.1567)/0.1567 = −41.0%`; block D `−30.1%`.
- val600 0.5 ns O–O RDF: `(0.0541−0.0326)/0.0326 = +66.0%`; D
  `(0.0944−0.1481)/0.1481 = −36.3%`; block D `−26.5%`.
- 100 ps D 2–8 ps: `(0.0919−0.1371)/0.1371 = −33.0%`; O–O RDF
  `(0.0720−0.0444)/0.0444 = +62.2%`.

## Interpretation

- The future relation is not required for the one-step proposal; the control's
  proposal is slightly better.
- It is required for the refinement to produce a physically faithful
  long-time propagator: removing it worsens final endpoint accuracy by
  5–10%, increases long-time O–O RDF RMSE by ~55–66%, reduces D by ~41%
  (0.0924 vs 0.1567 at val0) and the block D by ~30%, and worsens the
  internal-mode/translation balance.
- The effect is not a short-time artifact: it is reproduced at 100 ps and at
  0.5 ns on two independent initial states.
- The full model is still under-diffusive relative to reference MD
  (`0.148–0.157` vs `0.185–0.218 Å²/ps`), but removing dynamic relation
  conditioning moves it substantially farther from the reference.

No architecture, auxiliary loss, energy correction or post-processing change
was introduced.
