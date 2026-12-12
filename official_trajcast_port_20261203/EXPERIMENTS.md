# Experiment registry

Status as of 2026-12-08. Checkpoints and trajectories remain at the paths in
`LARGE_ARTIFACTS.json`; all reported D values are corrected 3D values.

## Water (official 5 fs dataset, 192 atoms)

| id | model / protocol | training | physical evaluation | status |
|---|---|---|---|---|
| W1 | DSRT 4.5 Å mass, 5 fs | 250k updates | 10 ps NVT/NVE, 100 ps NVT, 0.5 ns × 2 states | failed at 220–270 ps (val0), 270–320 ps (val600) |
| W2 | DSRT 6 Å unweighted, 5 fs | 250k | 10 ps NVT/NVE, 100 ps NVT | failed 100 ps NVT equipartition |
| W3 | **DSRT 6 Å mass, 5 fs (primary)** | 250k, 14.53 GPU h | 10 ps NVT/NVE, 100 ps, 0.5 ns × 2, **2.5 ns** | stable 2.25 ns production; under-diffusive |
| W4 | published TrajCast 5 fs | — | 100 ps main, 100 ps protocol A/B, 0.5 ns | stable; D 0.203–0.251 |
| W5 | DSRT 6 Å mass, paper protocol A | — | 100 ps | D 0.1379, structure/VDOS consistent |
| W6 | DSRT 6 Å mass, val600 seed 43, 2.5 ns | — | 2.5 ns | complete; stable, D 0.1278 ± 0.0233 block |
| W7 | Current-Only control, 6 Å mass | 250k, same seed/budget | endpoint + 10 ps NVT/NVE + 100 ps + 0.5 ns | complete; worse endpoint and long-time physics |

## Quartz (official 30 fs dataset, 162 atoms)

| id | model / protocol | status |
|---|---|---|
| Q0 | published TrajCast quartz checkpoint | endpoint TEST evaluated (pos RMSE 1.791e-3 Å, vel 1.446e-4 Å/fs) |
| Q1 | DSRT 4.5 Å mass, 30 fs | complete; TEST pos 2.122e-3 Å, vel 1.402e-4 Å/fs |
| Q2 | DSRT long-time 15 ns NVT | 100 fs Tdamp val0 fails at 8.7 ns; 75 fs Tdamp val0 stable 15 ns; 75 fs Tdamp val600 fails <0.3 ns |
| Q3 | Quartz RDF/VDOS/energy/stability analysis | 75 fs Tdamp: val0 stable 15 ns, val900 stable 1 ns; val300/val600 fail ~0.2 ns; robustness unresolved |

## Analysis and control experiments

| id | purpose | status |
|---|---|---|
| A1 | 3D MSD correction (`msd_3d`) | complete, regression-tested |
| A2 | single-frame multi-molecule COM fix | complete, regression-tested |
| A3 | endpoint metrics recomputation | complete for W1–W4 |
| A4 | paper-protocol A/B on published checkpoint | complete |
| A5 | Current-Only paired physical comparison | complete |
| A6 | efficiency and scaling | complete for 192 atoms; larger-system scaling pending |

## Data provenance

- Water: official HF `trajcast.datasets-arxiv2025`, revision recorded in
  `OFFICIAL_DATA_PROVENANCE.md`.
- Quartz: official HF revision `71cdd22807033010bd0d7a852b84520763822e44`;
  SHA-256 train/val/test
  `6d7a34a1…9507`, `fcd95e8c…cc60`, `c099d1c9…f404`.
- Published checkpoints: HF `trajcast.models-arxiv2025` revision `621f593`.
