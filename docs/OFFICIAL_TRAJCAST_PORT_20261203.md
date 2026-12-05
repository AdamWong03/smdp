# Official TrajCast Water 5 fs port — 2026-12-03/04

Full experiment: `official_trajcast_port_20261203/`.

## Outcome

- **Positive control established.** The published Water 5 fs checkpoint,
  evaluated with the pinned official implementation, reproduces the published
  seed-3 TEST row exactly: displacement RMSE `1.0033e-4 Å`, velocity RMSE
  `5.0445e-5 Å/fs`. The official Forecast+CSVR engine gives a 300 K NVT
  ensemble with the correct 17.8 K canonical fluctuation.
- **Lightweight DSRT is not competitive on endpoint prediction.** 2,357,616
  parameters, 250,000 updates, official TRAIN/VAL, frozen TEST:
  displacement RMSE `7.035e-4 Å`, velocity RMSE `2.507e-4 Å/fs` — 7.0× and
  5.0× worse than published. H dominates the error.
- **NVT structure is competitive in two matched 10 ps seeds.** Two-seed mean
  RDF RMSE `0.030/0.020/0.018` (O–O/O–H/H–H) vs published `0.046/0.026/0.025`.
  Kinetic partition is slightly closer to the reference for the published
  model; VDOS is indistinguishable.
- **NVE is invalid for both.** Published heats to ~353 K; DSRT cools to ~231 K
  by 10 ps. A strong NVT thermostat masks the DSRT dissipation.
- **Cost is split.** Model-only forward is 7.7× faster and uses 19× less peak
  memory, but full-step rollout is only ~1.1× faster because neighbor-list
  rebuilding dominates at 192 atoms.
- **Decision:** NO-GO for claiming the lightweight DSRT as a competitive
  official-data propagator. Current-Only not run; genuine-midpoint candidate
  deferred because the official release has only endpoint pairs.

## Key provenance finding

Official splits are temperature-matched near 300 K. The historical
self-generated SPC/Fw splits are not: TRAIN replicas 296.8/292.1/287.3 K,
VAL 278.4 K, TEST 277.4 K. They also differ in H–O–H angle (~109.1° official
vs ~107.6–107.8° self). Historical numbers remain evidence, not a matched
control.

## Artifacts

- `OFFICIAL_ENVIRONMENT.md`, `OFFICIAL_DATA_PROVENANCE.md`, `MODEL_PORT.md`,
  `TRAINING_BUDGET.md`, `RESULTS.md`, `RESEARCH_DECISION.md`.
- `runs/history.jsonl`, `runs/test_metrics.json`, `runs/status.json`.
- Endpoint, NVT/NVE, VDOS, physical-comparison and timing JSON in `results/`.
- Large checkpoints/caches/trajectories are referenced with SHA-256 in
  `LARGE_ARTIFACTS.json`.

## Update — 6.0 Å unweighted development candidate (2026-12-05)

- Same 2,357,616-parameter DSRT, 6.0 Å graph, ordinary unweighted TRAIN-RMS
  Cartesian endpoint objective, 250k updates, 13.48 GPU hours.
- TEST: position RMSE `4.323e-4 Å`, velocity `1.545e-4 Å/fs`; 38% better than
  the 4.5 Å mass-weighted model, still 4.31×/3.06× behind published.
- 10 ps NVE is much more stable than both prior models (`309.5 K` mean,
  `~303.8 K` last 2 ps; published heats to `~361.5 K`). 10 ps NVT is stable
  but structurally worse than published.
- 100 ps NVT (20 ps thermalization) fails equipartition: internal kinetic
  energy rises to `3.34 eV`, translation falls to `1.93 eV`, O–O RDF RMSE
  `0.159`; published remains stable (`2.503/2.464/2.397 eV`, O–O RMSE
  `0.022`). The frozen 4.5 Å mass-weighted DSRT also passes the same screen
  (`2.536/2.402/2.402 eV`, O–O RMSE `0.0247`). The failure is therefore
  configuration-dependent, not generic to DSRT; cutoff-vs-loss attribution is
  unresolved and that formal ablation was not launched.
- Timing, same 6 Å input: model-only `11.0×` faster native / `2.38×` faster
  matched FP64; full Forecast step `12.9×` faster native / `2.80×` matched
  FP64.
- Decision: development GO for 6 Å unweighted as the best DSRT baseline;
  NO-GO for a production/physical-accuracy claim. No new architecture or
  method family. Full detail: `DEVELOPMENT_6A.md`.
