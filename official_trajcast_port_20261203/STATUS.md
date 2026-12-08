# Project status — 2026-12-08

## Complete

- Frozen primary candidate: 6 Å mass-weighted Lightweight DSRT,
  `runs/dsrt_official_water_5fs_6A_mass/best.pt`, 2,357,616 trainable
  parameters, selected epoch 400 / 250,000 updates, 14.53 GPU h.
- Endpoint TEST (single frozen read): pos RMSE `4.5063e-4 Å`, vel RMSE
  `1.6022e-4 Å/fs`; 4.49×/3.18× behind published. Corrected all-molecule COM
  d/v RMSE `7.092e-5 Å` / `2.679e-5 Å/fs` (2.65×/2.32× published); best DSRT
  COM/motion errors.
- 2.5 ns NVT completed as 1.4318 ns continuous + 0.2127 ns + 0.8555 ns restart
  segments (500,001 unique frames, 250 ps equilibration removed). Stable:
  T `300.44 ± 17.84 K` (3N−6), KE `2.325/2.363/2.646 eV`, O–O RDF RMSE
  `0.040`, VDOS overlap 0.967 H / 0.981 O.
- Corrected 3D diffusion: 1–10 ps `0.1327`, 50–400 ps `0.1357`, 1000–2250 ps
  `0.1608`, 22 × 100 ps block mean `0.1285 ± 0.0189 Å²/ps`. Under-diffusive
  relative to source MD `0.1845` / source TC `0.2175`.
- Diffusion discrepancy closed: the old ~3× was per-component MSD divided by
  the 3D factor 6. Published checkpoint corrected D is 0.203 (main protocol)
  and 0.240–0.247 (paper-matched A/B), bracketing the source range.
- Published-checkpoint protocol A/B complete (`PROTOCOL_AB.md`): 3N−3 and no
  angular removal raise published D by ~20%; Gaussian vs stored initial
  velocities change it by ~5%.
- Paper-matched 100 ps control of the frozen DSRT complete
  (`LONG_TIME_6A_MASS.md`): D `0.1379` (1–10 ps), block mean
  `0.1423 ± 0.0549`; confirms the DSRT under-diffusion is a model property.
- Corrected code and results pushed to GitHub at commit `b642164` on
  `research/official-trajcast-port-20261203`.

## In progress

- Parameter-matched Current-Only control (`CURRENT_ONLY_CONTROL.md`), launched
  2026-12-08 16:13 CST, paused at epoch 40 and resumed from `last.pt` on an RTX
  GPU. Same seed, 250k updates, mass-weighted objective, 6 Å cutoff, selection
  and physical protocols; only `relation_conditioning` changed. Training is
  past epoch 46; ETA remains compute-contention dependent.
- A detached pipeline (`code/run_current_only_eval.sh`) will run endpoint
  extraction (including proposal errors and corrected COM), 10 ps NVT/NVE,
  100 ps NVT, 0.5 ns NVT at VAL frame 0/seed 42 and VAL frame 600/seed 43, and
  corrected RDF/MSD/VDOS/source comparisons when training finishes.
- Second independent 2.5 ns Full trajectory from VAL frame 600/seed 43 is
  running (`results/long_6A_mass_val600_2p5ns/`).
- Official Quartz 30 fs Full training was launched, paused after epoch 8, and
  resumed from `last.pt`; it is past epoch 14. Official cache, published
  baseline and reference RDF are in place.
- Proposal→final refinement removes ~77% of the proposal position/velocity
  error on the Full Water model (`MECHANISM_ANALYSIS.md`).

## Claim boundary

- The 6 Å mass model is a genuine long-time-stable DSRT variant, not a
  reference-accurate replacement for published TrajCast.
- Remaining limitations: 4.5×/3.2× endpoint gap, persistent ~0.25 eV
  internal-mode/equipartition offset, and ~30–40% under-diffusion.
- The 2.5 ns run is one initial state; val600 0.5 ns is the independent second
  state. A full 2.5 ns independent-state replication is still needed for a
  paper claim.
- TEST exposure: published and 4.5 Å earlier; 6 Å unweighted earlier; 6 Å mass
  once after VAL selection; Current-Only will read TEST once after VAL
  selection. No TEST-guided tuning.
