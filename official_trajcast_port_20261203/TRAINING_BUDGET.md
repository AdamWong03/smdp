# Lightweight DSRT on official TrajCast Water 5 fs — compute budget

## Model and data

- Preserved Lightweight DSRT (`geometry_gated`, predicted-future relations):
  2,357,616 parameters.
- Official Water 5 fs splits: 5,000 TRAIN / 1,250 VAL / 1,000 TEST, 192 atoms,
  64 H2O, 12.4172 Å cubic cell.
- Graph cutoff 4.5 Å, matching the preserved historical DSRT configuration.
  The published baseline uses 6 Å; this is an explicit, recorded difference.
- Target normalization from the complete official TRAIN split only:
  displacement RMS 0.0575425 Å, update-velocity RMS 0.0130437 Å/fs.

## Recovered optimization recipe

- AdamW, AMSGrad, weight decay 0, peak LR 3e-4, initial LR 1e-5,
  5,000-step warmup then cosine to 1e-5.
- Batch size 8, FP32, gradient clip 10.0.
- Mass-weighted endpoint objective, proposal weight 0.02.
- No energy term, no physical loss, no external correction.
- Validation selection on official VAL endpoint loss; TEST is touched only after
  model selection.

## Measured cost

Smoke run (200 updates, batch 2, same data/model/objective):

- 40.9 s for 200 updates = 0.205 s/update.
- Peak CUDA allocation 0.86 GB.
- One full VAL pass (1,250 frames) took 118 s at batch 2.

Historical Water 5 fs run (same architecture, 4.5 Å self-generated cache):

- 625 updates/epoch, 400 epochs = 250,000 updates.
- 70–83 s per training epoch on the historical GPU.
- 31.7 wall-clock GPU hours including validation/energy diagnostics.

## Explicit budget for the official-data run

- 250,000 optimizer updates (the complete historical cosine schedule).
- 400 epochs at 625 updates/epoch.
- Estimated training time: 8–17 GPU hours at 0.12–0.25 s/update.
- Estimated validation time: 3–7 GPU hours (400 VAL passes, no energy calls).
- **Total budget: 24 GPU hours.** If the run is interrupted, resume from `last.pt`;
  do not silently replace it with a shorter arbitrary limit.
- No hyperparameter sweep. No early termination unless the run is technically
  invalid or the full budget is exhausted.

## 6.0 Å unweighted development run (2026-12-04/05)

- Same 250,000-update schedule, batch 8, FP32, 400 epochs.
- 6 Å graph: 17,236 directed edges on the official test frame; measured peak
  CUDA 7.11 GB; steady training ~0.15 s/update under exclusive GPU.
- Actual training time: 48,535.9 s = **13.48 GPU hours** (within the authorized
  48 GPU-hour development budget).
- Selected epoch 400; VAL position RMSE `4.3598e-4 Å`, velocity
  `1.5527e-4 Å/fs`.
- No continuation or sweep was started from the learning curve.

## 6.0 Å mass-weighted run (2026-12-05/06)

- Same 250,000-update / 400-epoch schedule, batch 8, FP32, seed 20261204.
- Actual: 52,305.7 s = **14.49 GPU hours**, peak 7.11 GB.
- Selected epoch 400; VAL position RMSE `4.5444e-4 Å`, velocity
  `1.6094e-4 Å/fs`; TEST `4.5063e-4 Å`, `1.6022e-4 Å/fs`.
- Within the 24-hour initial budget; no continuation started.
