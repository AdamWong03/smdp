# ROUND13_STAGE2_REPORT

Round 13 Stage 2 — P0 vs P3 lossless continuation 25k→100k and 100 ps matched dynamics validation. Execution date 2026-12-22/23 CST; branch `research/official-trajcast-port-20261203`; starting commit `c63f2fb940c968d66da32ab85e02632272d4f483`.

## 0. Scope, preflight gate, and strict preservation

- **Only P0 and P3 × seed1/seed2 continued.** P1/P2 lines were paused and untouched. No architecture, loss, parameterization, precision, optimizer, batch size or data changes; no angular/SH modules or new losses. Exactly 4 × 75,000 = **300,000 added optimizer steps** (25,000→100,000 each) under the original 100,000-step warmup-cosine schedule ending at LR `1e-5`.
- **Stage-1 protection:** Stage-1 `stage1_final.pt`, `epoch_0020.pt`, Stage-1 `best.pt`, reports/results/configs were read-only and verified unchanged by post-training audit (`protected_stage1_hashes`). Stage-2 checkpoints are isolated in `runs/round13_stage2_<line>/`; new outputs in `results/round13_stage2/`.
- **0-step preflight (`results/round13_stage2/preflight_resume_audit.json`):**

| Line | Stage1_final SHA match LARGE_ARTIFACTS | α / β | optimizer_steps | scheduler.last_epoch | total scheduler | LR loaded | LR reported 12dp | PASS |
|---|---|---|---:|---:|---:|---:|---:|---|
| P0_seed1 | True | 1 / 1 | 25000 | 25000 | 100000 | 0.000263534058485 | 0.000263534058 | True |
| P0_seed2 | True | 1 / 1 | 25000 | 25000 | 100000 | 0.000263534058485 | 0.000263534058 | True |
| P3_seed1 | True | 0.611736306101 / 0.176769874005 | 25000 | 25000 | 100000 | 0.000263534058485 | 0.000263534058 | True |
| P3_seed2 | True | 0.611736306101 / 0.176769874005 | 25000 | 25000 | 100000 | 0.000263534058485 | 0.000263534058 | True |

- Preflight overall PASS=`True` errors=0; exact LR at 25,000 = `0.0002635340584848` = reported `0.000263534058` (12 dp); P3 frozen α=`0.611736306101146`, β=`0.176769874004713`; s_q=`0.05754248797893524`, s_v=`0.013043714687228203`, mass scales `[0.07221529632806778, 0.015784917399287224]` identical to Stage 1.

## 1. Continuation training, full 0–100k curves, and snapshots

| Line | Variant | Seed | Optimizer steps | Added steps | Best step | Best VAL selection loss | Final VAL pos (Å) | Final VAL vel (Å/fs) | Final LR | Stage2 elapsed (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0_seed1 | P0 | seed1 | 100000 | 75000 | 100000 | 2.215090e-04 | 6.5505e-04 | 2.3093e-04 | 1.0e-05 | 212.1 |
| P0_seed2 | P0 | seed2 | 100000 | 75000 | 100000 | 2.117600e-04 | 6.3599e-04 | 2.2644e-04 | 1.0e-05 | 332.7 |
| P3_seed1 | P3 | seed1 | 100000 | 75000 | 100000 | 2.294160e-04 | 6.6590e-04 | 2.3512e-04 | 1.0e-05 | 212.1 |
| P3_seed2 | P3 | seed2 | 100000 | 75000 | 100000 | 2.073789e-04 | 6.3774e-04 | 2.2286e-04 | 1.0e-05 | 332.7 |

- Required fixed snapshots `40k, 60k, 80k, 90k, 95k, 100k` plus `stage2_best.pt` and `stage2_final.pt` exist with full model/optimizer/scheduler/RNG state; post-training audit PASS=`True`, total added steps=`300000`/300000, errors=0.
- Full 0–100k curve = Stage-1 0–25k + Stage-2 25k–100k evaluated every 2,500 steps on VAL1250 (80 rows per line total), with H/O RMSE and gradient stats; no NaN/Inf in any interval.

**Full curve at selected steps (seed mean in 10⁻³; Pos / Vel; H/O in CSV):**

| Step | P0 pos | P0 vel | P3 pos | P3 vel | P3−P0 pos % | P3−P0 vel % |
|---:|---:|---:|---:|---:|---:|---:|
| 25000 | 1.244 | 0.388 | 1.069 | 0.356 | +14.08% | +8.37% |
| 40000 | 0.833 | 0.295 | 0.847 | 0.279 | -1.68% | +5.58% |
| 60000 | 0.700 | 0.248 | 0.703 | 0.244 | -0.42% | +1.84% |
| 80000 | 0.658 | 0.233 | 0.661 | 0.232 | -0.37% | +0.17% |
| 90000 | 0.648 | 0.230 | 0.654 | 0.230 | -0.94% | -0.05% |
| 95000 | 0.647 | 0.229 | 0.653 | 0.229 | -0.92% | -0.06% |
| 100000 | 0.646 | 0.229 | 0.652 | 0.229 | -0.98% | -0.14% |

## 2. Node evolution diagnostics (40k, 60k, 80k, 100k, stage2_best)

Primary RMSE = global sqrt(mean atom-component MSE). Node `stage2_best` uses each line's all-run VAL1250 best step (actual step listed in tables); `100k` uses exact step 100,000.

**VAL1250 & TEST1000 endpoint metrics, seed mean P0 → P3 (and P3 relative improvement, positive better):**

| Split | Node | P0 pos | P3 pos | Pos % | P0 vel | P3 vel | Vel % | P0 Hpos | P3 Hpos | Hpos % | P0 Opos | P3 Opos | Opos % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 40k | 8.3312e-04 | 8.4710e-04 | -1.68% | 2.9524e-04 | 2.7877e-04 | +5.58% | 1.0106e-03 | 1.0307e-03 | -1.99% | 1.9837e-04 | 1.6638e-04 | +16.13% |
| val | 60k | 6.9989e-04 | 7.0282e-04 | -0.42% | 2.4832e-04 | 2.4374e-04 | +1.84% | 8.5103e-04 | 8.5479e-04 | -0.44% | 1.4499e-04 | 1.4325e-04 | +1.20% |
| val | 80k | 6.5817e-04 | 6.6063e-04 | -0.37% | 2.3266e-04 | 2.3227e-04 | +0.17% | 8.0041e-04 | 8.0354e-04 | -0.39% | 1.3512e-04 | 1.3398e-04 | +0.85% |
| val | 100k | 6.4552e-04 | 6.5182e-04 | -0.98% | 2.2868e-04 | 2.2899e-04 | -0.14% | 7.8504e-04 | 7.9289e-04 | -1.00% | 1.3234e-04 | 1.3133e-04 | +0.77% |
| val | best | 6.4552e-04 | 6.5182e-04 | -0.98% | 2.2868e-04 | 2.2899e-04 | -0.14% | 7.8504e-04 | 7.9289e-04 | -1.00% | 1.3234e-04 | 1.3133e-04 | +0.77% |
| test | 40k | 8.3088e-04 | 8.4539e-04 | -1.75% | 2.9557e-04 | 2.7988e-04 | +5.31% | 1.0078e-03 | 1.0286e-03 | -2.07% | 1.9842e-04 | 1.6628e-04 | +16.20% |
| test | 60k | 6.9802e-04 | 7.0256e-04 | -0.65% | 2.4831e-04 | 2.4506e-04 | +1.31% | 8.4877e-04 | 8.5446e-04 | -0.67% | 1.4443e-04 | 1.4333e-04 | +0.76% |
| test | 80k | 6.5574e-04 | 6.6025e-04 | -0.69% | 2.3229e-04 | 2.3354e-04 | -0.54% | 7.9745e-04 | 8.0307e-04 | -0.70% | 1.3462e-04 | 1.3393e-04 | +0.51% |
| test | 100k | 6.4335e-04 | 6.5146e-04 | -1.26% | 2.2837e-04 | 2.3022e-04 | -0.81% | 7.8239e-04 | 7.9245e-04 | -1.29% | 1.3195e-04 | 1.3124e-04 | +0.54% |
| test | best | 6.4335e-04 | 6.5146e-04 | -1.26% | 2.2837e-04 | 2.3022e-04 | -0.81% | 7.8239e-04 | 7.9245e-04 | -1.29% | 1.3195e-04 | 1.3124e-04 | +0.54% |

**P3 vs P0 paired-frame bootstrap by seed (2000 resamples; seed-level relative improvement and 95% CI) — 100k and stage2_best:**

| Node | Split | Metric | Seed1 rel % | Seed1 95% CI | Seed2 rel % | Seed2 95% CI | Both seeds pass ≥2%+CI |
|---|---|---|---:|---|---:|---|---|
| 100k | val | position_RMSE_A | -1.66% | [-1.99%, -1.34%] | -0.27% | [-0.62%, +0.07%] | False |
| 100k | val | velocity_RMSE_A_fs | -1.82% | [-2.07%, -1.53%] | +1.58% | [+1.22%, +1.95%] | False |
| 100k | val | H_position_RMSE_A | -1.65% | [-1.99%, -1.32%] | -0.33% | [-0.68%, +0.02%] | False |
| 100k | val | O_position_RMSE_A | -2.29% | [-2.71%, -1.87%] | +3.92% | [+3.49%, +4.36%] | False |
| 100k | test | position_RMSE_A | -1.87% | [-2.31%, -1.48%] | -0.63% | [-1.02%, -0.25%] | False |
| 100k | test | velocity_RMSE_A_fs | -2.58% | [-2.89%, -2.30%] | +1.01% | [+0.67%, +1.42%] | False |
| 100k | test | H_position_RMSE_A | -1.86% | [-2.30%, -1.46%] | -0.69% | [-1.08%, -0.31%] | False |
| 100k | test | O_position_RMSE_A | -2.78% | [-3.36%, -2.23%] | +3.97% | [+3.54%, +4.42%] | False |
| best | val | position_RMSE_A | -1.66% | [-1.99%, -1.34%] | -0.27% | [-0.60%, +0.09%] | False |
| best | val | velocity_RMSE_A_fs | -1.82% | [-2.08%, -1.55%] | +1.58% | [+1.22%, +1.96%] | False |
| best | val | H_position_RMSE_A | -1.65% | [-1.98%, -1.33%] | -0.33% | [-0.67%, +0.04%] | False |
| best | val | O_position_RMSE_A | -2.29% | [-2.73%, -1.87%] | +3.92% | [+3.48%, +4.37%] | False |
| best | test | position_RMSE_A | -1.87% | [-2.30%, -1.47%] | -0.63% | [-1.03%, -0.25%] | False |
| best | test | velocity_RMSE_A_fs | -2.58% | [-2.87%, -2.30%] | +1.01% | [+0.67%, +1.40%] | False |
| best | test | H_position_RMSE_A | -1.86% | [-2.30%, -1.46%] | -0.69% | [-1.10%, -0.32%] | False |
| best | test | O_position_RMSE_A | -2.78% | [-3.32%, -2.25%] | +3.97% | [+3.53%, +4.41%] | False |

Full per-node/per-metric bootstrap results are in `p3_vs_p0_significance_by_seed.csv` and `p3_vs_p0_significance_summary.csv`.

**Annealing-tail robustness (90k/95k/100k VAL1250 three-point mean):**

| Metric | Seed1 P3 improvement | Seed2 P3 improvement | Seed mean | Both positive |
|---|---:|---:|---:|---|
| val_pos_RMSE_A | -1.68% | -0.20% | -0.94% | False |
| val_vel_RMSE_A_fs | -1.81% | +1.68% | -0.07% | False |
| val_H_pos_RMSE_A | -1.67% | -0.26% | -0.96% | False |
| val_O_pos_RMSE_A | -2.29% | +4.19% | +0.95% | False |
| val_H_vel_RMSE_A_fs | -1.89% | +1.64% | -0.13% | False |
| val_O_vel_RMSE_A_fs | +3.72% | +4.34% | +4.03% | True |

### 2.1 Molecular geometry / kinetics and Proposal–Refinement at 100k and stage2_best

| Node | Metric | P0 seed mean | P3 seed mean | P3 vs P0 |
|---|---|---:|---:|---:|
| 100k | O–H bond RMSE Å | 0.000676165 | 0.000661609 | +2.15% |
| 100k | H–O–H angle RMSE ° | 0.0730499 | 0.0741847 | -1.55% |
| 100k | COM displacement RMSE Å | 0.000187943 | 0.0001856 | +1.25% |
| 100k | Orientation error ° | 0.196033 | 0.203589 | -3.85% |
| 100k | Disp trans RMS Å | 0.000187943 | 0.0001856 | +1.25% |
| 100k | Disp rot RMS Å | 0.000762495 | 0.000777282 | -1.94% |
| 100k | Disp internal RMS Å | 0.00077162 | 0.000770826 | +0.10% |
| 100k | Vel trans RMS Å/fs | 6.84546e-05 | 6.44748e-05 | +5.81% |
| 100k | Vel rot tangential RMS Å/fs | 0.000285354 | 0.000289198 | -1.35% |
| 100k | Vel internal RMS Å/fs | 0.000258949 | 0.000255893 | +1.18% |
| 100k | KE internal MAE/molecule eV | 0.000574907 | 0.000568198 | +1.17% |
| 100k | KE total MAE/molecule eV | 0.000973242 | 0.000968378 | +0.50% |
| best | O–H bond RMSE Å | 0.000676165 | 0.000661609 | +2.15% |
| best | H–O–H angle RMSE ° | 0.0730499 | 0.0741847 | -1.55% |
| best | COM displacement RMSE Å | 0.000187943 | 0.0001856 | +1.25% |
| best | Orientation error ° | 0.196033 | 0.203589 | -3.85% |
| best | Disp trans RMS Å | 0.000187943 | 0.0001856 | +1.25% |
| best | Disp rot RMS Å | 0.000762495 | 0.000777282 | -1.94% |
| best | Disp internal RMS Å | 0.00077162 | 0.000770826 | +0.10% |
| best | Vel trans RMS Å/fs | 6.84546e-05 | 6.44748e-05 | +5.81% |
| best | Vel rot tangential RMS Å/fs | 0.000285354 | 0.000289198 | -1.35% |
| best | Vel internal RMS Å/fs | 0.000258949 | 0.000255893 | +1.18% |
| best | KE internal MAE/molecule eV | 0.000574907 | 0.000568198 | +1.17% |
| best | KE total MAE/molecule eV | 0.000973242 | 0.000968378 | +0.50% |

**Proposal/refinement (VAL and TEST seed mean, node 100k):**

| Variant | Split | Prop pos (Å) | Prop vel (Å/fs) | Gain pos | Gain vel | Gain Hpos/Opos | Cos corr pos/vel | Corr/error ratio pos/vel |
|---|---|---:|---:|---:|---:|---|---|---|
| P0 | val | 3.4751e-03 | 1.0541e-03 | 0.9654 | 0.9529 | 0.9656 / 0.9373 | 0.9826 / 0.9762 | 0.9807 / 0.9746 |
| P0 | test | 3.4173e-03 | 1.0363e-03 | 0.9645 | 0.9514 | 0.9647 / 0.9358 | 0.9821 / 0.9754 | 0.9808 / 0.9748 |
| P3 | val | 3.2035e-03 | 1.0048e-03 | 0.9586 | 0.9481 | 0.9589 / 0.9118 | 0.9791 / 0.9737 | 0.9772 / 0.9721 |
| P3 | test | 3.1498e-03 | 9.8813e-04 | 0.9572 | 0.9457 | 0.9575 / 0.9101 | 0.9784 / 0.9725 | 0.9780 / 0.9712 |

### 2.2 Collective module across nodes (VAL1250; seed values and gap)

| Variant | Node | Seed1 relS | Seed2 relS | Gap seed1−seed2 | Mean ΔPos with−without collective (Å) | Mean ΔVel with−without (Å/fs) |
|---|---|---:|---:|---:|---:|---:|
| P0 | 40k | 0.05526 | 0.06266 | -0.00740 | -4.854e-04 | -1.827e-04 |
| P0 | 60k | 0.04505 | 0.05782 | -0.01277 | -3.660e-04 | -1.570e-04 |
| P0 | 80k | 0.04132 | 0.05577 | -0.01445 | -3.416e-04 | -1.528e-04 |
| P0 | 100k | 0.04041 | 0.05527 | -0.01485 | -3.450e-04 | -1.541e-04 |
| P0 | best | 0.04041 | 0.05527 | -0.01485 | -3.450e-04 | -1.541e-04 |
| P3 | 40k | 0.05334 | 0.06432 | -0.01099 | -3.309e-04 | -1.566e-04 |
| P3 | 60k | 0.04522 | 0.05814 | -0.01292 | -3.294e-04 | -1.518e-04 |
| P3 | 80k | 0.04166 | 0.05562 | -0.01396 | -3.043e-04 | -1.408e-04 |
| P3 | 100k | 0.04072 | 0.05499 | -0.01428 | -2.991e-04 | -1.379e-04 |
| P3 | best | 0.04072 | 0.05499 | -0.01428 | -2.991e-04 | -1.379e-04 |

### 2.3 640 fs NVE short rollouts across nodes (16 fixed VAL configs)

| Line | Node | Finite 16/16 | Max OH Å | OH>1.3 K events | Nearest-O events | Paired ΔKE_int vs Official mean±SD (eV) | 95% CI | Final T mean K |
|---|---|---|---:|---:|---:|---|---|---:|
| P0_seed1 | 40k | True | 1.1583 | 0 | 0 | +0.2970 ± 0.2453 | [+0.1860, +0.4180] | 325.6 |
| P0_seed1 | 60k | True | 1.1653 | 0 | 0 | +0.1888 ± 0.3317 | [+0.0167, +0.3510] | 292.4 |
| P0_seed1 | 80k | True | 1.1738 | 0 | 0 | +0.2427 ± 0.3777 | [+0.0658, +0.4366] | 303.1 |
| P0_seed1 | 100k | True | 1.1754 | 0 | 0 | +0.1929 ± 0.3438 | [+0.0424, +0.3609] | 303.5 |
| P0_seed1 | best | True | 1.1754 | 0 | 0 | +0.1932 ± 0.3436 | [+0.0428, +0.3613] | 303.5 |
| P0_seed2 | 40k | True | 1.1660 | 0 | 0 | -0.0665 ± 0.2352 | [-0.1875, +0.0371] | 354.7 |
| P0_seed2 | 60k | True | 1.1683 | 0 | 0 | +0.2347 ± 0.3686 | [+0.0598, +0.4155] | 290.9 |
| P0_seed2 | 80k | True | 1.1579 | 0 | 0 | +0.5742 ± 0.2858 | [+0.4445, +0.7134] | 333.1 |
| P0_seed2 | 100k | True | 1.1540 | 0 | 0 | +0.2825 ± 0.3335 | [+0.1278, +0.4461] | 315.9 |
| P0_seed2 | best | True | 1.1540 | 0 | 0 | +0.2826 ± 0.3334 | [+0.1278, +0.4457] | 315.9 |
| P3_seed1 | 40k | True | 1.1567 | 0 | 0 | +0.6889 ± 0.3577 | [+0.5202, +0.8587] | 340.3 |
| P3_seed1 | 60k | True | 1.1660 | 0 | 0 | +0.6647 ± 0.3537 | [+0.5115, +0.8459] | 336.7 |
| P3_seed1 | 80k | True | 1.1495 | 0 | 0 | +0.1884 ± 0.3254 | [+0.0400, +0.3452] | 307.9 |
| P3_seed1 | 100k | True | 1.1494 | 0 | 0 | +0.0008 ± 0.3365 | [-0.1606, +0.1538] | 296.2 |
| P3_seed1 | best | True | 1.1494 | 0 | 0 | +0.0007 ± 0.3364 | [-0.1607, +0.1538] | 296.2 |
| P3_seed2 | 40k | True | 1.1702 | 0 | 0 | -0.0193 ± 0.3029 | [-0.1734, +0.1268] | 307.1 |
| P3_seed2 | 60k | True | 1.1679 | 0 | 0 | +0.4668 ± 0.4137 | [+0.2735, +0.6772] | 330.7 |
| P3_seed2 | 80k | True | 1.1578 | 0 | 0 | +0.3493 ± 0.4062 | [+0.1639, +0.5477] | 329.0 |
| P3_seed2 | 100k | True | 1.1573 | 0 | 0 | +0.1327 ± 0.3809 | [-0.0474, +0.3316] | 303.1 |
| P3_seed2 | best | True | 1.1574 | 0 | 0 | +0.1328 ± 0.3808 | [-0.0474, +0.3318] | 303.1 |

**Short-rollout seed gaps at 100k and stage2_best:**

| Variant | Node | Seed1 mean ΔKE_int (eV) | Seed2 mean ΔKE_int (eV) | Seed1−Seed2 (eV) |
|---|---|---:|---:|---:|
| P0 | 100k | +0.1929 | +0.2825 | -0.0895 |
| P0 | best | +0.1932 | +0.2826 | -0.0894 |
| P3 | 100k | +0.0008 | +0.1327 | -0.1319 |
| P3 | best | +0.0007 | +0.1328 | -0.1321 |

## 3. 100 ps matched NVT simulations (VAL0 / VAL600) at stage2_best

Protocol identical to Round 11 matched Official: 5 fs step, 20,000 steps = 100 ps, NVT CSVR Tdamp 50 fs, target 300 K, seed 42, extra_dof 6, linear momentum every 1 step, angular every 100, write every step. Analyses use 20 ps thermalization (production 20–100 ps); COM MSD fit 10–60 ps on 0.1 ps sampled positions; D_REF=0.189463±0.029100 Å²/ps (formal 192-atom 2.5 ns Reference MD); Official 100 ps values are analyzed from first 100 ps of existing Round-11 matched 500 ps trajectories under the same protocol.

**Dynamics/structure (all 8 Stage-2 runs + Official + Reference MD):**

| Model/Line | State | Best step | D (Å²/ps) | D err vs ref | D diff vs Official same state | D rel vs ref % | RDF O–O/O–H vs RefMD | RDF O–O vs Official snap | Max OH Å | OH>1.3 frames | Nearest-O events | First sustained exchange ps | Rot corr 1 ps | Rot integral 0–20 ps |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| P0_seed1 | 0 | 100000 | 0.0068 | -0.1826 | -0.17614893921505398 | -96.4% | 0.2560/0.1438 | 0.2512 | 1.2033156874449 | 0 | 0 |  | 0.9175527835137715 | 16.79871328020669 |
| P0_seed1 | 600 | 100000 | 0.0266 | -0.1629 | -0.1910778288578509 | -86.0% | 0.1949/0.1162 | 0.1911 | 1.1885482295652399 | 0 | 0 |  | 0.9011743800988989 | 14.960927537411047 |
| P0_seed2 | 0 | 100000 | 0.0599 | -0.1296 | -0.1230695175149441 | -68.4% | 0.1019/0.0596 | 0.0967 | 1.1685332659321992 | 0 | 0 |  | 0.8225468303218543 | 9.255170723248828 |
| P0_seed2 | 600 | 100000 | 0.0948 | -0.0946 | -0.12285017162316726 | -49.9% | 0.0807/0.0486 | 0.0753 | 1.18329790998821 | 0 | 0 |  | 0.7939854625011586 | 7.500952125857699 |
| P3_seed1 | 0 | 100000 | 0.1346 | -0.0549 | -0.048392052466169316 | -29.0% | 0.0574/0.0371 | 0.0493 | 1.1671876812998516 | 0 | 0 |  | 0.7656785482633263 | 6.154127434567753 |
| P3_seed1 | 600 | 100000 | 0.1568 | -0.0327 | -0.06090021111709387 | -17.2% | 0.0357/0.0282 | 0.0294 | 1.1690640820412121 | 0 | 0 |  | 0.7418059198272441 | 5.560042978730822 |
| P3_seed2 | 0 | 100000 | 0.0670 | -0.1225 | -0.11597560940295816 | -64.6% | 0.1210/0.0738 | 0.1163 | 1.1833515148972502 | 0 | 0 |  | 0.8388705533465267 | 9.680926673285375 |
| P3_seed2 | 600 | 100000 | 0.0824 | -0.1071 | -0.13531294202914468 | -56.5% | 0.0990/0.0613 | 0.0950 | 1.215494280988656 | 0 | 0 |  | 0.8159653781643964 | 8.595177993550639 |
| official_val0 | 0 |  | 0.1830 | -0.0065 |  | -3.4% | 0.0317/0.0196 | 0.0314 | 1.1538343791172883 | 0 | 0 |  | 0.6865268477820826 | 3.808530958415086 |
| official_val600 | 600 |  | 0.2177 | +0.0282 |  | +14.9% | 0.0341/0.0195 | 0.0333 | 1.187525664893087 | 0 | 0 |  | 0.6876114950632575 | 3.9248008767385887 |
| reference_MD_192 | reference |  | 0.1895 | +0.0000 |  | +0.0% | 0.0000/0.0000 | — | 1.1335780030380551 | 0 | 0 |  | 0.7383686554088265 | 5.076859012895733 |

**Energetics (mean production 20–100 ps):**

| Model/Line | State | T prod mean±SD (K) | KE trans/rot/int/total (eV) | T_eff trans/rot/int/total (K) | ΔKE int vs source MD (eV) | ΔKE total vs source MD (eV) |
|---|---|---|---|---|---:|---:|
| P0_seed1 | 0 | 303.64 ± 17.80 | 1.7957 / 2.1531 / 3.5175 / 7.4663 | 217.1 / 260.3 / 425.2 / 304.0 | +1.1195 | +0.1273 |
| P0_seed1 | 600 | 303.39 ± 17.94 | 1.8387 / 2.2234 / 3.4167 / 7.4788 | 222.3 / 268.8 / 413.0 / 304.5 | +1.0187 | +0.1398 |
| P0_seed2 | 0 | 303.01 ± 17.76 | 2.0760 / 2.4769 / 2.8719 / 7.4249 | 251.0 / 299.4 / 347.2 / 302.3 | +0.4739 | +0.0859 |
| P0_seed2 | 600 | 302.82 ± 17.72 | 2.1730 / 2.4742 / 2.8031 / 7.4503 | 262.7 / 299.1 / 338.8 / 303.4 | +0.4051 | +0.1113 |
| P3_seed1 | 0 | 299.72 ± 17.70 | 2.3285 / 2.3387 / 2.6842 / 7.3514 | 281.5 / 282.7 / 324.5 / 299.3 | +0.2862 | +0.0124 |
| P3_seed1 | 600 | 299.50 ± 17.52 | 2.4057 / 2.3692 / 2.6153 / 7.3902 | 290.8 / 286.4 / 316.1 / 300.9 | +0.2173 | +0.0512 |
| P3_seed2 | 0 | 301.80 ± 17.64 | 2.0740 / 2.2905 / 3.0641 / 7.4285 | 250.7 / 276.9 / 370.4 / 302.5 | +0.6661 | +0.0895 |
| P3_seed2 | 600 | 301.20 ± 17.47 | 2.1355 / 2.2856 / 2.9786 / 7.3996 | 258.1 / 276.3 / 360.1 / 301.3 | +0.5806 | +0.0606 |
| official_val0 | 0 | 299.81 ± 17.29 | 2.4466 / 2.4548 / 2.3787 / 7.2801 | 295.7 / 296.7 / 287.5 / 296.4 | -0.0193 | -0.0589 |
| official_val600 | 600 | 299.81 ± 17.68 | 2.4181 / 2.4372 / 2.3909 / 7.2462 | 292.3 / 294.6 / 289.0 / 295.0 | -0.0071 | -0.0928 |
| reference_MD_192 | reference | — ± — | 2.4630 / 2.4780 / 2.3980 / 7.3390 | 297.7 / 299.5 / 289.9 / 298.8 | +0.0000 | +0.0000 |

**100 ps seed gaps (seed1 − seed2):**

| Variant | State | Metric | Seed1 | Seed2 | Gap |
|---|---|---|---:|---:|---:|
| P0 | 0 | D_COM_A2_ps | 0.0068169 | 0.059896 | -0.053079 |
| P0 | 0 | KE_internal_eV | 3.5175 | 2.8719 | +0.64558 |
| P0 | 0 | KE_translation_eV | 1.7957 | 2.076 | -0.2803 |
| P0 | 0 | KE_rotation_eV | 2.1531 | 2.4769 | -0.32386 |
| P0 | 0 | KE_total_eV | 7.4663 | 7.4249 | +0.041423 |
| P0 | 0 | rot_corr_integral_0_20ps_ps | 16.799 | 9.2552 | +7.5435 |
| P0 | 600 | D_COM_A2_ps | 0.026609 | 0.094837 | -0.068228 |
| P0 | 600 | KE_internal_eV | 3.4167 | 2.8031 | +0.61364 |
| P0 | 600 | KE_translation_eV | 1.8387 | 2.173 | -0.33426 |
| P0 | 600 | KE_rotation_eV | 2.2234 | 2.4742 | -0.25081 |
| P0 | 600 | KE_total_eV | 7.4788 | 7.4503 | +0.02857 |
| P0 | 600 | rot_corr_integral_0_20ps_ps | 14.961 | 7.501 | +7.46 |
| P3 | 0 | D_COM_A2_ps | 0.13457 | 0.06699 | +0.067584 |
| P3 | 0 | KE_internal_eV | 2.6842 | 3.0641 | -0.37981 |
| P3 | 0 | KE_translation_eV | 2.3285 | 2.074 | +0.25452 |
| P3 | 0 | KE_rotation_eV | 2.3387 | 2.2905 | +0.048173 |
| P3 | 0 | KE_total_eV | 7.3514 | 7.4285 | -0.077122 |
| P3 | 0 | rot_corr_integral_0_20ps_ps | 6.1541 | 9.6809 | -3.5268 |
| P3 | 600 | D_COM_A2_ps | 0.15679 | 0.082374 | +0.074413 |
| P3 | 600 | KE_internal_eV | 2.6153 | 2.9786 | -0.36325 |
| P3 | 600 | KE_translation_eV | 2.4057 | 2.1355 | +0.27023 |
| P3 | 600 | KE_rotation_eV | 2.3692 | 2.2856 | +0.083619 |
| P3 | 600 | KE_total_eV | 7.3902 | 7.3996 | -0.0094037 |
| P3 | 600 | rot_corr_integral_0_20ps_ps | 5.56 | 8.5952 | -3.0351 |

## 4. Core answers

### (a) At the annealing tail and stage2_best, does P3 retain a position/velocity advantage over P0?

- **No — the early Stage-1/Stage-2-early endpoint advantage is not retained after the full 100k schedule.** Seed-mean VAL position/velocity P3 improvement vs P0 evolved from `+14.08% / +8.37%` at 25k to `-1.68% / +5.58%` at 40k, `-0.42% / +1.84%` at 60k, `-0.37% / +0.17%` at 80k, and `-0.98% / -0.14%` at 100k (all runs selected `stage2_best = 100000`).
- **Tail 3-point mean (90k/95k/100k, VAL1250):** position P3 change seed1 `-1.68%`, seed2 `-0.20%` (mean `-0.94%`; neither seed improves); velocity seed1 `-1.81%`, seed2 `+1.68%` (mean `-0.07%`; sign reversal, not robust). H pos `-1.67% / -0.26%`; O pos `-2.29% / +4.19%`; H vel `-1.89% / +1.64%`; **only O velocity is positive in both seeds at tail: `+3.72% / +4.34%` mean `+4.03%`**.
- **100k paired-frame bootstrap (VAL):** position seed1 `-1.66%` CI `[-1.99%, -1.34%]`, seed2 `-0.27%` CI `[-0.62%, +0.07%]`; velocity seed1 `-1.82%` CI `[-2.07%, -1.53%]`, seed2 `+1.58%` CI `[+1.22%, +1.95%]`. TEST shows the same pattern (position `-1.87% / -0.63%`; velocity `-2.58% / +1.01%`). Neither position nor velocity passes the pre-registered both-seed improvement criterion at 100k/best; seed1 is slightly worse in both, seed2 is mixed (position slightly worse, velocity better).
- **O velocity exception:** at 100k O velocity P3 improves seed1 `+3.79%` CI `[+3.43%, +4.15%]` and seed2 `+4.07%` CI `[+3.70%, +4.41%]` (TEST `+3.37% / +3.40%`), the only endpoint metric with a consistent both-seed gain. Overall endpoint conclusion: P3's Stage-1 advantage at high LR was transient and does not survive full annealing; output baseline alone is not a route to closing the gap.

### (b) At 100k, are O-atom and COM-translation errors still dragged by scalar P3?

- **Mixed by seed; P3 does not consistently improve O or COM, and in seed1 it makes both worse.** At 100k VAL:
  - **seed1:** H pos `7.9661e-04 → 8.0975e-04` (`-1.65%`), **O pos `1.3441e-04 → 1.3749e-04` (`-2.29%`)**, **COM displacement `1.8469e-04 → 1.9247e-04` (`-4.21%`)**; O velocity still improves (`+3.79%`).
  - **seed2:** H pos `7.7346e-04 → 7.7604e-04` (`-0.33%`), **O pos `1.3027e-04 → 1.2516e-04` (`+3.92%`)**, **COM displacement `1.9120e-04 → 1.7873e-04` (`+6.52%`)**; O velocity improves (`+4.07%`).
- Across both seeds, P3's seed-mean position is slightly worse (`-0.98%`), H position slightly worse (`-1.00%`), O position essentially unchanged (`+0.77%` mean but opposite signs, seed1 CI below zero and seed2 above zero), and COM displacement only `+1.25%` (seed1 worse, seed2 better). Geometry reinforces this: P3 improves O–H bond (`+2.15%`), H–H (`+1.4%`), COM/translation disp (`+1.25%`), trans velocity (`+5.81%`), internal velocity (`+1.18%`) and KE internal/total MAE slightly, but **worsens H–O–H angle (`-1.55%`), orientation error (`-3.85%`), rotational displacement (`-1.94%`), tangential rotational velocity (`-1.35%`) and rotational KE MAE (`-1.16%`)**. Thus the residual deficit is not specifically an O-only or COM-only scalar-P3 failure; it is mixed, with the clearest remaining weakness in angular/rotational geometry and long-time dynamics (section c).

### (c) Does P3 stably improve internal heating, diffusion D, and seed consistency in 640 fs NVE and 100 ps NVT?

- **640 fs NVE (16 configs, all finite, zero topology/O-H>1.3/nearest-O events):** at 100k/stage2_best P0 paired internal-KE drift is seed1 `+0.1929±0.3438 eV`, seed2 `+0.2825±0.3335 eV` (P0 mean `+0.2377 eV`); P3 is seed1 `+0.0008±0.3365 eV`, seed2 `+0.1327±0.3809 eV` (P3 mean `+0.0667 eV`). P3 lowers mean internal heating at 100k and best in both seeds, and the seed gap is `0.132 eV` (P3) vs `0.090 eV` (P0) — i.e. lower heating but not tighter seed agreement because seed1 moves near zero while seed2 retains +0.13. Earlier nodes are mixed (e.g., 40k P0 means `+0.115` vs P3 `+0.335`), so the 640fs heating benefit emerges late, not uniformly.
- **100 ps NVT (2 initial states × 4 lines; all 8 Stage-2 + 2 Official + Reference MD event-free on O–H topology; max original O–H 1.1336–1.2155 Å, zero nearest-O changes, zero sustained exchanges):**
  - **Seed1 is dramatically repaired by P3.** VAL0/VAL600: D `0.1346/0.1568` (P3) vs `0.0068/0.0266 Å²/ps` (P0; formal Reference MD `0.189463±0.0291`); internal KE `2.684/2.615` vs `3.517/3.417 eV` (source MD `2.398`); O–O RDF error vs Reference MD `0.0574/0.0357` vs `0.2560/0.1949`; rotational correlation integral 0–20 ps `6.15/5.56` vs `16.80/14.96 ps` (Reference MD `5.08`).
  - **Seed2 does not replicate the full P3 gain.** P3 vs P0: D `0.0670/0.0824` vs `0.0599/0.0948` (better at VAL0, worse at VAL600); internal KE `3.064/2.979` vs `2.872/2.803 eV` (worse); O–O RDF error `0.1210/0.0990` vs `0.1019/0.0807` (worse); rotational integral `9.68/8.60` vs `9.26/7.50` (slower, worse).
  - **Seed mean over the 4 cells:** P3 improves average D from `0.0470` to `0.1102 Å²/ps` (toward ref `0.1895`), average internal KE from `3.152` to `2.836 eV` (toward source `2.398`), average O–O RDF error from `0.1584` to `0.0783`, and rotational integral from `12.13` to `7.50 ps` (toward ref `5.08`). But seed-consistency is only partial: absolute D gap `|seed1−seed2|` is `0.053/0.068` for P0 and `0.068/0.074` for P3 (not reduced); internal-KE gap shrinks from `0.646/0.614` to `0.380/0.363 eV`; rotational-integral gap shrinks from `7.54/7.46` to `3.53/3.04 ps`. Official 100 ps values are D `0.1830/0.2177`, internal KE `2.379/2.391 eV`, O–O RDF error `0.0314/0.0333`, rotation integral `3.81/3.92 ps`; P3 seed1 remains farther from Official/Reference than Official itself, and P3 seed2 is worse than P0 seed2 on several long-time metrics.
- **Answer:** P3 gives a large average improvement in 100 ps dynamics (mainly by rescuing the collapsed seed1) and lowers 640fs heating in both seeds, but it is **not uniformly stable across seeds**: seed2 100ps KE/RDF/rotation degrade and seed D gap does not shrink. Only 2 initial states ×2 seeds ×100 ps; longer production and more seeds are required before claiming robust long-time superiority.

### (d) Remaining gap to Official at 100k and data basis for next round (proposal only)

- At 100k: P3 seed-mean VAL position `6.5182e-04` = `6.34×` Official `1.0276e-04`; velocity `2.2899e-04` = `4.49×` Official `5.1039e-05`. TEST: position `6.5146e-04` = `6.49×` Official `1.0033e-04`; velocity `2.3022e-04` = `4.56×` Official `5.0445e-05`. `stage2_best` equals 100k for all lines, so the same numbers apply. P0 is essentially the same (`6.28× / 4.48×` VAL vs Official); the 25k→100k training reduced the gap from ~10×/7× mainly by optimization progress, not by the P3 baseline.
- **Data basis for next round:** The scalar output-baseline intervention has now been tested through full annealing and does **not** retain an endpoint advantage, while the residual errors are concentrated in angular/rotational geometry (angle, orientation, rotational displacement/tangential velocity) and in inconsistent long-time/seed behavior (100 ps seed2 degradation; D/RDF gap to Official/Reference). Since inference FP64↔FP32 was already shown negligible (Round 12), the remaining untested factors are (i) training precision (Official FP64-trained vs DSRT FP32-trained) and (ii) explicit l=2/angular-equivariant local representation. Recommendation: next controlled single-variable experiment should be a matched **FP64-training control** (same architecture/data/seed/budget) to settle the precision-training factor, and, if budget permits a second arm, a **minimal l=2 angular-equivariant control** motivated by the persistent rotational/angular error gap. Do **not** run 250k or Round 14 now, and do not continue scalar α/β variants expecting endpoint closure; freeze and report this negative Stage-2 result.

## 5. Anomalies and provenance

- **R13S2-01** (training_early): Transient shared-GPU/filesystem stall during early Stage-2 continuation — TRANSIENT_CONTENTION_RECOVERED. At 21:44–21:55 shared storage/GPU contention caused a ~10 min wall pause between progress steps 25500 and 25750; training processes temporarily showed D state; no error/crash. -> Training resumed automatically without error; all four lines completed exact 25,000→100,000 optimizer steps (300,000 added), 0 NaN/Inf, full snapshots and post_audit PASS=True. No checkpoint/state corruption.
- **R13S2-02** (nvt100ps_seed2): Seed2 VAL0 100 ps trajectories relaunched on idle GPU5 due slow shared GPU2 — RESTARTED_AND_COMPLETED. Initial seed2 VAL0 NVT trajectories on shared GPU2 progressed at ~6–8 it/s (~40–50 min ETA); VAL600 trajectories on GPU4 progressed at ~12–17 it/s. -> Partial VAL0 trajectories were killed, archived under results/round13_stage2/_aborted_nvt/, and relaunched from frame 0 with identical checkpoint/protocol/seed42 on idle GPU5 (~31–70 it/s). All 8 NVT trajectories completed with COMPLETED markers; analyses used the completed trajectories only. No optimizer training steps or protocol parameters changed.
- **R13S2-03** (reference_analysis): First background Official 100 ps reference analysis attempt produced no files — RERUN_SUCCEEDED. An early nohup background invocation of round13_stage2_analyze_nvt100ps.py for Official references exited without writing analysis_v2.json or done logs. -> Official VAL0/VAL600 first-100-ps analyses were rerun successfully (analyze_rollout_v2.py + events.json + traj_metrics.json); all reference files verified and no final result depended on the failed attempt.
- **R13S2-04** (aggregation): First Stage-2 aggregation failed on wrong Stage-1 path for paired short-rollout reference — FIXED_AND_RERUN. Driver aggregation attempted to read results/round13/seed_sensitivity/short_rollout_config_summary.csv, which does not exist (paired Official reference is results/round12/seed_sensitivity/short_rollout_config_summary.csv). -> Aggregator path fixed to the Round-12 Official reference table; aggregation rerun succeeded (160 full-curve rows, 40 node endpoint rows, 20 short-rollout model rows, 11 NVT rows including Official/Reference) and outputs built. No data were fabricated or lost.

## 6. Deliverables

- Main report: `ROUND13_STAGE2_REPORT.md`; structured tables/plots under `results/round13_stage2/`; config `configs/round13_stage2.json`; scripts `code/round13_stage2_*`.
- Preflight (`preflight_resume_audit.json`), post-training audit (`post_training_audit.json`), `SUMMARY.json`, `MANIFEST.json`, `COMPUTE_LOG.json`, `anomaly_register.csv`, `DATA_DICTIONARY.md`.
- Large Stage-2 weights/checkpoints, 100 ps trajectories and work caches remain outside Git and are listed in `LARGE_ARTIFACTS_EXTERNAL.json`; Stage-1 large-artifact registry remains unchanged in `results/round13/LARGE_ARTIFACTS_EXTERNAL.json`.

