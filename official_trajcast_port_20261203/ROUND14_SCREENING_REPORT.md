# ROUND14_SCREENING_REPORT

Round 14 — Two-Arm Single-Variable Screening: **R14-FP64** vs **R14-L2** (seed1 `20261204`), exactly **60,000 optimizer steps per arm = 120,000 total**, with existing read-only `P0_seed1` as free control and Official published checkpoint as external reference.

Generated 2026-12-24 07:42:30 CST; starting snapshot commit `7832830933b33d7b2a2eba0d9a7c8994011010a6` (`7832830`, Round-13 Stage-2 provenance). Final synchronized commit hash is recorded in `results/round14/COMMIT_INFO.json`.

## 0. Scope, preflight gate, and strict preservation

- **New files only:** `configs/round14.json`, `code/round14_*`, `code/test_round14_preflight.py`, `runs/round14_*`, `results/round14/`, `ROUND14_SCREENING_REPORT.md`; no Round-11/12/13 artifact was overwritten (protected-control hashes unchanged: `True`).
- **Strict budget:** exactly 2 × 60,000 = **120,000 optimizer steps**; post-training audit `POST_AUDIT_PASS=True` with actual total `120000`. No 100k, second-seed, 250k continuation or 100 ps rollout was started.
- **Shared frozen protocol:** Official Water `P:64` cache 5000/1250/1000, 5 fs horizon, 6 Å cutoff, seed `20261204`, global batch size 8, P0 baseline (α=1, β=1), `mass_weighted` loss with `proposal_weight=0.02`, AdamW(lr=`3e-4`, wd=0, amsgrad=True), grad clip 10, same 100,000-step warmup_cosine schedule stopped at 60,000, unweighted VAL1250 endpoint selection, identical `s_q=0.05754248797893524`, `s_v=0.013043714687228203` (mass-weighted `[0.07221529632806778, 0.015784917399287224]`).
- **R14-FP64:** exact production P0 architecture, `2,365,642` parameters, all floating parameters/buffers/inputs/outputs/gradients/optimizer moment states native `torch.float64`; `P:64` cache loaded without `.float()`. Verified state keys/shapes identical to `P0_seed1`.
- **R14-L2:** FP32/no-TF32; keeps DSRT proposal/refinement, relation reconstruction, `SpectralCollective` (`spectral_future`, `relative`), `EndpointHead`, and all non-block parameters; replaces only `GatedGeometryRelationalBlock` with an e3nn `0e+1o+2e` (lmax=2) spherical-harmonic/CG-equivariant block. Parameters `2,357,834` (budget 2.13M–2.60M, near 2.35M).

**Preflight gate (`results/round14/preflight_audit.json`, pass=True`):**

| Arm | Params | Param dtype | Data dtype policy | Order = P0_seed1 | L2 SO(3) equiv (<1e-4) | COM residuals pos prop/final Å; vel prop/final Å/fs | 10-step dry-run timing (device cuda:0) | Loss/grad finite | Dry peak |
|---|---|---|---|---|---|---|---|---|---|
| R14-FP64 | 2,365,642 | torch.float64 | yes | True | yes | 1.28e-18 / 1.60e-18 / 2.30e-19 / 6.27e-19 | 2.406 s/step (mean 2.402) | True / True | 13928 MB |
| R14-L2 | 2,357,834 | torch.float32 | yes | True | yes | 4.16e-10 / 3.85e-10 / 6.02e-11 / 6.56e-11 | 0.749 s/step (mean 0.843) | True / True | 6418 MB |

- L2 strict SO(3) equivariance: block max relative error `1.010e-07`, full model `1.152e-07` (threshold `1e-4`). Sample ordering signature for both arms and all tested global batch-8 DDP splits equals P0_seed1 `47c771c9…b999f4058`.
- The 10-step dry-run gate preceded any formal training. For formal training, R14-FP64 ran as a transparent 3-rank NCCL DDP (devices `[0,1,4]`, local batches `[3,3,2]`) preserving the exact global batch-8 permutation and atom-mean gradient; loss and gradient smoke values matched single-GPU batch-8 identically. R14-L2 ran single-process on device `[5]`. See `runs/round14_*/metadata.json` and `COMPUTE_LOG.json`.

## 1. Training completion, learning curves, and snapshots

| Run | Precision | Params | Opt steps | Sched last epoch | Final LR | Best step | Best VAL selection loss | Final VAL pos Å | Final VAL vel Å/fs | Elapsed (min) | World size (devices) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R14-FP64 | fp64 | 2,365,642 | 60,000 | 60000 | 1.146585e-04 | 60000 | 2.070536e-04 | 6.419007e-04 | 2.219992e-04 | 888.8 | 3 ([0, 1, 4]) |
| R14-L2 | fp32 | 2,357,834 | 60,000 | 60000 | 1.146585e-04 | 60000 | 2.729767e-04 | 7.622735e-04 | 2.510590e-04 | 348.3 | 1 ([5]) |
| P0_seed1 | fp32 | 2,365,642 | 60,000 | 60000 | 1.146585e-04 | 60000 | 2.618592e-04 | 7.111256e-04 | 2.512369e-04 | control | existing read-only |

- R14-FP64 exact fixed snapshots: `runs/round14_fp64_seed1/checkpoints/step_025000.pt`, `step_040000.pt`, `step_060000.pt`, plus global `best.pt`, `last.pt`, `final.pt`; R14-L2 same. Every checkpoint contains model+optimizer+scheduler+CPU/CUDA/loader/Python RNG state, `scheduler.last_epoch` equal to its step, total scheduler budget 100,000 for seamless 60k→100k continuation. Post-training audit checks: `pass=True`, `POST_AUDIT_PASS=True`.

**VAL1250 learning-curve checkpoints (10⁻³ units; full 24-point curves in `training_curves.csv`):**

| Step | P0_seed1 pos / vel | R14-FP64 pos / vel | R14-L2 pos / vel |
|---|---|---|---|
| 2500 | 6.7186 / 1.8856 | 19.4154 / 3.9256 | 4.8299 / 1.2564 |
| 10000 | 2.0076 / 0.6226 | 2.3882 / 0.6613 | 2.5686 / 0.5732 |
| 25000 | 1.1778 / 0.3865 | 1.2678 / 0.3843 | 1.3125 / 0.3479 |
| 40000 | 0.8246 / 0.3021 | 0.7636 / 0.2657 | 0.8901 / 0.3061 |
| 60000 | 0.7111 / 0.2512 | 0.6419 / 0.2220 | 0.7623 / 0.2511 |

- No NaN/Inf values in any training loss, gradient norm, validation metric, or optimizer state were observed; post-audit `nan_inf_total` per arm = 0 and finals restored strictly on CPU with exact final LR.

## 2. Unified fixed-node endpoint diagnostics at 25k / 40k / 60k / best

Primary RMSE is global `sqrt(mean atom-component MSE)` over all atoms of VAL1250 or TEST1000. `best` for a new arm is the global VAL1250 selection-best checkpoint up to 60k; P0_seed1 matched 60k-budget best is `best60k` (step 60000), plus existing `best100k` (`stage2_best`, step 100000) as a supplementary reference.

### 2.1 VAL endpoint table (seed1)

| Checkpoint | Step | Pos RMSE Å | Vel RMSE Å/fs | H pos Å | O pos Å | H vel Å/fs | O vel Å/fs |
|---|---|---|---|---|---|---|---|
| P0_seed1 25k | 25000 | 1.1778e-03 | 3.8652e-04 | 1.4329e-03 | 2.3497e-04 | 4.6976e-04 | 8.2698e-05 |
| R14-FP64 25k | 25000 | 1.2678e-03 | 3.8428e-04 | 1.5353e-03 | 3.2793e-04 | 4.6694e-04 | 8.3320e-05 |
| R14-L2 25k | 25000 | 1.3125e-03 | 3.4793e-04 | 1.5988e-03 | 2.3569e-04 | 4.2259e-04 | 7.7386e-05 |
| P0_seed1 40k | 40000 | 8.2460e-04 | 3.0212e-04 | 1.0019e-03 | 1.8000e-04 | 3.6732e-04 | 6.3161e-05 |
| R14-FP64 40k | 40000 | 7.6356e-04 | 2.6568e-04 | 9.2784e-04 | 1.6530e-04 | 3.2257e-04 | 6.0442e-05 |
| R14-L2 40k | 40000 | 8.9009e-04 | 3.0614e-04 | 1.0805e-03 | 2.0398e-04 | 3.7157e-04 | 7.0915e-05 |
| P0_seed1 60k | 60000 | 7.1113e-04 | 2.5124e-04 | 8.6485e-04 | 1.4548e-04 | 3.0543e-04 | 5.2805e-05 |
| R14-FP64 60k | 60000 | 6.4190e-04 | 2.2200e-04 | 7.8099e-04 | 1.2738e-04 | 2.6977e-04 | 4.7989e-05 |
| R14-L2 60k | 60000 | 7.6227e-04 | 2.5106e-04 | 9.2567e-04 | 1.7157e-04 | 3.0494e-04 | 5.5811e-05 |
| P0_seed1 best60k | 60000 | 7.1113e-04 | 2.5124e-04 | 8.6485e-04 | 1.4548e-04 | 3.0543e-04 | 5.2805e-05 |
| R14-FP64 best | 60000 | 6.4190e-04 | 2.2200e-04 | 7.8099e-04 | 1.2738e-04 | 2.6977e-04 | 4.7989e-05 |
| R14-L2 best | 60000 | 7.6227e-04 | 2.5106e-04 | 9.2567e-04 | 1.7157e-04 | 3.0494e-04 | 5.5811e-05 |
| P0_seed1 best100k (suppl.) | 100000 | 6.5505e-04 | 2.3093e-04 | 7.9661e-04 | 1.3441e-04 | 2.8065e-04 | 4.9517e-05 |
| Official (published) | — | 1.0276e-04 | 5.1039e-05 | 1.2392e-04 | 3.1130e-05 | 6.1809e-05 | 1.3194e-05 |

### 2.2 TEST endpoint table (seed1)

| Checkpoint | Step | Pos RMSE Å | Vel RMSE Å/fs | H pos Å | O pos Å | H vel Å/fs | O vel Å/fs |
|---|---|---|---|---|---|---|---|
| P0_seed1 25k | 25000 | 1.1738e-03 | 3.8756e-04 | 1.4279e-03 | 2.3494e-04 | 4.7106e-04 | 8.2488e-05 |
| R14-FP64 25k | 25000 | 1.2634e-03 | 3.8424e-04 | 1.5294e-03 | 3.3283e-04 | 4.6685e-04 | 8.3747e-05 |
| R14-L2 25k | 25000 | 1.3032e-03 | 3.4772e-04 | 1.5876e-03 | 2.3309e-04 | 4.2234e-04 | 7.7414e-05 |
| P0_seed1 40k | 40000 | 8.2300e-04 | 3.0309e-04 | 1.0000e-03 | 1.7873e-04 | 3.6851e-04 | 6.3109e-05 |
| R14-FP64 40k | 40000 | 7.5580e-04 | 2.6461e-04 | 9.1815e-04 | 1.6634e-04 | 3.2123e-04 | 6.0719e-05 |
| R14-L2 40k | 40000 | 8.8572e-04 | 3.0598e-04 | 1.0753e-03 | 2.0214e-04 | 3.7137e-04 | 7.1028e-05 |
| P0_seed1 60k | 60000 | 7.1185e-04 | 2.5198e-04 | 8.6580e-04 | 1.4479e-04 | 3.0633e-04 | 5.2987e-05 |
| R14-FP64 60k | 60000 | 6.3588e-04 | 2.2102e-04 | 7.7353e-04 | 1.2783e-04 | 2.6855e-04 | 4.8025e-05 |
| R14-L2 60k | 60000 | 7.6116e-04 | 2.5071e-04 | 9.2444e-04 | 1.7004e-04 | 3.0450e-04 | 5.5869e-05 |
| P0_seed1 best60k | 60000 | 7.1185e-04 | 2.5198e-04 | 8.6580e-04 | 1.4479e-04 | 3.0633e-04 | 5.2987e-05 |
| R14-FP64 best | 60000 | 6.3588e-04 | 2.2102e-04 | 7.7353e-04 | 1.2783e-04 | 2.6855e-04 | 4.8025e-05 |
| R14-L2 best | 60000 | 7.6116e-04 | 2.5071e-04 | 9.2444e-04 | 1.7004e-04 | 3.0450e-04 | 5.5869e-05 |
| P0_seed1 best100k (suppl.) | 100000 | 6.5569e-04 | 2.3116e-04 | 7.9743e-04 | 1.3404e-04 | 2.8092e-04 | 4.9740e-05 |
| Official (published) | — | 1.0033e-04 | 5.0445e-05 | 1.2089e-04 | 3.1135e-05 | 6.1079e-05 | 1.3145e-05 |

**Official factors at 60k (arm metric / Official metric; 1.0 = Official, >1 worse):**

| Run | Split | Pos | Vel | H pos | O pos | H vel | O vel |
|---|---|---|---|---|---|---|---|
| P0_seed1 | VAL | 6.92× | 4.92× | 6.98× | 4.67× | 4.94× | 4.00× |
| P0_seed1 | TEST | 7.09× | 5.00× | 7.16× | 4.65× | 5.02× | 4.03× |
| R14-FP64 | VAL | 6.25× | 4.35× | 6.30× | 4.09× | 4.36× | 3.64× |
| R14-FP64 | TEST | 6.34× | 4.38× | 6.40× | 4.11× | 4.40× | 3.65× |
| R14-L2 | VAL | 7.42× | 4.92× | 7.47× | 5.51× | 4.93× | 4.23× |
| R14-L2 | TEST | 7.59× | 4.97× | 7.65× | 5.46× | 4.99× | 4.25× |

At 60k VAL, R14-FP64 is `6.4190e-04 Å` / `2.2200e-04 Å/fs` and R14-L2 is `7.6227e-04 Å` / `2.5106e-04 Å/fs`, versus P0_seed1 `7.1113e-04 Å` / `2.5124e-04 Å/fs` and Official `1.0276e-04 Å` / `5.1039e-05 Å/fs`.

### 2.3 Paired-frame bootstrap vs P0_seed1 (2,000 resamples, 60k and best)

Positive relative improvement = arm RMSE lower than P0_seed1; CI is paired over identical frames (VAL1250 / TEST1000). Matched P0 node is 60k for arm 60k and best60k for arm best.

| Arm | Node | Split | Metric | Rel. improvement | 95% CI | CI excludes 0 |
|---|---|---|---|---|---|---|
| R14-FP64 | 60k | VAL | position_RMSE_A | 9.73% | [+9.38%, +10.09%] | True |
| R14-FP64 | 60k | VAL | velocity_RMSE_A_fs | 11.64% | [+11.32%, +11.97%] | True |
| R14-FP64 | 60k | VAL | H_position_RMSE_A | 9.70% | [+9.34%, +10.06%] | True |
| R14-FP64 | 60k | VAL | O_position_RMSE_A | 12.44% | [+11.87%, +13.01%] | True |
| R14-FP64 | 60k | VAL | H_velocity_RMSE_A_fs | 11.68% | [+11.35%, +12.01%] | True |
| R14-FP64 | 60k | VAL | O_velocity_RMSE_A_fs | 9.12% | [+8.76%, +9.49%] | True |
| R14-FP64 | 60k | TEST | position_RMSE_A | 10.67% | [+10.17%, +11.15%] | True |
| R14-FP64 | 60k | TEST | velocity_RMSE_A_fs | 12.29% | [+11.94%, +12.62%] | True |
| R14-FP64 | 60k | TEST | H_position_RMSE_A | 10.66% | [+10.15%, +11.14%] | True |
| R14-FP64 | 60k | TEST | O_position_RMSE_A | 11.71% | [+10.76%, +12.61%] | True |
| R14-FP64 | 60k | TEST | H_velocity_RMSE_A_fs | 12.33% | [+11.98%, +12.67%] | True |
| R14-FP64 | 60k | TEST | O_velocity_RMSE_A_fs | 9.36% | [+8.82%, +9.85%] | True |
| R14-FP64 | best | VAL | position_RMSE_A | 9.73% | [+9.38%, +10.09%] | True |
| R14-FP64 | best | VAL | velocity_RMSE_A_fs | 11.64% | [+11.32%, +11.96%] | True |
| R14-FP64 | best | VAL | H_position_RMSE_A | 9.70% | [+9.34%, +10.05%] | True |
| R14-FP64 | best | VAL | O_position_RMSE_A | 12.44% | [+11.90%, +12.98%] | True |
| R14-FP64 | best | VAL | H_velocity_RMSE_A_fs | 11.68% | [+11.36%, +12.00%] | True |
| R14-FP64 | best | VAL | O_velocity_RMSE_A_fs | 9.12% | [+8.76%, +9.49%] | True |
| R14-FP64 | best | TEST | position_RMSE_A | 10.67% | [+10.23%, +11.14%] | True |
| R14-FP64 | best | TEST | velocity_RMSE_A_fs | 12.29% | [+11.96%, +12.64%] | True |
| R14-FP64 | best | TEST | H_position_RMSE_A | 10.66% | [+10.21%, +11.13%] | True |
| R14-FP64 | best | TEST | O_position_RMSE_A | 11.71% | [+10.75%, +12.54%] | True |
| R14-FP64 | best | TEST | H_velocity_RMSE_A_fs | 12.33% | [+12.00%, +12.69%] | True |
| R14-FP64 | best | TEST | O_velocity_RMSE_A_fs | 9.36% | [+8.80%, +9.89%] | True |
| R14-L2 | 60k | VAL | position_RMSE_A | -7.19% | [-7.57%, -6.81%] | True |
| R14-L2 | 60k | VAL | velocity_RMSE_A_fs | 0.07% | [-0.30%, +0.45%] | False |
| R14-L2 | 60k | VAL | H_position_RMSE_A | -7.03% | [-7.42%, -6.64%] | True |
| R14-L2 | 60k | VAL | O_position_RMSE_A | -17.94% | [-18.70%, -17.15%] | True |
| R14-L2 | 60k | VAL | H_velocity_RMSE_A_fs | 0.16% | [-0.22%, +0.55%] | False |
| R14-L2 | 60k | VAL | O_velocity_RMSE_A_fs | -5.69% | [-6.16%, -5.23%] | True |
| R14-L2 | 60k | TEST | position_RMSE_A | -6.93% | [-7.45%, -6.31%] | True |
| R14-L2 | 60k | TEST | velocity_RMSE_A_fs | 0.50% | [+0.12%, +0.88%] | True |
| R14-L2 | 60k | TEST | H_position_RMSE_A | -6.77% | [-7.30%, -6.16%] | True |
| R14-L2 | 60k | TEST | O_position_RMSE_A | -17.44% | [-18.32%, -16.51%] | True |
| R14-L2 | 60k | TEST | H_velocity_RMSE_A_fs | 0.59% | [+0.20%, +0.99%] | True |
| R14-L2 | 60k | TEST | O_velocity_RMSE_A_fs | -5.44% | [-6.13%, -4.81%] | True |
| R14-L2 | best | VAL | position_RMSE_A | -7.19% | [-7.60%, -6.79%] | True |
| R14-L2 | best | VAL | velocity_RMSE_A_fs | 0.07% | [-0.31%, +0.46%] | False |
| R14-L2 | best | VAL | H_position_RMSE_A | -7.03% | [-7.45%, -6.63%] | True |
| R14-L2 | best | VAL | O_position_RMSE_A | -17.94% | [-18.74%, -17.15%] | True |
| R14-L2 | best | VAL | H_velocity_RMSE_A_fs | 0.16% | [-0.22%, +0.55%] | False |
| R14-L2 | best | VAL | O_velocity_RMSE_A_fs | -5.69% | [-6.16%, -5.23%] | True |
| R14-L2 | best | TEST | position_RMSE_A | -6.93% | [-7.45%, -6.33%] | True |
| R14-L2 | best | TEST | velocity_RMSE_A_fs | 0.50% | [+0.11%, +0.91%] | True |
| R14-L2 | best | TEST | H_position_RMSE_A | -6.77% | [-7.30%, -6.17%] | True |
| R14-L2 | best | TEST | O_position_RMSE_A | -17.44% | [-18.29%, -16.51%] | True |
| R14-L2 | best | TEST | H_velocity_RMSE_A_fs | 0.59% | [+0.20%, +1.01%] | True |
| R14-L2 | best | TEST | O_velocity_RMSE_A_fs | -5.44% | [-6.12%, -4.82%] | True |

## 3. Molecular geometry, rotation, O/COM and kinetic-energy partition

Frame metrics follow Round-12 definitions (`bond_length`, `H–O–H angle`, Kabsch orientation, mass-weighted COM, rigid/internal displacement and velocity decomposition; per-molecule KE partition MAE in eV). Values below are VAL1250 at 60k (positive % improvement vs matched P0_seed1 node; full rows in `molecular_geometry_ke_summary.csv`).

| Metric | P0_seed1 60k | R14-FP64 60k | R14-L2 60k | Official | FP64 vs P0 | L2 vs P0 |
|---|---|---|---|---|---|---|
| O–H bond RMSE Å | 7.3171e-04 | 6.6737e-04 | 8.3126e-04 | 1.0661e-04 | +8.79% | -13.60% |
| H–O–H angle RMSE ° | 0.0812 | 0.0728 | 0.0910 | 0.0114 | +10.24% | -12.12% |
| Orientation error ° | 0.2010 | 0.2039 | 0.2273 | 0.0292 | -1.45% | -13.07% |
| O pos RMSE Å | 1.4548e-04 | 1.2738e-04 | 1.7157e-04 | 3.1130e-05 | +12.44% | -17.94% |
| O vel RMSE Å/fs | 5.2805e-05 | 4.7989e-05 | 5.5811e-05 | 1.3194e-05 | +9.12% | -5.69% |
| COM disp RMSE Å | 2.0384e-04 | 1.7930e-04 | 2.4346e-04 | 4.6100e-05 | +12.04% | -19.43% |
| Rot disp RMS Å | 8.4709e-04 | 7.6109e-04 | 8.7410e-04 | 1.2081e-04 | +10.15% | -3.19% |
| KE internal MAE eV | 6.3262e-04 | 5.6021e-04 | 6.6770e-04 | 1.3310e-04 | +11.45% | -5.54% |
| KE rotation MAE eV | 6.6125e-04 | 5.7811e-04 | 6.3627e-04 | 1.2421e-04 | +12.57% | +3.78% |

**Proposal → Refinement at 60k VAL (DSRT arms vs P0_seed1):**

| Run | Proposal pos Å | Proposal vel Å/fs | Final pos Å | Final vel Å/fs | Refine pos gain | Refine vel gain | Corr/prop pos | Corr/prop vel | cos pos | cos vel | Worsened pos frames | Worsened vel frames |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0_seed1 60k | 3.8792e-03 | 1.1816e-03 | 7.1113e-04 | 2.5124e-04 | +96.64% | +95.48% | 0.983 | 0.974 | 0.983 | 0.977 | 0 | 0 |
| R14-FP64 60k | 2.9496e-03 | 9.7996e-04 | 6.4190e-04 | 2.2200e-04 | +95.26% | +94.87% | 0.972 | 0.973 | 0.976 | 0.974 | 0 | 0 |
| R14-L2 60k | 2.9574e-03 | 1.1230e-03 | 7.6227e-04 | 2.5106e-04 | +93.36% | +95.00% | 0.963 | 0.976 | 0.966 | 0.975 | 0 | 0 |

**Collective spectral context (`spectral_future`, relative) and leave-out ablation:**

| Run | Node | Scalar rel res RMS | Vector rel res RMS | Collective Δpos RMS Å | Collective Δvel RMS Å/fs | Pos RMSE with coll Å | Pos RMSE without coll Å (leave-out) | Δ pos (with−without) Å | Δ vel (with−without) Å/fs |
|---|---|---|---|---|---|---|---|---|---|
| P0_seed1 | 60k | 4.5051e-02 | 1.0078e-03 | 7.9884e-04 | 3.1994e-04 | 7.1113e-04 | 1.0545e-03 | -3.4335e-04 | -1.5061e-04 |
| P0_seed1 | best60k | 4.5051e-02 | 1.0078e-03 | 7.9884e-04 | 3.1994e-04 | 7.1113e-04 | 1.0545e-03 | -3.4335e-04 | -1.5061e-04 |
| R14-FP64 | 60k | 1.7398e-02 | 2.8815e-03 | 7.3534e-04 | 2.5033e-04 | 6.4190e-04 | 9.9031e-04 | -3.4841e-04 | -1.1279e-04 |
| R14-FP64 | best | 1.7398e-02 | 2.8815e-03 | 7.3534e-04 | 2.5033e-04 | 6.4190e-04 | 9.9031e-04 | -3.4841e-04 | -1.1279e-04 |
| R14-L2 | 60k | 2.5405e-02 | 2.3949e-03 | 7.6916e-04 | 3.1276e-04 | 7.6227e-04 | 1.0946e-03 | -3.3236e-04 | -1.4841e-04 |
| R14-L2 | best | 2.5405e-02 | 2.3949e-03 | 7.6916e-04 | 3.1276e-04 | 7.6227e-04 | 1.0946e-03 | -3.3236e-04 | -1.4841e-04 |

## 4. 640 fs NVE short rollouts (16 fixed VAL configurations)

Round-12/13 protocol: 16 fixed official VAL configurations, 5 fs step, NVE without thermostat, K=0..128 (640 fs), formal round6-com-v1 momentum removal (linear every step, angular every 100 steps). Paired internal KE drift is model minus Official on the same configuration; positive means excess internal heating relative to Official. Official reference in the Round-12 table has 16 configs.

| Run | Node | All finite | Max OH Å | OH>1.3 K-points | Nearest-O changed | Final T K | Model ΔKEint eV | Paired drift vs Official eV | Bootstrap 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Official reference | — | True | 1.1554 | 0 | 0 | 302.78 | -0.0833 | — | — |
| P0_seed1 | 25k | True | 1.1523 | 0 | 0 | 355.03 | 1.3151 | +1.3984 ± 0.4065 | [+1.2125, +1.5948] |
| P0_seed1 | 40k | True | 1.1583 | 0 | 0 | 325.56 | 0.2137 | +0.2970 ± 0.2453 | [+0.1854, +0.4148] |
| P0_seed1 | 60k | True | 1.1653 | 0 | 0 | 292.43 | 0.1055 | +0.1888 ± 0.3317 | [+0.0316, +0.3471] |
| P0_seed1 | best100k | True | 1.1754 | 0 | 0 | 303.53 | 0.1096 | +0.1929 ± 0.3438 | [+0.0325, +0.3556] |
| R14-FP64 | 25k | True | 1.1460 | 0 | 0 | 276.42 | -0.4007 | -0.3174 ± 0.2571 | [-0.4488, -0.1974] |
| R14-FP64 | 40k | True | 1.1555 | 0 | 0 | 304.09 | 0.4016 | +0.4849 ± 0.4290 | [+0.2793, +0.6798] |
| R14-FP64 | 60k | True | 1.1590 | 0 | 0 | 289.34 | -0.0456 | +0.0377 ± 0.3677 | [-0.1353, +0.2133] |
| R14-FP64 | best | True | 1.1590 | 0 | 0 | 289.34 | -0.0456 | +0.0377 ± 0.3677 | [-0.1278, +0.2157] |
| R14-L2 | 25k | True | 1.1854 | 0 | 0 | 445.53 | 3.8640 | +3.9473 ± 0.5357 | [+3.6948, +4.1894] |
| R14-L2 | 40k | True | 1.1559 | 0 | 0 | 238.88 | 0.1981 | +0.2814 ± 0.3287 | [+0.1342, +0.4404] |
| R14-L2 | 60k | True | 1.1529 | 0 | 0 | 298.00 | -0.0271 | +0.0562 ± 0.3747 | [-0.1313, +0.2330] |
| R14-L2 | best | True | 1.1529 | 0 | 0 | 298.00 | -0.0270 | +0.0563 ± 0.3749 | [-0.1297, +0.2410] |

R14-FP64 @60k: all_finite=True, max OH=1.1590 A, final T=289.3 K, paired internal KE drift vs Official=+0.0377 eV (95% CI [-0.1353,+0.2133]), model delta KEint=-0.0456 eV, official delta=-0.0833 eV; @best(step 60000) drift=+0.0377 eV. R14-L2 @60k: all_finite=True, max OH=1.1529 A, final T=298.0 K, paired internal KE drift vs Official=+0.0562 eV (95% CI [-0.1313,+0.2330]), model delta KEint=-0.0271 eV, official delta=-0.0833 eV; @best(step 60000) drift=+0.0563 eV. P0_seed1 @60k control: paired internal KE drift vs Official=+0.1888 eV [+0.0316,+0.3471], delta model=+0.1055 eV, official=-0.0833 eV. Official 640 fs NVE reference mean delta internal KE=-0.0833 eV, final T=302.8 K, maxOH=1.1554 A. Training trajectory: at 25k FP64 drift=-0.3174 eV and L2 drift=+3.9473 eV (final T 276.4 K vs 445.5 K); at 60k both new arms' 95% CIs include zero, while P0_seed1 control drift remains significantly positive. Across all new-arm nodes and fixed configs: all finite, zero original OH >1.3 A, zero nearest-O topology changes, and max OH <= 1.16 A.

## 5. Pre-registered cliff (60k) and explicit answers (a)/(b)/(c)

Pre-registered gate: P0_seed1 60k VAL position RMSE `7.111255932764338e-4 Å` (velocity `2.5123686568593863e-4 Å/fs`); ≥40% position reduction requires strictly `<4.266753559658603e-4 Å` **with synchronous H/O/angle/orientation improvement**.

| Arm at 60k VAL | Pos RMSE Å | Pos reduction | ≥40% cliff | Sync H/O/angle/orientation | Cliff with sync | Angle Δ% | Orient Δ% | O pos Δ% | O vel Δ% | H pos Δ% | H vel Δ% | Official pos factor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R14-FP64 | 6.4190e-04 | +9.73% | False | False | False | +10.24% | -1.45% | +12.44% | +9.12% | +9.70% | +11.68% | 6.25× |
| R14-L2 | 7.6227e-04 | -7.19% | False | False | False | -12.12% | -13.07% | -17.94% | -5.69% | -7.03% | +0.16% | 7.42× |

**Explicit answer (a) — is FP64 training the main cause?**  
Answer: No. FP64 training does NOT reach the >=40% position cliff at 60k (VAL position 6.419007e-04 A vs P0_seed1 7.111256e-04 A, +9.73% reduction; velocity +11.64%; official position factor 6.25x; required <4.2668e-4 A). It is a reproducible PARTIAL contributor across aggregate/H/O/angle/displacement/velocity/KE metrics (~8-13% reductions, all paired bootstrap CIs excluding zero), but this is far below the pre-registered 40% cliff and VAL orientation error slightly worsens (-1.45%), so even synchronous H/O/angle/orientation does not pass. Therefore FP64 training is not the main cause of the endpoint gap.

**Explicit answer (b) — is minimal l=2 equivariance the main cause?**  
Answer: No. minimal l=2 equivariant block does NOT reach the >=40% position cliff at 60k (VAL position 7.622735e-04 A vs P0_seed1 7.111256e-04 A, -7.19% reduction; velocity +0.07%; official position factor 7.42x; required <4.2668e-4 A). It degrades VAL position (-7.19%), O position (-17.94%), angle (-12.12%), orientation (-13.07%), COM displacement (-19.43%) and internal KE MAE (-5.54%) with velocity essentially flat (+0.07%); therefore minimal l=2 equivariant block replacement is not the cause and is actively harmful at this training budget.

**Explicit answer (c) — 640 fs NVE internal-heating behavior?**  
R14-FP64 @60k: all_finite=True, max OH=1.1590 A, final T=289.3 K, paired internal KE drift vs Official=+0.0377 eV (95% CI [-0.1353,+0.2133]), model delta KEint=-0.0456 eV, official delta=-0.0833 eV; @best(step 60000) drift=+0.0377 eV. R14-L2 @60k: all_finite=True, max OH=1.1529 A, final T=298.0 K, paired internal KE drift vs Official=+0.0562 eV (95% CI [-0.1313,+0.2330]), model delta KEint=-0.0271 eV, official delta=-0.0833 eV; @best(step 60000) drift=+0.0563 eV. P0_seed1 @60k control: paired internal KE drift vs Official=+0.1888 eV [+0.0316,+0.3471], delta model=+0.1055 eV, official=-0.0833 eV. Official 640 fs NVE reference mean delta internal KE=-0.0833 eV, final T=302.8 K, maxOH=1.1554 A. Training trajectory: at 25k FP64 drift=-0.3174 eV and L2 drift=+3.9473 eV (final T 276.4 K vs 445.5 K); at 60k both new arms' 95% CIs include zero, while P0_seed1 control drift remains significantly positive. Across all new-arm nodes and fixed configs: all finite, zero original OH >1.3 A, zero nearest-O topology changes, and max OH <= 1.16 A.

**Combined verdict:** Neither FP64 training alone nor minimal l=2 equivariance alone is the main cause of the endpoint gap at 60k.

## 6. Anomalies, provenance, manifests, and artifacts

- Post-training audit: `POST_AUDIT_PASS=True`; actual optimizer steps `120000`/120000; errors `0`; protected control unchanged `True`.
- `anomaly_register.csv` entries:
  - `R14-A1-completion-summary` [CORRECTED_POST_COMPLETION] R14-FP64 completion summary hash line formatting bug after all 60,000 steps/artifacts: Formal training finished 60,000 steps and wrote last.pt/final.pt/best.pt/25k/40k/60k snapshots, then raised ValueError formatting a string snapshot key while assembling the final JSON summary (before training_complete.json/status update). → round14_train.py fixed; read-only round14_finalize_completed.py verified exact final payload state/LR/curve/snapshots and wrote training_complete.json/status.json with zero additional optimizer/backward steps. All hashes/artifacts intact. (/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203/runs/round14_fp64_seed1.stdout.log; runs/round14_fp64_seed1/training_complete.json; code/round14_finalize_completed.py)
  - `R14-A1-completion-summary` [CORRECTED_POST_COMPLETION] R14-L2 completion summary hash line formatting bug after all 60,000 steps/artifacts: Formal training finished 60,000 steps and wrote last.pt/final.pt/best.pt/25k/40k/60k snapshots, then raised ValueError formatting a string snapshot key while assembling the final JSON summary (before training_complete.json/status update). → round14_train.py fixed; read-only round14_finalize_completed.py verified exact final payload state/LR/curve/snapshots and wrote training_complete.json/status.json with zero additional optimizer/backward steps. All hashes/artifacts intact. (/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203/runs/round14_l2_seed1.stdout.log; runs/round14_l2_seed1/training_complete.json; code/round14_finalize_completed.py)
  - `R14-01` [TRANSPARENT_IMPLEMENTATION_NOTE] FP64 arm executed as transparent multi-GPU DDP (global batch 8 preserved): Single-process FP64 on shared GPUs measured ~2.4 s/step (~40 h for 60k); formal run used 3 ranks with contiguous global batch-8 slices on devices [0,1,4]. → Sampling signature of global batch-8 matched P0_seed1 exactly; DDP gradient averaging with rank loss weights equals exact global batch-8 gradient; strict 60,000 optimizer steps logged; no protocol variable changed. (results/round14/preflight_audit.json; runs/round14_fp64_seed1/metadata.json; results/round14/post_training_audit.json)
  - `R14-A2-official-eval-retry` [RETRIED_SUCCESSFULLY] Official FP64 evaluation first attempt OOM on densely occupied shared GPU: Official VAL output written but TEST forward hit CUDA OOM on device 5 (26.9 GiB process, 6.5 GiB free while other jobs held GPU memory); eval chain stopped after L2/P0 evaluations completed. → Reran Official-only evaluation with PYTORCH_CUDA_ALLOC_CONF=expandable_segments on free device cuda:4; completed VAL+TEST natively in FP64 with 0 errors and metrics reproduced (VAL pos 1.0333e-4 Å / vel 5.0445e-5 Å/fs; TEST pos 1.0033e-4 Å / vel 5.0445e-5 Å/fs). No model/checkpoint change. (runs/round14_eval_official.log; results/round14/_work/eval/Official__official__val_summary.json; results/round14/_work/eval/Official__official__test_summary.json)
- Deliverables: structured CSV/JSON tables under `results/round14/`; `MANIFEST.json`; `COMPUTE_LOG.json`; `SUMMARY.json`; `DATA_DICTIONARY.md`; plots `plots/fig01..fig07*.png`; `LARGE_ARTIFACTS_EXTERNAL.json` (weights/checkpoints/full states/internal work caches outside Git).
- Live reproduction commands are listed in `results/round14/DATA_DICTIONARY.md`. All node/rollout diagnostics are inference-only; only the 120,000 authorized optimizer steps were executed.

