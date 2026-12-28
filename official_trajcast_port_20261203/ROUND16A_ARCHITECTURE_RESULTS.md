# Round-16A Architecture Screening Results (live report)

Generated: 2026-12-29 02:38:23 +0800  
Scope: frozen 60,000-update screening on Official Water 5 fs, seed1=20261204; three arms total 180,000 updates; no TEST; no automatic extension to 250k, no extra seeds, no 2.5 ns production.

## 1. Design scope / difference table (audited before/at launch)

| Item | Current `16A_dsrtv3_*` implementation | Full DSRT method intent | Status |
|---|---|---|---|
| Proposal–Refinement two-stage | proposal head at layer 2 + final head at layer 4 | required core asset | present |
| Prediction-endpoint-conditioned local relational reconstruction | all 4 blocks consume identical initial geometry tensors; proposal is only used by `SpectralCollective` (q+dq0, v0); layers 3–4 do not rebuild local relations from predicted endpoint | required core asset | **not implemented in this screening — prototype only** |
| Predicted-state-conditioned collective | SpectralCollective future phase active after layer 2 | required core asset | present |
| Fixed physical wavenumber cutoff / S2 tiling consistency | config `spectral_operator='relative'`, `physical_cutoff=None`, `normalization_mode='training_cell'`; verified S2 config exists in `configs/spectral_fixed_physical.json` but is not enabled | required for paper-level cross-size claim | **not active in this screening; deferred** |
| Fixed avg_weighted_degree 17.01 | present | present | present |

Implementation status label: **DSRTv3 backbone screening prototype**, not a complete DSRT method. The audit test confirms all four blocks receive bit-identical initial `r_hat/q_r/rbf/weight` and `collective.spectral_operator=='relative'` (`results/round16/preflight_16a_audit_tests.json`).

## 2. Training status

Completed formal 16A arms: **0/3**. Total 16A steps logged/completed: **0 / 180,000**.

| arm | status | params | batch | micro | grad_accum | steps_logged | last_val_pos_RMSE_A | last_val_vel_RMSE_A_fs | started_at |
|---|---|---|---|---|---|---|---|---|---|
| 16A_official_fp32 | not_started |  |  |  |  | 0 |  |  |  |
| 16A_dsrtv3_direct | running | 1319842 | 8 | 8 | 1 | 0 |  |  | 2026-12-29T02:22:11+0800 |
| 16A_dsrtv3_ballistic | not_started |  |  |  |  | 0 |  |  |  |


`16A_dsrtv3_direct` first launched 2026-12-29 01:51 +0800 on GPU-e021d5a1 (shared card at 100% tenant utilization; after ~30 min no step-2500 evaluation reached). It was interrupted at ~02:21 (preserved under `runs/round16_16A_dsrtv3_direct_seed1_interrupted_0151/` with `failure.json`; no checkpoint) and restarted with identical configuration at 02:22 +0800 on GPU-9e62da9a (process 2773288). `16A_official_fp32` requires `--microbatch-size 2` or 4 on shared GPUs; `16A_dsrtv3_ballistic` is the optional third arm.

## 3. Implementation audits executed

- **Official FP32 random init:** no published weights loaded (151 overlapping weight tensors differ, max abs diff 28.43); same-seed rebuild identical; different-seed max diff 7.10; all floating tensors FP32; 2,258,856 params; `precision=32`, `avg_num_neighbors=89.7544`, e3nn backend.
- **Normalization:** `rms_targets=[0.05754248797893524, 0.013043714687228203]` (exact TRAIN RMS); published checkpoint stores rounded [0.0575,0.0130] (≤0.34% velocity-scale difference, documented). NormalizationLayer in-place target overwrite confirmed; raw targets are cloned before forward; unnormalize `out.target*rms` verified.
- **Independent unit RMSE recheck:** manual reimplementation equals `round16_common.evaluate_val_rmse` to 0.0 on 16 VAL graphs for both smoke checkpoints (official pos 0.05503197 Å / vel 0.01314791 Å/fs; DSRTv3 pos 0.05273319 Å / vel 0.01289647 Å/fs).
- **Time-reversal augmentation consistency:** both architectures call the same `build_reversed_supervised_batch`, use 0.5/0.5 fwd/rev weighting and identical microbatch scaling; reversed targets verified `-dq, -v0` and finite forward; DSRTv3 additionally has proposal loss weight 0.02, official has no proposal head.

## 4. Microbatch gradient accumulation numerical audit

- DSRTv3 direct: micro4 vs full micro8 grad max abs diff `1.49e-8` (rel `8.03e-7`), weight max abs diff `7.45e-9` (rel `2.31e-7`); micro2 vs micro8 grad `1.49e-8` (rel `7.82e-7`), weight `7.45e-9` (rel `6.70e-7`); loss identical; peak memory micro8/4/2 = 7.90/3.99/2.04 GB (effective batch 8 in all).
- Official FP32: full micro8 OOM on shared 95 GB card (other tenants 58 GB + 13.7 GB 16B job; 22.4 GB allocation failed); micro4 vs micro2 grad max abs diff `1.86e-9` (rel `2.61e-7`), weight max abs diff **0.0**, loss identical; peak memory micro4/2 = 12.27/6.21 GB. Official formal arm must use microbatch 2 (4 on freer card), preserving effective batch 8.

## 5. Inference speed / FLOPs audit (smoke checkpoints; to be repeated on final 60k checkpoints)

| model | batch1_ms | batch8_ms | flops_batch1 |
|---|---|---|---|
| official_fp64 (published) | 187.513 |  | 25639774208 |
| official_fp32 smoke | 37.1763 | 246.594 | 25639774208 |
| dsrtv3_direct smoke | 37.2538 | 106.277 | 12456930304 |


Ratios (batch-1 gate protocol, Round-11 convention): `{"official_fp64_over_official_fp32_batch1": 5.043884546678694, "official_fp64_over_dsrtv3_direct_batch1": 5.033395324814266, "official_fp32_over_dsrtv3_direct_batch1": 0.997920408017401}`. Note these are noisy shared-GPU smoke numbers; the final gate speed ratio will be measured on trained 60k checkpoints.

## 6. Pre-registered screening gate and current verdict

- VAL1250 position RMSE `< 2.5e-4 Å` (≥65% reduction vs P0_seed1 60k 7.11e-4 Å);
- parameters `≤ 2.65M` (DSRTv3 1,319,842; official FP32 2,258,856 — both satisfy);
- inference speedup vs Official FP64 `≥ 2×` (smoke DSRTv3 5.03×; final pending); same-precision FP32 speed reported.

**Current verdict: PENDING — no 60k arm has completed yet; no gate pass/fail claim is made.**

