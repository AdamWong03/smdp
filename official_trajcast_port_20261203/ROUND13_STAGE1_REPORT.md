# ROUND13_STAGE1_REPORT

Round 13 Stage 1 — single-variable controlled training of the finite-time propagation output baseline $\alpha,\beta$ for DSRT. Execution date 2026-12-22 CST; branch `research/official-trajcast-port-20261203`; starting commit from Round 12 `3604fb77d3e0e9586ec83b18be1d8d118e6ab7f5`.

## 0. Scope, strict boundaries, and preflight gate

- **Only variable changed:** Proposal output baseline $\Delta q_{0,i}=hV_{\mathrm{COM},i}+h\alpha u_i+s_q\,\mathrm{center}(proposal_{q,i})$ and $v_{0,i}=V_{\mathrm{COM},i}+\beta u_i+s_v\,\mathrm{center}(proposal_{v,i})$, with $u_i=v_i-V_{\mathrm{COM}}$ and unchanged refinement $\Delta\hat q=\Delta q_0+s_q\mathrm{center}(corr_q)$, $\hat v'=v_0+s_v\mathrm{center}(corr_v)$.
- **Architecture unchanged:** production `GatedGeometryRelationalBlock` × 2 proposal + 2 refinement, `EndpointHead` proposal/correction, relation encoding, `SpectralCollective` (`collective_context=spectral_future`, production default `spectral_operator=relative`); 2,365,642 trainable parameters per model, identical state_dict keys to production `RelationalTransition`.
- **Loss/optimizer/precision/data unchanged:** `mass_weighted` final loss + `proposal_weight=0.02`; checkpoint selection on unweighted normalized final endpoint loss over official VAL1250; no TEST selection; FP32 with `allow_tf32=False` and no AMP; `AdamW(lr=3e-4, weight_decay=0.0, amsgrad=True)`, batch size 8, `grad_clip=10.0`; Official P:64 Water 5 fs 6 Å, train=5000/val=1250/test=1000. Frozen $s_q=0.05754248797893524$, $s_v=0.013043714687228203$ identical across all versions; loss scales `mass_weighted` identical `[0.0722152963, 0.0157849174]`.
- **Training scope:** 8 independent from-scratch runs = {P0,P1,P2,P3} × {seed1=20261204, seed2=20261214} × 25,000 optimizer steps = **200,000 optimizer steps total**. No checkpoint initialization was used. All 8 started from the same seed-specific initialization and identical data order; seed alignment audit:
  - seed1: init hash identical across variants=True (`4d0cf95e0be9623b…`); first-batch hash identical=True (`47c771c90a3f0119…`).
  - seed2: init hash identical across variants=True (`5f11eec8a5d4e8bd…`); first-batch hash identical=True (`afbc99cda2f34959…`).
- **Stage 2:** NOT started. No additional exploratory/extra runs were launched. Every run stopped at exactly 25,000 optimizer steps; total = 200,000.

### P0 preflight gate (executed and PASS before GPU training)

- Preflight test log: `results/round13/tests/test_round13_preflight.log` — **ALL PASS 5/5**.
- P0 equivalence to production `RelationalTransition`, same weights and same 2-frame VAL batch: max abs diff `7.152557e-07`, max global relative diff `7.302954e-07` (< `1e-6`).
- COM consistency P0/P1/P2/P3 (proposal and final, FP32): max |COM(Δq) − hV_COM| = `1.311e-09` Å; max |COM(v) − V_COM| = `1.410e-10` Å/fs; all variants below tolerance `1e-5`.
- 100k scheduler seamless resume test: initial lr `1.0e-05`, lr at step 25,000 `0.000263534058` (= expected), lr after resume +100 steps `0.000263223677`, resumed-vs-uninterrupted max diff `0.0e+00`, lr at 100,000 `1.0e-05`.
- P3 fit strictly TRAIN-5000 only (P:64 float64, `u_i=v_i−V_COM`, unweighted mean over atoms/components): **α_COM\* = `0.611736306101146`**, **β_COM\* = `0.1767698740047126`**. No VAL/TEST entered the fit; VAL is only evaluated afterward in the table below.
- Post-training audit: `POST_AUDIT_PASS=True`, errors `0`, total stage-1 steps `200000`, each run `optimizer_steps=25000`, scheduler `last_epoch=25000` under `total_scheduler_steps=100000`, full model/optimizer/scheduler/RNG state present and reloadable.

**TRAIN/VAL target-RMS comparison (P3 fixed coefficients; residual after subtracting baseline):**

| Split | Baseline | Pos residual RMS (Å) | Vel residual RMS (Å/fs) | R_q (res/direct) | R_v (res/direct) |
|---|---|---:|---:|---:|---:|
| train | absolute_zero_baseline | 0.05754249 | 0.01304372 | 1.0000 | 1.0000 |
| train | P0_alpha1_beta1 | 0.04857943 | 0.01673920 | 0.8442 | 1.2833 |
| train | P1_alpha0_beta0 | 0.05754249 | 0.01304371 | 1.0000 | 1.0000 |
| train | P2_alpha1_beta0 | 0.04857943 | 0.01304371 | 0.8442 | 1.0000 |
| train | P3_TRAIN_only_COM_optimal | 0.04145265 | 0.01283816 | 0.7204 | 0.9842 |
| val | absolute_zero_baseline | 0.05740649 | 0.01302850 | 1.0000 | 1.0000 |
| val | P0_alpha1_beta1 | 0.04867607 | 0.01678118 | 0.8479 | 1.2880 |
| val | P1_alpha0_beta0 | 0.05740649 | 0.01302850 | 1.0000 | 1.0000 |
| val | P2_alpha1_beta0 | 0.04867607 | 0.01302850 | 0.8479 | 1.0000 |
| val | P3_TRAIN_only_COM_optimal | 0.04147355 | 0.01283710 | 0.7225 | 0.9853 |

P3 lowers the TRAIN residual target RMS to 72.0% of direct for position and 98.4% for velocity (vs P0 84.4% and 128.3%); P1/P2/P3 all share exactly the same $s_q,s_v$. P1 differs negligibly from absolute-zero baseline at RMS level because Water input frames have near-zero mass-weighted COM velocity.

## 1. Training runs and 25k learning curves

All runs selected best checkpoint at step 25,000 (best.pt = stage1_final weights; separately saved stage1_final, epoch20, optimizer, scheduler and RNG states).

| Run | Variant | Seed | α | β | Optimizer steps | Best step | Final VAL pos RMSE (Å) | Final VAL vel RMSE (Å/fs) | Selection loss | Elapsed (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0_seed1 | P0 | seed1 | 1.000000 | 1.000000 | 25000 | 25000 | 1.1778e-03 | 3.8652e-04 | 6.485137e-04 | 160.5 |
| P0_seed2 | P0 | seed2 | 1.000000 | 1.000000 | 25000 | 25000 | 1.3105e-03 | 3.8998e-04 | 7.062861e-04 | 160.5 |
| P1_seed1 | P1 | seed1 | 0.000000 | 0.000000 | 25000 | 25000 | 1.1515e-03 | 3.8386e-04 | 6.332420e-04 | 160.5 |
| P1_seed2 | P1 | seed2 | 0.000000 | 0.000000 | 25000 | 25000 | 1.2178e-03 | 3.7550e-04 | 6.383254e-04 | 160.5 |
| P2_seed1 | P2 | seed1 | 1.000000 | 0.000000 | 25000 | 25000 | 1.1470e-03 | 3.8742e-04 | 6.397603e-04 | 223.8 |
| P2_seed2 | P2 | seed2 | 1.000000 | 0.000000 | 25000 | 25000 | 1.0163e-03 | 3.5329e-04 | 5.227677e-04 | 223.8 |
| P3_seed1 | P3 | seed1 | 0.611736 | 0.176770 | 25000 | 25000 | 1.0570e-03 | 3.6217e-04 | 5.541835e-04 | 223.9 |
| P3_seed2 | P3 | seed2 | 0.611736 | 0.176770 | 25000 | 25000 | 1.0810e-03 | 3.4932e-04 | 5.350834e-04 | 154.7 |

Elapsed seconds include shared-GPU wait/resume and validation every 2500 steps; all runs completed exactly 25,000 optimizer steps. No NaN/Inf gradients occurred in any interval (`nan_inf_count=0` all 80 curve rows; gradient stats also in `learning_curves.csv`). Final interval gradient mean/p95/max are ~`0.34–0.42 / 0.60–0.75 / 1.04–1.61` after clipping statistics; no instability.

**25k VAL1250 learning curve (seed mean ×10⁻³; each row is the mean of seed1 and seed2 at that checkpoint):**

| Step | P0 pos | P0 vel | P1 pos | P1 vel | P2 pos | P2 vel | P3 pos | P3 vel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2500 | 5.839 | 1.777 | 7.139 | 1.876 | 5.667 | 1.685 | 6.737 | 1.900 |
| 5000 | 2.700 | 0.921 | 2.994 | 0.860 | 2.670 | 0.836 | 2.614 | 0.846 |
| 7500 | 2.210 | 0.767 | 2.364 | 0.737 | 2.034 | 0.673 | 2.119 | 0.724 |
| 10000 | 2.149 | 0.669 | 1.853 | 0.637 | 1.967 | 0.619 | 1.984 | 0.684 |
| 12500 | 2.588 | 0.609 | 1.980 | 0.583 | 1.858 | 0.565 | 2.122 | 0.581 |
| 15000 | 2.031 | 0.544 | 2.048 | 0.541 | 2.028 | 0.603 | 1.791 | 0.510 |
| 17500 | 1.567 | 0.491 | 1.701 | 0.537 | 1.485 | 0.504 | 1.451 | 0.471 |
| 20000 | 1.355 | 0.452 | 1.457 | 0.474 | 1.357 | 0.434 | 1.423 | 0.431 |
| 22500 | 1.455 | 0.425 | 1.355 | 0.425 | 1.216 | 0.413 | 1.423 | 0.384 |
| 25000 | 1.244 | 0.388 | 1.185 | 0.380 | 1.082 | 0.370 | 1.069 | 0.356 |

All variants decrease strongly through 25k; at 25k P2/P3 have lower seed-mean position and velocity than P0 by ~13–17% / ~5–9%, consistent with endpoint tables below. Endpoint RMSE at 25k (~`1.1–1.3e-3 Å` position) is still much larger than production 50k DSRT (~`4.2e-4 Å`) because this Stage-1 schedule is stopped at 25k while LR is still `2.64e-4` (the 100k cosine schedule is only at 25k/100k). This stage is designed to compare parameterizations at matched early optimization, not to claim final convergence.

## 2. Endpoint accuracy: VAL1250 and TEST1000 overall + H/O

Primary RMSE is global `sqrt(mean atom-component MSE)`; inferential evaluation is inference-only using `best.pt` (same weights as `stage1_final.pt` since all best_step=25000).

**VAL1250 (1250 frames; 13 checkpoints' official reference from Round 12):**

| Run | Pos RMSE (Å) | Vel RMSE (Å/fs) | H pos (Å) | O pos (Å) | H vel (Å/fs) | O vel (Å/fs) |
|---|---:|---:|---:|---:|---:|---:|
| P0_seed1 | 1.1778e-03 | 3.8652e-04 | 1.4329e-03 | 2.3497e-04 | 4.6976e-04 | 8.2698e-05 |
| P0_seed2 | 1.3105e-03 | 3.8998e-04 | 1.5959e-03 | 2.4249e-04 | 4.7307e-04 | 9.3066e-05 |
| P1_seed1 | 1.1515e-03 | 3.8386e-04 | 1.4009e-03 | 2.2926e-04 | 4.6657e-04 | 8.1691e-05 |
| P1_seed2 | 1.2178e-03 | 3.7550e-04 | 1.4790e-03 | 2.7233e-04 | 4.5615e-04 | 8.2828e-05 |
| P2_seed1 | 1.1470e-03 | 3.8742e-04 | 1.3877e-03 | 3.0852e-04 | 4.6853e-04 | 1.0603e-04 |
| P2_seed2 | 1.0163e-03 | 3.5329e-04 | 1.2340e-03 | 2.3033e-04 | 4.2888e-04 | 8.0943e-05 |
| P3_seed1 | 1.0570e-03 | 3.6217e-04 | 1.2853e-03 | 2.1875e-04 | 4.4037e-04 | 7.5050e-05 |
| P3_seed2 | 1.0810e-03 | 3.4932e-04 | 1.3076e-03 | 2.9349e-04 | 4.2212e-04 | 9.8513e-05 |
| **Official (reference)** | **1.0276e-04** | **5.1039e-05** | **1.2392e-04** | **3.1130e-05** | **6.1809e-05** | **1.3194e-05** |

**TEST1000 (1000 frames):**

| Run | Pos RMSE (Å) | Vel RMSE (Å/fs) | H pos (Å) | O pos (Å) | H vel (Å/fs) | O vel (Å/fs) |
|---|---:|---:|---:|---:|---:|---:|
| P0_seed1 | 1.1738e-03 | 3.8756e-04 | 1.4279e-03 | 2.3494e-04 | 4.7106e-04 | 8.2488e-05 |
| P0_seed2 | 1.3071e-03 | 3.8950e-04 | 1.5916e-03 | 2.4266e-04 | 4.7241e-04 | 9.3787e-05 |
| P1_seed1 | 1.1486e-03 | 3.8442e-04 | 1.3974e-03 | 2.2788e-04 | 4.6723e-04 | 8.2000e-05 |
| P1_seed2 | 1.2146e-03 | 3.7496e-04 | 1.4750e-03 | 2.7225e-04 | 4.5548e-04 | 8.2832e-05 |
| P2_seed1 | 1.1415e-03 | 3.8752e-04 | 1.3806e-03 | 3.1067e-04 | 4.6856e-04 | 1.0689e-04 |
| P2_seed2 | 1.0115e-03 | 3.5315e-04 | 1.2280e-03 | 2.3000e-04 | 4.2869e-04 | 8.1212e-05 |
| P3_seed1 | 1.0547e-03 | 3.6253e-04 | 1.2824e-03 | 2.1883e-04 | 4.4080e-04 | 7.5284e-05 |
| P3_seed2 | 1.0744e-03 | 3.4956e-04 | 1.2991e-03 | 2.9601e-04 | 4.2236e-04 | 9.9048e-05 |
| **Official (reference)** | **1.0033e-04** | **5.0445e-05** | **1.2089e-04** | **3.1135e-05** | **6.1079e-05** | **1.3145e-05** |

### Relative to P0 and statistical threshold (pre-registered: ≥2% RMSE improvement vs P0 same seed + paired-frame bootstrap 95% CI excluding 0, both seeds required)

| Variant | Split | Metric | Seed1 improvement | Seed2 improvement | Mean | Both seeds pass threshold |
|---|---|---|---:|---:|---:|---|
| P1 | val | position_RMSE_A | +2.23% | +7.07% | +4.65% | YES |
| P1 | val | velocity_RMSE_A_fs | +0.69% | +3.71% | +2.20% | no |
| P1 | val | H_position_RMSE_A | +2.23% | +7.32% | +4.78% | YES |
| P1 | val | O_position_RMSE_A | +2.43% | -12.30% | -4.94% | no |
| P1 | val | H_velocity_RMSE_A_fs | +0.68% | +3.58% | +2.13% | no |
| P1 | val | O_velocity_RMSE_A_fs | +1.22% | +11.00% | +6.11% | no |
| P1 | test | position_RMSE_A | +2.15% | +7.08% | +4.61% | YES |
| P1 | test | velocity_RMSE_A_fs | +0.81% | +3.73% | +2.27% | no |
| P1 | test | H_position_RMSE_A | +2.14% | +7.33% | +4.73% | YES |
| P1 | test | O_position_RMSE_A | +3.00% | -12.19% | -4.60% | no |
| P1 | test | H_velocity_RMSE_A_fs | +0.81% | +3.58% | +2.20% | no |
| P1 | test | O_velocity_RMSE_A_fs | +0.59% | +11.68% | +6.14% | no |
| P2 | val | position_RMSE_A | +2.62% | +22.45% | +12.53% | YES |
| P2 | val | velocity_RMSE_A_fs | -0.23% | +9.41% | +4.59% | no |
| P2 | val | H_position_RMSE_A | +3.15% | +22.67% | +12.91% | YES |
| P2 | val | O_position_RMSE_A | -31.30% | +5.02% | -13.14% | no |
| P2 | val | H_velocity_RMSE_A_fs | +0.26% | +9.34% | +4.80% | no |
| P2 | val | O_velocity_RMSE_A_fs | -28.22% | +13.03% | -7.60% | no |
| P2 | test | position_RMSE_A | +2.75% | +22.62% | +12.69% | YES |
| P2 | test | velocity_RMSE_A_fs | +0.01% | +9.33% | +4.67% | no |
| P2 | test | H_position_RMSE_A | +3.31% | +22.84% | +13.08% | YES |
| P2 | test | O_position_RMSE_A | -32.23% | +5.22% | -13.51% | no |
| P2 | test | H_velocity_RMSE_A_fs | +0.53% | +9.25% | +4.89% | no |
| P2 | test | O_velocity_RMSE_A_fs | -29.58% | +13.41% | -8.09% | no |
| P3 | val | position_RMSE_A | +10.25% | +17.51% | +13.88% | YES |
| P3 | val | velocity_RMSE_A_fs | +6.30% | +10.43% | +8.36% | YES |
| P3 | val | H_position_RMSE_A | +10.30% | +18.06% | +14.18% | YES |
| P3 | val | O_position_RMSE_A | +6.90% | -21.03% | -7.06% | no |
| P3 | val | H_velocity_RMSE_A_fs | +6.26% | +10.77% | +8.51% | YES |
| P3 | val | O_velocity_RMSE_A_fs | +9.25% | -5.85% | +1.70% | no |
| P3 | test | position_RMSE_A | +10.15% | +17.81% | +13.98% | YES |
| P3 | test | velocity_RMSE_A_fs | +6.46% | +10.25% | +8.36% | YES |
| P3 | test | H_position_RMSE_A | +10.19% | +18.38% | +14.29% | YES |
| P3 | test | O_position_RMSE_A | +6.86% | -21.99% | -7.56% | no |
| P3 | test | H_velocity_RMSE_A_fs | +6.42% | +10.59% | +8.51% | YES |
| P3 | test | O_velocity_RMSE_A_fs | +8.73% | -5.61% | +1.56% | no |

Relative to Official VAL, P3 seed-mean is still `10.4×` for position (`1.0690e-03` vs `1.0276e-04 Å`) and `7.0×` for velocity (`3.5574e-04` vs `5.1039e-05 Å/fs`); all DSRT 25k runs remain far from Official at this early stage. Relative ordering within the controlled experiment is therefore the meaningful result.

## 3. Molecular geometry, motion modes, and kinetic energy (VAL1250 seed mean)

| Metric | P0 | P1 | P2 | P3 | Official (where available) |
|---|---:|---:|---:|---:|---:|
| O–H bond RMSE (Å) | 0.00148653 | 0.00139743 | 0.00120454 | 0.00127812 | 0.000106612 |
| H–O–H angle RMSE (°) | 0.131405 | 0.127582 | 0.115 | 0.118115 | 0.0113729 |
| H–H intramolecular RMSE (Å) | 0.00233573 | 0.00207795 | 0.00170311 | 0.0017682 | 0.000148923 |
| COM displacement RMSE (Å) | 0.000369148 | 0.000370781 | 0.000435912 | 0.00040036 | 4.61003e-05 |
| Kabsch orientation error mean (°) | 0.354666 | 0.341743 | 0.32578 | 0.30458 | 0.0292125 |
| Disp. trans RMS (Å) | 0.000369148 | 0.000370781 | 0.000435912 | 0.00040036 | 4.61003e-05 |
| Disp. rot RMS (Å) | 0.00136702 | 0.00134545 | 0.00120606 | 0.0011503 | 0.000120813 |
| Disp. internal RMS (Å) | 0.00155783 | 0.00146223 | 0.00129629 | 0.00133894 | 0.000120449 |
| Vel. trans RMS (Å/fs) | 0.000128037 | 0.000118742 | 0.000145587 | 0.000132232 | 1.99642e-05 |
| Vel. rot tangential RMS (Å/fs) | 0.000476452 | 0.000467285 | 0.000441027 | 0.000428391 | 5.96605e-05 |
| Vel. internal RMS (Å/fs) | 0.000447329 | 0.000436454 | 0.000428606 | 0.000409525 | 6.06801e-05 |
| Vel. O–H stretch RMS (Å/fs) | 0.000404052 | 0.000395435 | 0.000401027 | 0.000369991 | 5.79783e-05 |
| Vel. bending RMS (Å/fs) | 0.000764626 | 0.000748446 | 0.000707547 | 0.00069208 | 9.61282e-05 |
| KE trans MAE/molecule (eV) | 0.000686671 | 0.000597639 | 0.000749212 | 0.000677935 | — |
| KE rot MAE/molecule (eV) | 0.00106112 | 0.00100399 | 0.000937236 | 0.000933555 | — |
| KE internal MAE/molecule (eV) | 0.00102933 | 0.000980319 | 0.000972638 | 0.000927136 | — |
| KE total MAE/molecule (eV) | 0.00175993 | 0.00166444 | 0.00168203 | 0.00163949 | — |

Signed frame-total KE errors (mean over frames; positive = predicted KE − reference KE):

| Run | ΔKE trans (eV) | ΔKE rot (eV) | ΔKE internal (eV) | ΔKE total (eV) |
|---|---:|---:|---:|---:|
| P0_seed1 | -0.01121 | -0.00039 | -0.00133 | -0.01293 |
| P0_seed2 | +0.02468 | -0.04815 | -0.03310 | -0.05657 |
| P1_seed1 | -0.00189 | -0.01509 | -0.01104 | -0.02801 |
| P1_seed2 | -0.00424 | -0.02926 | +0.00504 | -0.02846 |
| P2_seed1 | +0.00000 | +0.01763 | +0.01664 | +0.03428 |
| P2_seed2 | -0.00387 | -0.01599 | -0.00060 | -0.02046 |
| P3_seed1 | -0.00322 | -0.00600 | -0.01003 | -0.01925 |
| P3_seed2 | -0.00786 | -0.03248 | -0.01005 | -0.05038 |

P3/P2 improve bond, angle, H–H, rotational/internal displacement and rotational/internal velocity errors relative to P0, but the COM displacement error is not improved (P0 mean `3.69e-4 Å`, P3 `4.00e-4 Å`; P2 `4.36e-4 Å`). KE MAE per molecule is lowest for P3 across trans/rot/internal/total; KE biases are small per frame but not identical across variants.

## 4. Proposal vs refinement decomposition (VAL/TEST seed mean)

| Variant | Split | Prop pos RMSE (Å) | Prop vel RMSE (Å/fs) | Prop H pos / O pos (Å) | Prop H vel / O vel (Å/fs) | Final/proposal gain pos | gain vel | Gain H/O pos | Cos corr–(target−prop) pos / vel | Corr/proposal-error ratio pos / vel |
|---|---|---:|---:|---|---|---:|---:|---:|---|---|
| P0 | val | 5.8116e-03 | 1.8679e-03 | 7.0499e-03 / 1.3807e-03 | 2.2646e-03 / 4.5459e-04 | 0.9541 | 0.9568 | 0.9538 / 0.9694 | 0.9768 / 0.9782 | 0.9718 / 0.9750 |
| P0 | test | 5.7132e-03 | 1.8297e-03 | 6.9297e-03 / 1.3662e-03 | 2.2179e-03 / 4.5045e-04 | 0.9528 | 0.9549 | 0.9524 / 0.9688 | 0.9761 / 0.9772 | 0.9726 / 0.9756 |
| P1 | val | 5.6144e-03 | 1.8856e-03 | 6.8177e-03 / 1.2650e-03 | 2.2910e-03 / 4.0804e-04 | 0.9555 | 0.9591 | 0.9554 / 0.9608 | 0.9775 / 0.9793 | 0.9744 / 0.9749 |
| P1 | test | 5.5292e-03 | 1.8465e-03 | 6.7140e-03 / 1.2484e-03 | 2.2432e-03 / 4.0365e-04 | 0.9543 | 0.9573 | 0.9542 / 0.9600 | 0.9769 / 0.9784 | 0.9747 / 0.9752 |
| P2 | val | 5.4746e-03 | 1.7443e-03 | 6.6476e-03 / 1.2340e-03 | 2.1131e-03 / 4.4011e-04 | 0.9602 | 0.9537 | 0.9604 / 0.9461 | 0.9799 / 0.9766 | 0.9763 / 0.9751 |
| P2 | test | 5.3901e-03 | 1.7104e-03 | 6.5446e-03 / 1.2198e-03 | 2.0715e-03 / 4.3660e-04 | 0.9594 | 0.9519 | 0.9596 / 0.9444 | 0.9795 / 0.9756 | 0.9775 / 0.9757 |
| P3 | val | 5.5099e-03 | 1.7589e-03 | 6.6988e-03 / 1.1324e-03 | 2.1312e-03 / 4.4127e-04 | 0.9622 | 0.9584 | 0.9624 / 0.9462 | 0.9810 / 0.9790 | 0.9776 / 0.9792 |
| P3 | test | 5.4185e-03 | 1.7248e-03 | 6.5871e-03 / 1.1215e-03 | 2.0894e-03 / 4.3757e-04 | 0.9613 | 0.9567 | 0.9615 / 0.9448 | 0.9805 / 0.9781 | 0.9794 / 0.9800 |

Refinement reduces proposal error by ~94–97% in every variant and remains well aligned (cosine ~0.974–0.984), with correction/proposal-error ratio ~0.96–0.98. P3's proposal itself is also lower than P0 (`5.51e-3` vs `5.81e-3 Å` VAL), and its refinement gain is slightly larger; no information-flow collapse or sign reversal by variant.

## 5. Collective module: epoch20 and best, leave-collective-out single-step change

Relative residual = `RMS(ds)/RMS(s_pre)` / `RMS(dv)/RMS(v_pre)` before adding collective residual; `ΔPos/ΔVel` = endpoint RMSE(with collective) − RMSE(without collective), negative = collective helps. Full VAL1250; instrumented forward only, weights unchanged.

| Run | Label | rel scalar residual | rel vector residual | Output-change pos / vel RMS | ΔPos with−without (Å) | ΔVel with−without (Å/fs) |
|---|---|---:|---:|---|---:|---:|
| P0_seed1 | epoch20 | 0.07088 | 0.000485 | 1.4935e-03 / 5.6644e-04 | -3.792e-04 | -2.427e-04 |
| P0_seed1 | best | 0.06990 | 0.000576 | 1.5812e-03 / 6.3411e-04 | -8.121e-04 | -3.609e-04 |
| P0_seed2 | epoch20 | 0.07633 | 0.000521 | 1.9330e-03 / 7.7717e-04 | -8.181e-04 | -3.934e-04 |
| P0_seed2 | best | 0.06961 | 0.000691 | 1.5464e-03 / 5.7018e-04 | -7.426e-04 | -3.077e-04 |
| P1_seed1 | epoch20 | 0.07280 | 0.001149 | 1.6676e-03 / 5.8354e-04 | -6.809e-04 | -2.601e-04 |
| P1_seed1 | best | 0.07083 | 0.001486 | 1.4016e-03 / 5.7909e-04 | -6.941e-04 | -3.116e-04 |
| P1_seed2 | epoch20 | 0.08173 | 0.001271 | 1.6256e-03 / 6.3179e-04 | -6.684e-04 | -2.878e-04 |
| P1_seed2 | best | 0.07265 | 0.001631 | 1.2679e-03 / 5.0184e-04 | -5.256e-04 | -2.505e-04 |
| P2_seed1 | epoch20 | 0.07661 | 0.000991 | 1.6725e-03 / 6.6363e-04 | -5.888e-04 | -3.006e-04 |
| P2_seed1 | best | 0.06620 | 0.000914 | 1.2360e-03 / 4.6642e-04 | -5.143e-04 | -2.104e-04 |
| P2_seed2 | epoch20 | 0.07437 | 0.000749 | 1.8605e-03 / 7.2143e-04 | -7.797e-04 | -3.439e-04 |
| P2_seed2 | best | 0.07246 | 0.001005 | 1.1873e-03 / 4.7628e-04 | -5.237e-04 | -2.340e-04 |
| P3_seed1 | epoch20 | 0.07489 | 0.000741 | 1.9522e-03 / 7.6496e-04 | -6.926e-04 | -3.815e-04 |
| P3_seed1 | best | 0.06319 | 0.000830 | 1.1230e-03 / 4.4144e-04 | -4.492e-04 | -1.957e-04 |
| P3_seed2 | epoch20 | 0.07594 | 0.000844 | 1.7351e-03 / 6.2216e-04 | -7.301e-04 | -2.803e-04 |
| P3_seed2 | best | 0.06649 | 0.001133 | 9.7531e-04 / 3.7164e-04 | -3.840e-04 | -1.499e-04 |

Collective scalar residual seed gaps (seed1 − seed2):

| Variant | Label | Seed1 relS | Seed2 relS | Gap | Ratio |
|---|---|---:|---:|---:|---:|
| P0 | epoch20 | 0.070876 | 0.076331 | -0.005455 | 0.9285 |
| P0 | best | 0.069898 | 0.069608 | +0.000290 | 1.0042 |
| P1 | epoch20 | 0.072795 | 0.081729 | -0.008934 | 0.8907 |
| P1 | best | 0.070832 | 0.072649 | -0.001817 | 0.9750 |
| P2 | epoch20 | 0.076613 | 0.074368 | +0.002245 | 1.0302 |
| P2 | best | 0.066204 | 0.072459 | -0.006255 | 0.9137 |
| P3 | epoch20 | 0.074892 | 0.075935 | -0.001044 | 0.9863 |
| P3 | best | 0.063193 | 0.066486 | -0.003293 | 0.9505 |

Collective scalar residual is active at ~0.063–0.073 at best (0.070–0.082 at epoch20) across all runs (much larger than the 50k continuation values ~0.007–0.018 because Stage 1 is only 25k), and leaving collective out worsens both position and velocity RMSE for every run at epoch20 and best. Seed gaps in collective scalar residual are small overall (best gap 0.0003–0.0063; max relative 9.1%), with P3 having the lowest best mean relS (`~0.0648`) and smallest epoch20 gap (`−0.0010`), but P0 best gap is already tiny (`+0.0003`), so collective seed differentiation is largely absent at 25k for all variants rather than uniquely closed by one variant.

## 6. 640 fs NVE short rollouts (16 fixed VAL configurations, K=0..128, 5 fs step, round6-com-v1 momentum)

| Run | Finite all 16 | Max original O–H (Å) | O–H >1.3 Å K-events | Nearest-O changed events | Paired ΔKE_internal vs Official at 640 fs, mean ± SD (eV) | Bootstrap 95% CI (eV) | Final T mean (K) | Mean ΔT (K) | <v0·v640> mean |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| P0_seed1 | True | 1.1523 | 0 | 0 | +1.3984 ± 0.4065 | [+1.2140, +1.5995] | 355.0 | +49.5 | +0.002 |
| P0_seed2 | True | 1.1451 | 0 | 0 | -0.3243 ± 0.2297 | [-0.4354, -0.2116] | 284.3 | -21.2 | -0.017 |
| P1_seed1 | True | 1.1529 | 0 | 0 | +0.4940 ± 0.3332 | [+0.3385, +0.6479] | 296.6 | -8.9 | -0.005 |
| P1_seed2 | True | 1.1508 | 0 | 0 | +0.7088 ± 0.3655 | [+0.5344, +0.8695] | 269.0 | -36.5 | +0.005 |
| P2_seed1 | True | 1.1497 | 0 | 0 | +1.2582 ± 0.3673 | [+1.0806, +1.4387] | 431.5 | +126.0 | -0.010 |
| P2_seed2 | True | 1.1629 | 0 | 0 | +1.5436 ± 0.5268 | [+1.3120, +1.8161] | 343.6 | +38.1 | +0.006 |
| P3_seed1 | True | 1.1470 | 0 | 0 | +0.6428 ± 0.3658 | [+0.4676, +0.8222] | 313.3 | +7.8 | +0.001 |
| P3_seed2 | True | 1.1570 | 0 | 0 | +0.2323 ± 0.2515 | [+0.1130, +0.3549] | 276.1 | -29.4 | -0.016 |

Seed gaps in paired internal KE drift:

| Variant | Seed1 mean (eV) | Seed2 mean (eV) | Seed1−Seed2 (eV) |
|---|---:|---:|---:|
| P0 | +1.3984 | -0.3243 | +1.7227 |
| P1 | +0.4940 | +0.7088 | -0.2148 |
| P2 | +1.2582 | +1.5436 | -0.2854 |
| P3 | +0.6428 | +0.2323 | +0.4104 |

All 8 runs are finite on all 16 configurations, with **zero original O–H >1.3 Å events and zero nearest-O assignment changes**; maximum original O–H bond length is `1.1451–1.1629 Å`. Velocity autocorrelation at 640 fs is ~0 as expected. Internal KE drift at 25k is much noisier/larger than at production 50k (Round 12 50k B ~`0.03–0.12 eV`): P0 has strong seed divergence (`+1.398 eV` seed1 vs `−0.324 eV` seed2, gap `1.72 eV`), P2 has large positive drift both seeds (`+1.258/+1.544 eV`), P1 is `+0.494/+0.709 eV`, and P3 is `+0.643/+0.232 eV`. P3 has the lowest mean absolute drift (`0.437 eV` vs P0 `0.861 eV`) and reduces the P0 seed gap by ~76% (to `0.41 eV`), but positive residual heating remains and 2 seeds/16 configs is descriptive. NVE final temperatures can rise to `431.5 K` (P2_seed1, mean ΔT `+126 K`) and `355.0 K` (P0_seed1, `+49.5 K`) despite zero topology failures; this is consistent with unconverged 25k dynamics, not a solved stable production model.

## 7. Answers to the three required diagnostic questions

### (a) Do P1/P2/P3 reduce position/velocity RMSE vs P0 beyond the pre-registered significance threshold?

- **Position: yes for P1, P2, and P3 on both seeds and both VAL/TEST.** All three pass pre-registered criterion (≥2% improvement vs P0 same seed + paired-frame bootstrap 95% CI excluding 0; both seeds). Seed-mean VAL position improvements: **P1 +4.65%**, **P2 +12.53%**, **P3 +13.88%**; TEST: P1 +4.61%, P2 +12.69%, P3 +13.98%.
- **Velocity: only P3 passes on both seeds and both splits.** Seed-mean VAL velocity improvement: P1 +2.20% (seed1 only +0.69%, fails), P2 +4.59% (seed1 −0.23%, fails), **P3 +8.36%** (seed1 +6.30%, seed2 +10.43%, both CIs exclude 0; TEST +8.36%). Thus **P3 is the only variant that achieves both position and velocity robust improvement across both seeds**.
- Per-seed CIs and exact deltas are in `results/round13/significance_by_seed.csv` / `significance_tests.json`; with n=2 seeds this is seed-consistency evidence, not population inference.

### (b) Do O atoms improve synchronously, or only H?

- **H improves robustly; O does not improve synchronously and is seed-mixed / sometimes markedly worse.**
- P3 VAL seed-mean: H pos `+14.18%`, H vel `+8.51%` (both seeds pass threshold), but **O pos seed1 +6.90%, seed2 −21.03%** (mean −7.06%), and **O vel seed1 +9.25%, seed2 −5.85%** (mean +1.70%) — neither passes both seeds.
- P2 VAL: H pos `+12.91%` (both seeds pass), but **O pos seed1 −31.30%, seed2 +5.02%**; O vel seed1 −28.22%, seed2 +13.03% (fails). P1 VAL: H pos `+4.78%` (both pass), O pos seed1 +2.43%, seed2 −12.30% (fails); O vel seed1 +1.22%, seed2 +11.00%.
- Therefore the endpoint RMSE gain is **driven by H** (H has 2/3 atoms and dominant total MSE); O error does **not** show a consistent improvement, and for P2 seed1 O position is ~31% worse than P0. This is important for Stage-2 selection: a lower overall RMSE does not imply uniformly better O dynamics.

### (c) Do seed differences in collective residual and 640 fs internal heating close?

- **Collective residual:** best-checkpoint scalar relative residuals are `~0.063–0.073` (epoch20 `~0.070–0.082`) for all runs. Best-checkpoint seed gaps are small for all variants: P0 `+0.00029` (ratio 1.004), P1 `−0.00182`, P2 `−0.00626`, P3 `−0.00329`; epoch20 gaps: P0 `−0.00545`, P1 `−0.00893`, P2 `+0.00225`, P3 `−0.00104`. P3 has the lowest best mean residual and smallest epoch20 gap, but P0 best gap is already smallest; no severe seed divergence like the 50k baseline. This is 'no large differentiation at 25k', not proof of causal convergence.
- **640 fs internal heating:** P0 has large seed gap `1.72 eV` (`+1.398` vs `−0.324 eV`). P1/P3 reduce seed gap to `−0.21 / +0.41 eV` and P3 has lowest mean absolute drift (`0.437 eV`, vs P0 `0.861 eV`); however P1/P3 still show positive mean drift (`+0.60/+0.44 eV`), not zero, and P2 worsens heating (`+1.26/+1.54 eV`, gap `−0.29 eV`). So **P3/P1 partially close the seed gap, P3 is the best compromise, but internal heating is not fully eliminated at 25k**; all topology checks remain event-free.

## 8. Stage-2 (25k→100k) recommendation — proposal only, NOT executed

Based on this Stage-1 controlled evidence, and without starting Stage 2:
1. **Prioritize P3 (TRAIN-only optimal COM-relative baseline α=0.611736, β=0.176770) vs P0** for a matched 100k continuation. P3 is the only arm passing both position and velocity threshold in both seeds and both splits, has lower proposal error and better molecular geometry than P0 and lowest KE MAE, and reduces the P0 short-rollout seed gap. It is the clear primary Stage-2 candidate.
2. **Keep P0 as the mandatory control** to measure sustained relative benefit across the remaining warmup-cosine schedule (LR at 25k is still `2.64e-4`, so stage-1 improvements may grow or saturate differently by 100k).
3. **If budget permits a third arm, P2 (α=1, β=0) is the next informative discriminant** for the position/velocity asymmetry and H-vs-O trade-off (largest position/H gain after P3, best geometry; but O position degeneration on seed1 and elevated internal heating make it higher-risk than P3). P1 (direct COM-relative, α=0, β=0) has robust position gain but weak/mixed velocity and higher mean short-rollout drift than P3; use only as a lower-priority mechanistic control (e.g., to isolate removal of both ballistic terms).
4. **Decision gates for Stage 2 must include O-atom accuracy and 640 fs internal KE drift/seed gap in addition to overall RMSE**; overall RMSE alone would miss the P2 seed1 O degradation and heating. Do not infer long-time diffusion quality from these 25k single-step/640 fs metrics; Stage 2 should add longer matched rollouts only as pre-specified in a future protocol.

## 9. Anomalies and provenance

All anomalies are registered in `results/round13/anomaly_register.csv`:
- **R13-01** (preflight_before_training): Startup import path and torch.load weights_only compatibility — FIXED_BEFORE_TRAINING. First training launch failed before main() with ModuleNotFoundError trajcast; after adding upstream path, e3nn constants failed weights_only unpickling in torch.load. -> Round13 common adds pinned upstream path and the same torch.load weights_only=False/slice safe-global shim used in Round12; no optimizer step/checkpoint was created in failed launches. Preflight tests were rerun ALL PASS 5/5 before actual GPU training started.
- **R13-02** (preflight_unit_test_only): PyTorch scheduler warning in isolated scheduler resume test — TEST_ONLY_WARNING. Preflight scheduler unit test called scheduler.step() in a loop without optimizer.step(), emitting PyTorch's 'step before optimizer.step' warning. -> Test-only warning; the training loop calls optimizer.step() then scheduler.step(); actual saved scheduler state and LR continuity verified separately in post-training audit.

No Round 11/12 weights, logs, scripts or results were modified or overwritten. All new files are in `results/round13/`, `configs/round13_stage1.json`, `code/round13_*`, `code/test_round13_*`, `runs/round13_*` (weights) and `logs/round13_*`.

## 10. Deliverables and reproducibility

- Structured outputs: `results/round13/{learning_curves.csv,learning_curves.json,run_summary.csv,run_summary.json,endpoint_summary.csv,endpoint_summary.json,relative_changes.csv,official_reference.json,significance_by_seed.csv,significance_summary.csv,significance_tests.json,collective_summary.csv,collective_summary.json,collective_seed_gap.csv,short_rollout_config_summary.csv,paired_internal_KE_by_config.csv,short_rollout_model_summary.csv,short_rollout_model_summary.json,short_rollout_per_step.csv,short_rollout_seed_gap.csv,p3_coefficients.json,p3_target_rms.csv,preflight_*.json,post_training_audit.json,seed_alignment_audit.json,q_answers.json,SUMMARY.json,MANIFEST.json,COMPUTE_LOG.json,anomaly_register.csv,DATA_DICTIONARY.md}`.
- Plots: `results/round13/plots/fig01_learning_curves_val_rmse.png`, `fig02_endpoint_best_val_test.png`, `fig03_HO_improvement_vs_p0.png`, `fig04_molecular_modes_vs_p0.png`, `fig05_collective_scalar_residual.png`, `fig06_short_rollout_internal_KE_drift.png`, `fig07_significance_forest.png`.
- Tests: `results/round13/tests/test_round13_preflight.log` — `ALL PASS 5/5`. Post-training audit `POST_AUDIT_PASS True`, total `200000` stage-1 steps, zero stage-2 steps.
- Large artifacts: weights/checkpoints (`runs/round13_*/best.pt`, `stage1_final.pt`, `checkpoints/epoch_0020.pt`, `last.pt`) and per-run work caches are outside Git and recorded with SHA-256/size in `results/round13/LARGE_ARTIFACTS_EXTERNAL.json` in the snapshot copy.

