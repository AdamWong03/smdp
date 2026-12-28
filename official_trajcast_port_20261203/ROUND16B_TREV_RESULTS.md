# Round-16B T-Rev-BPTT Results (live report)

Generated: 2026-12-29 02:37:05 +0800  
Branch: `research/official-trajcast-port-20261203`  
Base commit: `35bce91` (+ this round's uncommitted/new diagnostics synced to snapshot).  
Scope: frozen pre-registered 3 seeds × 3 arms × 5,000 updates = 45,000 updates; no TEST used; no best-checkpoint selection (fixed final step 5,000).

## 1. Training status

Completed formal training arms: **5/9** (seed2/seed3 `R16_Rev1` started 2026-12-28 before the 2026-12-29 decision and were preserved). Actual 16B updates completed so far: **32050 / 45,000**.

| run | status | updates | wall_s | peak_GB | fwd_calls | clip_freq | started_at |
|---|---|---|---|---|---|---|---|
| R16_Aug_seed1 | completed | 5000 | 1907.6 | 12.75 | 10000 | 0 | 2026-12-29T01:24:57+0800 |
| R16_Rev1_seed1 | completed | 5000 | 3843.5 | 19.23 | 20000 | 0 | 2026-12-29T01:24:53+0800 |
| R16_Rev2_seed1 | running | 500 | 564.4 | 19.23 |  |  | 2026-12-29T02:26:46+0800 |
| R16_Aug_seed2 | completed | 5000 | 1398.9 | 12.75 | 10000 | 0 | 2026-12-29T02:02:30+0800 |
| R16_Rev1_seed2 | completed | 5000 | 10278.4 | 0 |  |  | 2026-12-28T15:21:11+0800 |
| R16_Rev2_seed2 | running | 3400 | 3967.5 | 19.19 |  |  | 2026-12-29T01:24:54+0800 |
| R16_Aug_seed3 | running | 3000 | 1470.8 | 12.69 |  |  | 2026-12-29T02:12:16+0800 |
| R16_Rev1_seed3 | completed | 5000 | 4229.5 | 0 |  |  | 2026-12-28T16:08:22+0800 |
| R16_Rev2_seed3 | running | 150 | 118.5 | 19.21 |  |  | 2026-12-29T02:34:16+0800 |


### Endpoint VAL1250 metrics (same-seed B baselines from Round-15 audit)

| label | status | pos_RMSE_A | vel_RMSE_A_fs | pos_worsen_%_vs_B | vel_worsen_%_vs_B | checkpoint_sha256 |
|---|---|---|---|---|---|---|
| B_seed1 |  | 0.000429184 | 0.000152004 | 0 | 0 |  |
| B_seed2 |  | 0.000424003 | 0.000148609 | 0 | 0 |  |
| B_seed3 |  | 0.000420334 | 0.000148899 | 0 | 0 |  |
| T0_seed1 | running_or_interrupted | 0.000438065 | 0.000152369 | 2.06922 | 0.239628 | 03c9238e718b6ad6 |
| T0_seed2 | running_or_interrupted | 0.000639276 | 0.000153102 | 50.7715 | 3.02325 | 2e1cfedd8ac8ac15 |
| T0_seed3 | running_or_interrupted | 0.000432822 | 0.000152094 | 2.97114 | 2.14546 | fb00f479bfd1bdd9 |
| R16_Aug_seed1 | completed | 0.000437768 | 0.000151947 | 1.99997 | -0.037886 | dcce1b51f50c2682 |
| R16_Rev1_seed1 | completed | 0.000437727 | 0.000152003 | 1.99059 | -0.00106675 | 70c6f2e2ac9b7142 |
| R16_Rev2_seed1 | running_or_interrupted |  |  |  |  |  |
| R16_Aug_seed2 | completed | 0.000575217 | 0.000151413 | 35.6633 | 1.88651 | 3f991b140dfd9abf |
| R16_Rev1_seed2 | completed | 0.000444359 | 0.000149889 | 4.80082 | 0.8613 | 287f139d58cdb9a9 |
| R16_Rev2_seed2 | running_or_interrupted |  |  |  |  |  |
| R16_Aug_seed3 | running_or_interrupted |  |  |  |  |  |
| R16_Rev1_seed3 | completed | 0.00043248 | 0.000149407 | 2.88977 | 0.3414 | 4da5904b1b7d6ec9 |
| R16_Rev2_seed3 | running_or_interrupted |  |  |  |  |  |


## 2. Mechanism diagnostics

Each row uses the same raw curve/log fields; cycle loss / RMSE values are from the matched training curve rows. Full curves are under `results/round16/training_curves/` and `mechanism_training_summary.csv`.

| run_id | status | last_update | fwd_loss_last | rev_sup_loss_last | rev_loss_last | rev_loss_min | rev_pos_rmse_A_last | rev_vel_rmse_A_fs_last | grad_norm_last | max_grad_norm_all | clipping_frequency | wall_time_seconds | peak_cuda_mem_bytes | forward_calls_total | backward_calls_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| round16_16b_seed1_R16_Aug | completed | 5000 | 0.00010332 | 0.00010859 |  |  |  |  | 0.0284466 | 0.135242 | 0 | 1907.58 | 13686331904 | 10000 | 5000 |
| round16_16b_seed1_R16_Rev1 | completed | 5000 | 0.00010651 | 0.00011122 | 8.229e-05 | 7.18e-05 | 0.00044781 | 0.00014854 | 0.0885966 | 0.198443 | 0 | 3843.53 | 20643200512 | 20000 | 5000 |
| round16_16b_seed1_R16_Rev2 | running_or_interrupted | 500 | 0.00010972 | 0.00011393 | 0.00026258 | 0.00019574 | 0.00099073 | 0.00019158 | 0.389757 | 0.927391 |  | 564.398 | 20646740480 |  |  |
| round16_16b_seed2_R16_Aug | completed | 5000 | 0.00011976 | 0.00012322 |  |  |  |  | 0.259774 | 0.403811 | 0 | 1398.86 | 13687642624 | 10000 | 5000 |
| round16_16b_seed2_R16_Rev1 | completed | 5000 | 0.00010011 | 0.00010354 | 7.631e-05 | 6.833e-05 | 0.00042646 | 0.00014232 | 0.110193 | 0.234633 |  | 10278.4 |  |  |  |
| round16_16b_seed2_R16_Rev2 | running_or_interrupted | 3400 | 0.00011418 | 0.00011454 | 0.00024801 | 0.00017008 | 0.00106762 | 0.00020614 | 0.574259 | 3.616 |  | 3967.48 | 20609069568 |  |  |
| round16_16b_seed3_R16_Aug | running_or_interrupted | 3000 | 0.00011475 | 0.00011383 |  |  |  |  | 0.116724 | 0.255188 |  | 1470.84 | 13629163520 |  |  |
| round16_16b_seed3_R16_Rev1 | completed | 5000 | 9.456e-05 | 0.00010033 | 7.228e-05 | 7.228e-05 | 0.00041313 | 0.00014033 | 0.0809708 | 0.302787 |  | 4229.45 |  |  |  |
| round16_16b_seed3_R16_Rev2 | running_or_interrupted | 150 | 9.326e-05 | 9.432e-05 | 0.00019819 | 0.00019819 | 0.00088723 | 0.00018847 | 0.167236 | 0.84134 |  | 118.541 | 20621642752 |  |  |


## 3. Fixed TRAIN/VAL probe diagnostics (pre-flight / post-training, identical protocol)

Probe: first 8 official TRAIN + first 8 official VAL frames (`results/phase_space_diagnostics/probe_graphs.pt`), no TEST. Time reversal = differentiable 2K-step cycle error `F^K R F^K` (frozen weights); single-step and geometry/KE errors compare predicted endpoint with true endpoint.

| label | pos_RMSE_A | vel_RMSE_A_fs | H_pos_RMSE | O_pos_RMSE | OH_bond_RMSE_A | HOH_angle_RMSE_deg | K1_rev_pos | K2_rev_pos | K4_rev_pos | K8_rev_pos | K1_rev_vel | K4_rev_vel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_seed1 | 0.000413098 | 0.000149379 | 0.000502525 | 8.30001e-05 | 0.000391972 | 0.0466805 | 0.000447911 | 0.000915618 | 0.00184141 | 0.00339274 | 0.000151372 | 0.000273071 |
| B_seed2 | 0.000413152 | 0.00014589 | 0.000503032 | 7.74705e-05 | 0.000392443 | 0.0473662 | 0.00043908 | 0.000872801 | 0.00174534 | 0.00319926 | 0.000144097 | 0.000256309 |
| B_seed3 | 0.00041318 | 0.00014624 | 0.000502704 | 8.20482e-05 | 0.000393728 | 0.0476302 | 0.000437951 | 0.00088331 | 0.00178802 | 0.00325688 | 0.000149335 | 0.000269435 |
| T0_seed1 | 0.000423515 | 0.00015042 | 0.000515087 | 8.64026e-05 | 0.000410308 | 0.0471031 | 0.000449122 | 0.000919749 | 0.0019551 | 0.00364534 | 0.000152817 | 0.000279416 |
| T0_seed2 | 0.000631661 | 0.000149676 | 0.000771292 | 8.48789e-05 | 0.00105067 | 0.0479866 | 0.000456362 | 0.000907437 | 0.00182047 | 0.00338516 | 0.000148835 | 0.000263203 |
| T0_seed3 | 0.000426272 | 0.000150656 | 0.000518789 | 8.26944e-05 | 0.000417759 | 0.0492719 | 0.0004564 | 0.000989629 | 0.00217337 | 0.00420125 | 0.00016214 | 0.000299641 |
| R16_Aug_seed1 | 0.000423882 | 0.000149985 | 0.000515503 | 8.68358e-05 | 0.000428869 | 0.0473506 | 0.000448461 | 0.000920353 | 0.0019192 | 0.00357125 | 0.000151075 | 0.000276586 |
| R16_Aug_seed2 | 0.000567023 | 0.000147835 | 0.000692189 | 7.93418e-05 | 0.000899096 | 0.0474441 | 0.000444479 | 0.000884019 | 0.0018159 | 0.00335957 | 0.000143861 | 0.000260567 |
| R16_Rev1_seed1 | 0.000423696 | 0.000149925 | 0.000515501 | 8.41013e-05 | 0.000410519 | 0.0475224 | 0.000417107 | 0.000845107 | 0.00168901 | 0.00310979 | 0.000139228 | 0.000253562 |
| R16_Rev1_seed2 | 0.000431549 | 0.000146271 | 0.000525578 | 7.89819e-05 | 0.000427485 | 0.0475533 | 0.000414427 | 0.00081236 | 0.0016525 | 0.00306471 | 0.000136716 | 0.000250443 |
| R16_Rev1_seed3 | 0.000423519 | 0.000147233 | 0.000515211 | 8.49684e-05 | 0.000409223 | 0.0481768 | 0.000416608 | 0.000835561 | 0.00169944 | 0.00313226 | 0.000140679 | 0.000253541 |


## 4. 500 ps `round6-com-v1` physical evaluation

Frozen-weight evaluation protocol: 3 seeds × 3 arms × 2 initial states (VAL0, VAL600) = 18 trajectories of 500 ps (5 fs, CSVR Tdamp=50 fs, T=300 K, extra_dof=6, linear momentum removal every step, angular every 100 steps, 100 ps safety screen then lossless continuation). Reference diffusion `D_ref = 0.189463 Å²/ps` (same convention as Round 15).

Rollout status at report generation: **0 completed / 0 failed / 2 discovered**. 
No R16 500 ps trajectory has completed yet, so the pre-registered long-time gate cannot be evaluated and no long-time success claim is made.

### Pre-registered gate (verbatim thresholds)

- Seed2/Seed3 mean absolute diffusion error reduced ≥50% vs original B (`seed2 B = 0.074130`, `seed3 B = 0.111972` → upper bounds `0.037065`, `0.055986`);
- Seed1 mean absolute diffusion error increase ≤0.015 Å²/ps (`seed1 B = 0.011702` → bound `0.026702`);
- zero sustained O–H exchange / no divergence;
- VAL1250 position and velocity RMSE worsening ≤5% for all three seeds.

### Attribution constraints

Even if a Rev arm passes, it must be compared with `R16_Aug` and Round-15 `T0`; if Aug/T0 performs similarly, improvement cannot be attributed to cycle consistency. Per-seed/per-initial RDF, orientation, KE, VDOS, bond/angle, COM metrics are reported in `ROUND16_PHYSICAL_FIDELITY_REPORT.md`; no cherry-picking of Rev1/Rev2 per seed is permitted.

### Current gate verdict

**PENDING.** Training and 500 ps evaluation are still running. No pass/fail claim is made from partial single-step values or incomplete training.

