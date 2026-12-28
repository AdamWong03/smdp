# Round-16 Implementation Audit (P0 / P1 / P2)

**Date:** 2026-12-29 (Asia/Shanghai)  
**Branch:** `research/official-trajcast-port-20261203`  
**Reviewed local/remote HEAD:** `35bce911c5aa2d06b99f1bb985f513b31c2bb145` (fetch performed 2026-12-29; no new upstream commits beyond `35bce91`)  
**Target venue:** Nature Machine Intelligence (NMI)  
**Scope of this audit:** corrected phase-space diagnostics (P0), Round-16B T-Rev-BPTT pre-training audit (P1), and Round-16A architecture screening audit (P2). No TEST split used; zero optimizer updates were performed by any audit step. Full historical files (`results/round11`–`round15`, old `results/phase_space_diagnostics/`) were left untouched.

---

## 1. Repository sync and formal-run chronology

- Local experiment directory and snapshot Git working copy both report `35bce91`; `git fetch origin research/official-trajcast-port-20261203` returned no new commits.
- Existing formal 16B runs from **before** the 2026-12-29 Research Lead decision were preserved, not restarted:
  - `runs/round16_16b_seed2_R16_Rev1`: metadata written `2026-12-28 15:21:11 +0800`; completed 5,000 updates in 10,278.43 s; final VAL position RMSE 4.4436e-4 Å / velocity RMSE 1.4989e-4 Å/fs; `final.pt` state SHA-256 `a781bc1e…62bee`.
  - `runs/round16_16b_seed3_R16_Rev1`: metadata written `2026-12-28 16:08` (run started 16:08); completed 5,000 updates in 4,229.45 s; final VAL position RMSE 4.3248e-4 Å / velocity RMSE 1.4941e-4 Å/fs; `final.pt` state SHA-256 `826d941a…887f6`.
  - Both used the original `round16_trev_train.py` at commit `35bce91` and unchanged `configs/round16.json`.
- New runs launched after the decision (2026-12-29 01:24–01:25 +0800) use the same config and the same numerical code path; only logging counters (`clipped`, `rev_executed`, forward/backward call counts, peak GPU memory) and `mechanism_summary.json` were added after the first two runs had already finished. A production smoke check confirms the first-step forward loss is unchanged (see §2.5).
- Remaining 16B arms at audit time: `seed1 R16_Rev1` (launched), `seed2 R16_Rev2` (launched), `seed1 R16_Aug` (launched); `seed2/3 R16_Aug` and `seed1/3 R16_Rev2` queued for the next free GPUs. Total formal 16B budget remains 9 arms × 5,000 updates = 45,000 updates.
- No Round-16A formal arm had started at the time of this audit; three smoke runs exist (`runs/SMOKE_round16_*`) and are not formal results.

---

## 2. P0 — corrected frozen-weight phase-space diagnostics

### 2.1 Defect in v1

In `code/phase_space_diagnostics.py` (v1, retained unchanged as historical artefact):

1. The probe pattern set included four entries: `local_internal`, `local_rotation`, `long_wave_collective`, and `local_collective_mixed = local_internal + 0.85 * long_wave_collective`.
2. The fourth vector lies exactly in the linear span of the first and third. After sequential Gram–Schmidt, its theoretical residual norm is zero; the v1 code normalised the floating-point residual of order `1e-17`.
3. This produced an arbitrary, numerically unstable fourth tangent direction and `S0` errors of 0.43–0.82 (`s0_expected_max_abs_err` in v1 `replication.csv`), contaminating relative Frobenius defects and correlations.

### 2.2 v2 correction and implementation

New code (old code/results untouched):

- `code/phase_space_diagnostics_v2.py`
- `code/test_phase_space_v2.py`
- `code/phase_space_finalize_v2.py`
- `code/round16_run_p0_v2.sh`
- `configs/phase_space_diagnostics_v2.json`
- Outputs only under `results/phase_space_diagnostics_v2/`
- Report: `PHASE_SPACE_DIAGNOSTICS_V2_REPORT.md`

Fix:

- Main analysis uses only the three independent patterns: `local_internal`, `local_rotation`, `long_wave_collective`.
- Basis construction in float64 explicitly checks: raw finite/non-zero norms, SVD rank (`rank == P`), smallest singular value (`>= 1e-6`), two-pass modified Gram–Schmidt with pre-normalization residual norm check (`>= 1e-6`), and `max|Q Qᵀ − I| < 1e-10`. A near-zero or linearly dependent direction raises `ValueError`; it is never silently normalized.
- `S0` is checked against `Ω_probe` with `max|S0 − Ω_probe| < 1e-10`; failure raises.
- Every `S0`, `S0_expected`, `S_k`, tangent derivative rows `A`, canonical pair values, cross-pattern block norms and 2×2 block matrices, and pattern bases are saved under `results/phase_space_diagnostics_v2/tensors/` and in JSON.
- Regression test `code/test_phase_space_v2.py` passed: `orthonormality_max_abs_err = 4.44e-16`, `S0_err = 2.22e-16`, dependent fourth input rejected (`rank 3 < 4`, smallest singular value 3.15e-16), near-zero input rejected. Output: `results/phase_space_diagnostics_v2/regression_test_v2.json`.
- Replication protocol: 12 checkpoints (B/T0/T1/T2 × seed1/2/3), 8 fixed frames (TRAIN0–3, VAL0–3), k=1/2/4; branch controls full/collective_off/proposal_only on the primary TRAIN0 frame (all 12 checkpoints); branch one-step loss/mode-bias/30-step NVE ablation; epsilon convergence on B_seed1 for ε = 0.002, 0.005, 0.01, 0.02, 0.04.

### 2.3 Completed v2 results (2026-12-29 01:42–01:44 +0800)

All v2 stages completed and were merged (`results/phase_space_diagnostics_v2/finalize_v2.json`; full report `PHASE_SPACE_DIAGNOSTICS_V2_REPORT.md`):

- **Basis/S0 checks:** all 12 checkpoints have `S0_err = 2.22e-16`; primary frame rank 3/3, singular values `[1.00585, 0.999999, 0.994115]`, residual norms `[1.0, 1.0, 0.999931]`, `max|Q Qᵀ − I| = 4.44e-16`.
- **Expected-value check (TRAIN0, 12 checkpoints excluding T1_seed2, n=11):** observed vs reference: k=1 `ρ(D_raw)=0.7636` (ref 0.764), `ρ(D_abs_error)=0.1818` (0.182); k=2 `0.5182/0.1545` (0.518/0.155); k=4 `0.5727/0.1545` (0.573/0.155) — all match within 0.0005. No algorithm tuning was used to match.
- **8-frame TRAIN/VAL replication (96 rows):** k=1 overall defect per-frame `ρ(D_raw)` min/median/max = `-0.018 / 0.423 / 0.791`, positive 7/8, `|ρ|≥0.6` in 2/8; k=2 `0.136/0.491/0.709`; k=4 `0.127/0.450/0.882`; k=1 median `ρ(KE_internal)=-0.350`, median `ρ(D_abs_error)=0.064`. Per-model k=1 frame std/median 0.113–0.491 (median 0.210). Single-frame k=1 crossing is not frame-robust.
- **Branch controls (12 checkpoints, primary frame, all k):** `collective_off` increases one-step loss in 12/12 (ratio 1.0135–1.0329); lowers signed NVE ΔKE in 12/12 but lowers absolute |ΔKE| in only 8/12 (exceptions `T0_seed3`, `T1_seed2`, `T1_seed3`, `T2_seed3`); k=1 defect ratio collective_off/full median 1.168 (range 1.063–1.299) and proposal_only/full median 5.318 (range 1.79–12.46). The old report's two wording errors are corrected in v2 report §0.5 and §4.
- **Tensors:** all S0, Sk, tangent A, cross-pattern block norms and 2×2 matrices are saved under `results/phase_space_diagnostics_v2/tensors/` and JSON; zero training updates, no TEST.
- **Decision unchanged:** symplectic-structure training not authorized.

---

## 3. P1 — Round-16B T-Rev-BPTT pre-training audit

### 3.1 Code reviewed

- `code/round16_trev_train.py`
- `code/round16_common.py`
- `code/test_round16_trev.py`
- `configs/round16.json`
- Plus new audit/smoke code: `code/test_round16_trev_audit.py`, `code/round16_production_smoke.py`.

### 3.2 Sign, state, PBC, cumulative displacement

- **Forward/reverse state convention:** RelationalTransition outputs `displacements = q1 − q0` and `velocities = v1` (absolute endpoint velocity; `batch.update_velocities` label is `v1`). Time reversal is `(q1, −v1) → (q0, −v0)`. `build_reversed_supervised_batch` sets:
  - `rev.pos = wrap(q0 + dq)`,
  - `rev.velocities = −batch.update_velocities = −v1`,
  - `rev.displacements = −batch.displacements = −(q1−q0)`,
  - `rev.update_velocities = −batch.velocities = −v0`.
  Audit test verifies all sign identities and that `rev.pos + rev.displacements ≡ q0 (mod cell)` (`max abs error 9.54e-7 Å` over the 8-graph real batch). The reversed 1-step input/output convention is therefore **correct**.
- **PBC / edges / shifts:** `_rebuild_batched_edges` uses `round15_stats.fast_periodic_edges_graph`-equivalent `periodic_edges_single` in float64 and builds `[central, neighbor]` edge_index with shifts such that `edge_vector = q[edge_index[1]] − q[edge_index[0]] + shifts`. Audit test on the real 8-graph batch: 137,818 reversed edges, all lengths in `(0, 6.0 Å)`; max length 5.99998 Å; no cross-graph edges.
- **Cumulative unwrapped displacement:** `differentiable_trev_cycle_loss` accumulates raw `dq_step` (wrapped positions are used only to rebuild periodic edges), compares `cum_dq` against 0 and `−v_final` against `v0`. On a custom free-particle periodic map with velocities large enough to wrap the 4 Å box multiple times in 2K steps, K=1 and K=2 give **exactly 0.0** position and velocity cycle error (loss 0.0), confirming correct wrap/cumulative-displacement handling.
- **Gradient through complete 2K steps / checkpointing:** Preflight `code/test_round16_trev.py` passed: analytic reversible Verlet harmonic oscillator cycle error `~4.6e-18 Å` / `2.8e-19 Å/fs`; real `RelationalTransition` K=2 gradient reaches 92 parameter tensors; checkpointed vs uncheckpointed gradient max abs diff **0.0**. Production smoke (§3.5) confirms finite gradients on the full 2,365,642-parameter production model over complete Rev1/Rev2 updates.
- **Input mutation:** `RelationalTransition` forward does not modify `pos/velocities/displacements/update_velocities`; `build_reversed_supervised_batch` after forward returns bit-identical reversed batch to the one built beforehand; `rev = batch.clone()` preserves `AtomicGraphBatch` class and removes stale edge/target fields. Audit test `non_mutation = true`.
- **Mass-weighted scales / units:** Loss uses `rms_targets = [0.05754248797893524, 0.013043714687228203]` (unnormalized RMS position/velocity units Å and Å/fs) and `mass_weighted.rms_targets = [0.07221528887748718, 0.015784917399287224]`; loss terms `sqrt(m)*(dq−dq_ref)/scale[0]` and `sqrt(m)*(v−v_ref)/scale[1]` are dimensionless mass-weighted RMS; `0.5*(q+v)` final + `0.02` proposal. Same as Round-15 T0.
- **Real 192-atom Water batch:** the production batch is 8 graphs × 192 atoms = **1,536 atoms**, **137,958 edges**. Production smoke (§3.5) runs forward, reverse augmented forward, backward and optimizer step on this exact batch shape.

### 3.3 Initialization / Round-15 T0 equivalence

| seed | initial checkpoint | SHA-256 | matches Round-15 T0 metadata |
|---|---|---|---|
| seed1 | `runs/dsrt_c_v2_water_B_50k/best.pt` | `cd42305b…81a00` | yes |
| seed2 | `runs/dsrt_independent_water_B_50k/best.pt` | `24de3194…4ea80c` | yes |
| seed3 | `runs/round11_water_B_seed20261218_50k/best.pt` | `38da671b…0e5b` | yes |

- Parameters: 2,365,642 for all seeds/models (`EXPECTED_PARAMS` enforced).
- Optimizer: AdamW AMSGrad, lr 1e-5, betas (0.9,0.999), eps 1e-8, wd 0, no scheduler, grad clip 10.0 — identical to Round-15 T0 (`configs/round15.json`).
- Batch size 8; 5,000 updates = 8 epochs of 625 steps; `epoch_permutation` identical (`torch.Generator(seed)` with one dummy int64 draw then `torch.randperm`); seed1/2/3 = 20261204/20261214/20261218.
- Empirical check: first-step forward losses of completed `R16_Rev1` runs vs Round-15 T0 first-step base loss:
  - seed2: `9.944936755e-5` vs `9.944951307e-5` (relative diff `1.46e-6`),
  - seed3: `9.637420590e-5` vs `9.637416224e-5` (relative diff `4.53e-7`),
  consistent with same init + same first batch + same loss; tiny differences are GPU FP32 non-determinism.
- So 16B is apple-to-apple with Round-15 T0 except for the pre-registered T-Rev additions.

### 3.4 Mechanism logging added for new runs

New runs write to each 50-update curve row: `clipped`, `rev_executed`, `forward_calls`, `backward_calls`, `peak_cuda_mem_bytes`; end-of-run `mechanism_summary.json` contains total forward/backward calls, clip count/frequency, max grad norm, wall time, peak allocated/reserved GPU memory, GPU name, arm spec (λ, K). Existing seed2/seed3 Rev1 runs retain their original curve fields; clipping frequency can be derived from recorded `grad_norm > 10`, and peak memory was measured on the production smoke and on newly launched runs. Logging additions do not touch RNG or arithmetic ordering.

### 3.5 Production-path smoke test (real checkpoint + real TRAIN batch)

`code/round16_production_smoke.py --seed seed2` run in an isolated process; output `results/round16/production_16b_smoke.json`:

- Checkpoint SHA-256 matches seed2 initial checkpoint; real first formal batch (indices from the seed2 order generator) has 8 graphs/1,536 atoms/137,958 edges.
- All arms finite, all 2,365,642 parameters received finite gradients through the full loss path:

| arm | updates | elapsed (2 updates) | peak GPU memory | first-step fwd loss | relative diff vs formal seed2 update 1 |
|---|---|---|---|---|---|
| R16_Aug | 2 | 3.83 s | 12.63 GB | 9.944943e-5 | — |
| R16_Rev1 | 2 | 2.17 s | 19.08 GB | 9.944929e-5 | 7.3e-7 |
| R16_Rev2 | 2 | 1.72 s | 19.09 GB | 9.944940e-5 | — |

(R16_Rev2 executes its cycle loss on update 2, confirming K=2 runs on the real batch; Rev1 executes it on both updates.) The isolated smoke used `runs/round16_SMOKE*` only and did not alter formal RNG or formal run directories.

### 3.6 Preflight test summary

- `results/round16/preflight_16b_tests.json`: all_pass true (periodic edges/wrap exact, harmonic time reversal ~1e-32 loss, K=2 gradient + checkpointing diff 0.0).
- `results/round16/preflight_16b_audit_tests.json`: all_pass true (sign/PBC/non-mutation/equivalence/real batch; details above).

### 3.7 P1 launch status at audit time

- Completed before decision: `seed2 R16_Rev1`, `seed3 R16_Rev1` (results preserved).
- Launched after audit: `seed1 R16_Rev1`, `seed2 R16_Rev2`, `seed1 R16_Aug` (all 3 running as of 2026-12-29 01:25).
- Queued: `seed2 R16_Aug`, `seed3 R16_Aug`, `seed1 R16_Rev2`, `seed3 R16_Rev2` (7 remaining formal arms total incl. 3 running).
- Formal 18-trajectory 500 ps VAL0/VAL600 evaluation is pending trained checkpoints; protocol `round6-com-v1` (100 ps safety screen, lossless continuation, no retry on instability).

---

## 4. P2 — Round-16A architecture screening audit

### 4.1 Design difference table (pre-registered scope for this round)

| Item | Current `16A_dsrtv3_*` implementation | Full DSRT method intent | Round-16 status |
|---|---|---|---|
| Proposal–Refinement two-stage propagation | Yes: proposal head at layer 2, final head after layer 4; proposal loss weight 0.02 | Required core asset | Present structurally |
| Prediction-endpoint-conditioned local relational reconstruction | **No**: all four `CartesianTensorRelationalBlock` layers receive the *initial* geometry `r_hat, q_r, rbf, weight` computed once from `data.pos`. The proposal is only consumed by `SpectralCollective` (`q+dq0`, `v0`); layers 3–4 do not rebuild local relations from the predicted endpoint. | Should rebuild local relational features at/after the proposal endpoint (prediction-conditioned refinement) | **Missing — current version is a backbone screening prototype, not a complete DSRT method** |
| Predicted-state-conditioned reciprocal-space collective representation | Yes: `SpectralCollective` called after layer 2 with `q+dq0, v0` (`spectral_future`) | Required core asset | Present (relative operator) |
| Fixed physical wavenumber cutoff and cross-size consistency theory | **No**: config `spectral_operator = "relative"`, `physical_cutoff = None`, `normalization_mode = "training_cell"`. The verified S2 fixed-physical scheme (`configs/spectral_fixed_physical.json`: water `physical_cutoff_Ainv=1.012013`, `K_train=32`, `normalization=32`) is **not enabled**. | Use fixed physical cutoff / fixed mode normalization for tiling consistency | **Not active in this screening; deferred until after backbone screening** |
| Fixed `avg_weighted_degree` normalization | Yes (`17.01`, fixed constant in block aggregation) | Preserve local coordination fluctuations | Present |
| Architecture label | `DSRTv3 backbone screening prototype` | Complete DSRT-v3 | Do not claim complete DSRT method yet |

The audit test (`results/round16/preflight_16a_audit_tests.json`) programmatically records that all 4 blocks receive bit-identical initial geometry tensors, that the block r_hat equals the input-frame geometry, and that `collective.spectral_operator == "relative"` with `physical_cutoff is None`.

### 4.2 Official FP32 control arm checks

- **Random initialization:** `build_official_fp32` constructs `EfficientTrajCastModel(config=native_cfg, rms_targets=..., mean_targets=[0,0])` from the published architecture config and **does not load** the published state dict. Audit test: all 179 weight tensors differ from the published checkpoint (max abs diff > 1e-3), two builds with different seeds differ, same seed reproducible; all floating tensors are FP32; 2,258,856 parameters (≤2.65M gate); `avg_num_neighbors=89.7544`; config `precision=32`, e3nn backend.
- **Normalization:** `rms_targets = [0.05754248797893524, 0.013043714687228203]` computed from the official TRAIN 5000 graphs; exported checkpoint stores these values; `model.rms_targets` buffer matches. The published checkpoint stores rounded `[0.0575, 0.0130]`; difference is ≤0.34% on velocity scale and is documented (both training and evaluation consistently use the exact computed train RMS in this screening; no hidden rescaling).
- **In-place NormalizationLayer behavior:** audit test confirms `EfficientTrajCastModel.forward` normalizes `batch.displacements` and `batch.update_velocities` in-place by `rms_targets`; `round16_arch_train._compute_loss` and `round16_common.evaluate_val_rmse` clone raw targets before forward and unnormalize predicted targets `out.target[:, :3]*rms_q`, `out.target[:, 3:6]*rms_v`. Roundtrip normalization error <1e-5.
- **Independent unit RMSE recomputation:** for both `16A_official_fp32` and `16A_dsrtv3_direct` smoke checkpoints, a separate manual implementation reproduces `round16_common.evaluate_val_rmse` to exactly 0.0 absolute difference on 16 VAL graphs (official smoke: pos 0.05503197 Å, vel 0.01314791 Å/fs; DSRTv3 smoke: pos 0.05273319 Å, vel 0.01289647 Å/fs; `results/round16/preflight_16a_audit_tests.json`). Official normalized-target overwrite error 0.0; random init weights differ from published checkpoint on 151 tensor keys (max abs diff 28.43; same-seed rebuild identical; different-seed max diff 7.10). DSRTv3 design audit finds 8.44 GB peak memory for one batch-8 training step (smoke, GPU1) and 1,319,842 parameters.
- **Time-reversal augmentation consistency:** both architectures call the same `build_reversed_supervised_batch(batch, 6.0)` before forward; both combine `0.5*(loss_fwd + loss_rev)` and apply the same `n_micro` scaling; both run finite forward on the reversed real batch. DSRTv3 additionally trains its proposal head with weight 0.02; official architecture has no proposal head, so official loss is final-only. This is a documented structural difference, not an augmentation mismatch.
- **Effective batch size and microbatch accumulation (numerical audit executed):** configured effective batch is 8 for all arms (`micro_batch * gradient_accumulation_steps = 8`). One identical seeded optimizer step on the real first 8-graph TRAIN batch (`results/round16/efficiency/microbatch_audit_*.json`):
  - DSRTv3 direct: micro4 vs full micro8: grad max abs diff `1.49e-8` (rel `8.03e-7`), weight max abs diff `7.45e-9` (rel `2.31e-7`); micro2 vs micro8: grad max abs diff `1.49e-8` (rel `7.82e-7`), weight max abs diff `7.45e-9` (rel `6.70e-7`); loss 0.9426157 identical; peak GPU memory micro8/micro4/micro2 = 7.90/3.99/2.04 GB.
  - Official FP32: full batch8 OOM on the currently shared 95 GB card (58 GB held by another tenant + 13.7 GB by a 16B run; 22.4 GB process allocation could not complete); micro4 vs micro2: grad max abs diff `1.86e-9` (rel `2.61e-7`), **weight max abs diff 0.0**, loss identical to float precision; peak memory micro4/micro2 = 12.27/6.21 GB. Therefore official formal arm must use `--microbatch-size 2` (or 4 on a freer card), preserving effective batch 8.
- **Inference/FLOPs smoke audit (`results/round16/efficiency/efficiency_16a_smoke_audit.json`, smoke checkpoints, shared GPU, batch-1 gate protocol consistent with Round-11 benchmark):** Official published FP64 median forward `187.5 ms`; official FP32 smoke `37.2 ms`; DSRTv3 direct smoke `37.3 ms`; batch-1 speedup vs Official FP64 = `5.04×` (official FP32) and `5.03×` (DSRTv3 direct); batch-8 forward median: DSRTv3 106.3 ms vs official FP32 246.6 ms (`2.32×`); FLOPs batch-1: DSRTv3 12.46 GFLOPs vs official 25.64 GFLOPs (`0.486×`). These are preliminary/smoke numbers on a noisy shared GPU; final numbers will be re-measured on the trained 60k checkpoints.
- **Pre-registered gates retained:** 60k steps per arm (total 180k updates for 3 arms), VAL1250 position RMSE < 2.5e-4 Å, parameters ≤ 2.65M, inference speed ≥2× Official FP64 (plus same-precision FP32 speed reported). No extension to 250k, no additional seeds, no 2.5 ns production authorized in this screening.

### 4.3 16A launch status

Formal `16A_dsrtv3_direct` (batch 8, no microbatch needed; measured peak ~8.4 GB in smoke) was first launched at 2026-12-29 01:51 +0800 on `GPU-e021d5a1…`. After ~30 min it had not reached the first logged evaluation (step 2500) because the shared card was at 100% tenant utilization; it was interrupted at ~02:21, preserved under `runs/round16_16A_dsrtv3_direct_seed1_interrupted_0151/` with `failure.json` (infrastructure interruption, no checkpoint), and restarted with identical configuration on `GPU-9e62da9a…` at 02:22 +0800 (metadata written 02:22; process PID 2773288). `16A_official_fp32` will be launched with `--microbatch-size 2` when a GPU slot with sufficient free memory is available; `16A_dsrtv3_ballistic` remains the optional third arm per existing protocol.

---

## 5. Open items requiring follow-up during this authorized round

1. Finish P0 v2 merge/report and verify expected TRAIN0 correlations; if they deviate, investigate code/version cause without tuning the algorithm.
2. Complete remaining 16B arms (7 remaining) and check `failure.json`/`training_complete.json`.
3. Run fixed-probe pre/post diagnostics (`round16_probe_eval.py`) and full VAL1250 endpoint evaluations; produce `ROUND16B_TREV_RESULTS.md` and machine-readable metric tables.
4. Run 18 × 500 ps `round6-com-v1` rollouts and unified physical-fidelity analysis; produce `ROUND16_PHYSICAL_FIDELITY_REPORT.md`, `ROUND16_DECISION_REPORT.md`, `ROUND16_PAPER_EVIDENCE_MATRIX.md`.
5. Run 16A microbatch numerical-equivalence check + FLOPs/wall/memory/inference benchmark; launch and complete 3×60k screening; produce `ROUND16A_ARCHITECTURE_RESULTS.md`.
6. Generate `checkpoint_manifest.csv`, `trajectory_manifest.csv`, `anomaly_register.csv`, `COMPUTE_LOG.json`, `MANIFEST.json`, and sync all code/configs/reports/lightweight results to the snapshot GitHub branch (large checkpoints/trajectories via external artifact manifests).
