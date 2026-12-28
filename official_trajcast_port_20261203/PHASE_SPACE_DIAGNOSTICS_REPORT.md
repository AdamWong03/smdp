# Post-Round-15 Frozen-Weight Phase-Space Diagnostics Report

Generated: 2026-12-28 (diagnostic round; no optimizer updates)  
Baseline: Round 15 commits `6ecefbf` (main) and `865e452` (provenance) on `research/official-trajcast-port-20261203`  
Scope: frozen-weight, no-training mechanistic diagnostics for (i) cross-seed/long-time dynamics variability and (ii) the candidate finite-time symplectic-structure hypothesis after Round 15. **Zero optimizer updates, zero new rollouts for the primary 500 ps behavior metrics, no TEST split used.** All 500 ps behavior numbers are read from the completed Round-15 P2 analysis; new computations are frozen-weight analysis only.

## 0. Bottom line

1. **The strongest and most robust finding is a flat/ill-conditioned parameter-to-dynamics mapping, not a proven symplectic mechanism.** The three original B seeds end in very different weight-space locations (pairwise relative parameter distance ≈ 1.38, cosine ≈ 0.055) while their probe one-step loss is nearly identical (9.3–10.3×10⁻⁵). Conversely, Round-15 T0 differs from its own B seed by only ≈0.13–0.16% in parameter norm, yet its 500 ps diffusion changes from 0.190→0.152 (seed1), 0.115→0.393 (seed2), 0.0775→0.2226 (seed3). Probe one-step loss changes by only +1.7%, +28.0%, +4.2%, vs +130–228% for equal-norm random perturbations; the T0-direction loss change is 1.3%, 19.3%, 1.8% of the random-direction mean, and path curvature is 2.2%, 22.4%, 2.9% of random-direction midpoint curvature. Single-step loss therefore leaves a large set of parameter directions that are nearly flat in one-step objective but not in long-time dynamics.
2. **Symplectic-structure hypothesis: the single-frame k=1 probe passes the pre-registered correlation threshold only for the signed transport / internal-KE axis, but it fails generality and robustness checks.** On the pre-specified probe frame (TRAIN frame 0), excluding the known collapsed outlier T1_seed2, the k=1 relative Frobenius defect has Spearman ρ=+0.836 with D_raw and ρ=−0.827 with internal KE across 11 models, and the T0-vs-B direction agrees for 3/3 seeds; however (a) k=2 gives +0.545/−0.464 and k=4 gives +0.655/−0.582, (b) `D_abs_error`, RDF RMSE, and orientation deviation are not explained (ρ=+0.227, +0.100, −0.373), (c) the signal is concentrated in the `local_internal` probe pair (ρ=+0.90 with D_raw) rather than rotation (≈0) or long-wave collective motion (≈+0.38), and (d) D_raw and internal KE are themselves almost perfectly rank-correlated (ρ=−0.991); partial correlations show the k=1 defect has essentially no independent association with D_raw once internal KE is controlled (0.22) and no association with internal KE once D_raw is controlled (0.02). Multi-frame replication (8 fixed TRAIN/VAL frames) shows the single-frame ranking is **not frame-robust**: per-frame ρ(D_raw) median 0.455 (range 0.055–0.836; positive in 8/8 frames, |ρ|≥0.6 in only 3/8), per-frame ρ(internal KE) median −0.391 (range −0.827 to +0.009; negative in 7/8), model-aggregated median ρ = 0.627 (D_raw) / −0.564 (internal KE), and within-model frame-to-frame standard deviation is a median 28.2% of the model median (13–51%). The apparent single-frame pass does not survive as a stable checkpoint-level property.
3. **Branch ablation:** removing the collective branch changes one-step probe loss by only +1.4–3.3% (ratio 1.0135–1.0329) while forcing the correction head to zero (proposal only) degrades loss by 9.5–13.8× and shifts one-step internal-KE bias strongly positive (+0.027 to +0.060 eV). Removing the collective branch lowers the 30-step NVE total-KE drift in all 12 models (by ~0.05–0.10 eV), whereas proposal-only is more positive than full in 11/12. Surprisingly, removing the collective branch **increases** the k=1 relative Frobenius defect in all 12 models (median ratio 1.188, range 1.061–1.336) and cross-pattern leakage in all 12 (median 1.155); proposal-only inflates k=1 defect (median 4.69×) via cross-pattern leakage. The refinement/local backbone dominates one-step accuracy and internal-KE partition; the collective branch is a small accuracy correction with a small KE-drift cost, but it *improves* rather than causes the local tangent-form defect. The k=1 defect is not attributable to the collective branch.
4. **Thermostat control (VAL0, 100 steps = 0.5 ps):** the frozen propagators already diverge without a thermostat: B seeds give NVE Δtotal KE of +0.269, −0.140, +0.199 eV over 0.5 ps (sign differs by seed), and all 12 models span −1.119 to +0.975 eV (T1_seed2 −1.085 eV; T2_seed3 −1.119 eV). NVE short metrics do not explain long-time D_raw (ρ=0.282 for Δtotal KE, −0.364 for Δinternal KE, +0.355 for internal MSD). Turning on CSVR constrains/randomizes total KE exchange around the target (Δtotal KE range −0.179 to +0.813 eV; 0.5 ps final T spans 281.8–322.2 K) and changes the short-time internal-KE trajectory markedly (e.g. T0_seed2 NVE Δinternal −0.249 → NVT +0.053 eV; T1_seed2 −0.886 → −0.755 eV), but does not remove the internal-KE collapse of T1_seed2 or its short-time anomalous MSD (1.224 Å² vs ~0.75–1.09 for most others). Thus the differences are already present in the deterministic propagator; the CSVR interface materially changes short-time energy exchange but is not the primary origin of the long-time divergence. Short-time thermostat metrics remain weak/confounded predictors of 500 ps behavior (NVT Δinternal vs D_raw ρ=−0.655, vs KE_internal ρ=+0.645; NVT final MSD vs D_raw ρ=0.218).
5. **Decision:** **No Round 16 training is authorized by these diagnostics.** No symplectic penalty or new loss is justified from a single-frame, non-independent, internal-KE-redundant correlation; the flat-manifold result argues for studying functional/multi-step identifiability and validation-based selection rather than adding another one-step/statistical loss term.

## 1. Inputs, provenance, and freeze

- Checkpoints (15): A/B seed1–seed3 (6) and Round-15 T0/T1/T2 seed1–seed3 (9), paths and SHA-256 in `results/phase_space_diagnostics/diagnostics.json` / `diagnostics.csv`. Behavior correlations use the 12 checkpoints B/T0/T1/T2 that have completed Round-15 P2 500 ps trajectories (two initial states each, means from `results/round15/p2_rollouts/analysis`). A seeds have no Round-15 P2 behavior and are reported only as reference rows in `diagnostics.csv`.
- Probe graphs (`results/phase_space_diagnostics/probe_graphs.pt`, SHA-256 `e01d6933429445329ceb3aafcf2573e39f401d51092193c5c5ddb1917de6369e`): first 8 official Water TRAIN frames (from the Round-15 preflight probe file `results/round15/p1_training/test_graphs8.pt`, SHA-256 `255f20640ea15fcd1d2499f64d8580955da5e1ce0cf38d4c680da4f9f0f855f9`, documented as 8 distinct official TRAIN graphs) and first 8 official Water VAL frames from `cache_6p0/water_val;P:64.pt`. No TEST frames.
- Config: `configs/phase_space_diagnostics.json` (SHA-256 prefix `e05326fffc54b98cbab7`). Training/optimizer updates: 0. Test split used: false.
- Code: `code/phase_space_build_probe.py`, `code/phase_space_diagnostics.py`, `code/phase_space_branch_ablation.py`, `code/phase_space_branch_symplectic.py`, `code/phase_space_replicate.py`, `code/phase_space_thermostat_control.py`, `code/phase_space_finalize.py`.
- Outlier rule (pre-specified before correlation analysis): T1_seed2 is excluded from behavior correlations because its val600 500 ps trajectory developed sustained O–H exchange from 363.2 ps (max assigned O–H ≈10.66 Å, T≈3062 K, D≈59.50; aggregate two-initial mean D=30.07 is dominated by this collapse). Including it is reported as sensitivity only.
- Round-15 report correction applied before this diagnostic round: `ROUND15_DECISION_REPORT.md` was regenerated with `code/round15_make_report.py` so the T1 standardized bias²≈0.13 is described as being at the batch-8 finite-sample noise floor (~1/8=0.125) and *not* as significant distribution improvement. No Round-15 data, decisions, or other statements changed; only that interpretation text and the generation timestamp changed.

## 2. Methods

### 2.1 Single-step loss and kinetic-mode bias
Probe mass-weighted endpoint objective (`final + 0.02*proposal`, the checkpoint's own mass-weighted RMS scales) on the 16 probe frames, with position/velocity RMSE and a one-step kinetic-partition bias (predicted minus reference endpoint) computed with the project's exact molecular translation/rotation/internal decomposition (`physics/water_motion.py`). Probe position RMSE ranks identically enough to full VAL1250 (Spearman 0.930, Pearson 0.998 across 12 models), so the 16-frame probe is not cherry-picked.

### 2.2 Parameter-space flatness
Floating state entries flattened in sorted key order (2,365,660 entries: 2,365,642 trainable parameters + the 18 fixed scaling/RBF-buffer entries, all identical between B and T0). For each seed: evaluate the probe loss along B→T0 linear interpolation at α=0, 0.25, 0.5, 0.75, 1; compare with five deterministic equal-norm random directions (SHA-256-seeded) at endpoint and midpoint. Report relative parameter distance, loss changes, and midpoint/path curvature ratios. An initial flatness pass had a slice-order bug in the vector→state-dict inverse (sorted vector assigned in insertion order); this was fixed with a sorted-key inverse, deterministic SHA-256 random seeds were added, and the entire flatness pass was rerun (`flatness_fixed.json`); all numbers in this report are from the fixed run. Parameter distances were unaffected by the bug.

### 2.3 Finite-time tangent-map (symplectic-form) probe
Coordinates \(x=(M^{1/2}q,\; hM^{1/2}v)\), h=5 fs. The deterministic map \(F_\theta\) is the frozen DSRT `RelationalTransition` forward with fixed reference graph edges/shifts, no wrapping, no thermostat, no momentum removal. For four probe pattern families — local internal, local rotation, long-wave collective, and orthogonalized local+collective mixed — central differences in mass-weighted x with perturbation norm ε=0.02 give tangent images of 8 canonical direction vectors (q/p per pattern). We compute the restricted antisymmetric matrix \(S_k = A_k^\top\Omega A_k\) on those 8 directions and the defect \(E_k=S_k-\Omega_{\text{probe}}\), reporting relative Frobenius norm, canonical-pair deviation, cross-pattern leakage, determinant ratio, and per-pattern pair defects for k=1,2,4. This is a restricted probe of a non-Hamiltonian learned map (not a full Jacobian and not a conservation-law claim). Finite-difference convergence on B_seed1: k=1 relative defect 0.00163, 0.00147, 0.00142, 0.001435, 0.00139 for ε=0.002, 0.005, 0.01, 0.02, 0.04; k=2 0.000922, 0.000639, 0.000704, 0.000689, 0.000674.

### 2.4 Short NVE, thermostat control, branch ablation
- 30-step (150 fs) deterministic NVE from TRAIN probe frame 0: no thermostat, no momentum removal, wrap + exact periodic neighbor rebuild every step; kinetic partition via `motion_partition`.
- Thermostat control: official VAL frame 0, 100 steps (0.5 ps), 5 fs, same initial stored velocities; NVE (no thermostat, no momentum removal) vs NVT (CSVR 300 K, Tdamp=50 fs, extra_dof=6, official linear every step/angular every 100 removal), CPU single-stream RNG reset to 42 per model/protocol (constant target T, so CSVR equations match the GPU protocol up to RNG stream allocation).
- Branch ablation: `collective_off` replaces the collective output ds,dv by zeros; `proposal_only` forces correction head output to zero.
- Multi-frame replication: repeat the k=1 defect probe on first 4 TRAIN + first 4 VAL frames (8 frames), constructing probe patterns per frame with the same deterministic method, same 12 checkpoints.

### 2.5 Statistical stance
There are only three independent training seeds; T0/T1/T2 are derived from the same B weights and reuse the same two initial states. Eleven/twelve models are therefore **not** eleven/twelve independent replicates. All correlations are reported as descriptive, with leave-one-seed-out ranges, within-seed ranks, and no p-values or claims of statistical significance.

## 3. Results

### 3.1 Flat/ill-conditioned parameter→dynamics mapping

| seed | rel. param dist B→T0 | loss B (1e-5) | loss T0 (1e-5) | Δloss T0 (%) | random mean abs Δloss (1e-5) | T0/random abs loss ratio | curvature ratio (T0/random) | D 500ps B→T0 (Δ%) | KE_int B→T0 (Δ%) |
|---|---|---|---|---|---|---|---|---|---|
| seed1 | 0.138% | 10.253 | 10.426 | +1.7% | 13.36 | 0.013 | 0.022 | 0.1898→0.1524 (−19.7%) | 2.472→2.591 (+4.8%) |
| seed2 | 0.135% | 9.326 | 11.941 | +28.0% | 13.56 | 0.193 | 0.224 | 0.1153→0.3928 (+240.6%) | 2.724→1.703 (−37.5%) |
| seed3 | 0.159% | 9.453 | 9.846 | +4.2% | 21.57 | 0.018 | 0.029 | 0.0775→0.2226 (+187.2%) | 2.876→2.531 (−12.0%) |

Interpretation: across independent B seeds the weight vectors are nearly orthogonal (pairwise relative distance ≈1.38, cosine ≈0.055) yet probe loss differs by only ~10%, while tiny T0 edits (0.13–0.16% relative norm) change 500 ps diffusion by −20% to +241% and internal KE by +4.8% to −37.5%. For seeds 1 and 3 the T0 direction is extremely flat in one-step loss; for seed 2 the probe loss increase (+28%, consistent with full-VAL position RMSE +50.8% vs B) is non-negligible, but it is still ~5× flatter in loss curvature than equal-norm random directions and changes long-time diffusion by +241%. The one-step objective is therefore not identifying the long-time dynamics.

### 3.2 Single-frame symplectic-form probe

Primary 12-model probe table (including the pre-specified outlier row T1_seed2 for transparency; correlations exclude it):

| id | probe loss (1e-5) | pos RMSE (1e-4 Å) | k=1 defect | k=2 defect | k=4 defect | NVE 30-step ΔKE (eV) | D_raw (500 ps) | abs(D−Dref) | KE_int (eV) | RDF RMSE | orientation dev (ps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B_seed1 | 10.253 | 4.13 | 0.00144 | 0.00069 | 0.00322 | +0.282 | 0.1898 | 0.0117 | 2.472 | 0.0162 | 0.297 |
| T0_seed1 | 10.426 | 4.24 | 0.00103 | 0.00163 | 0.00383 | +0.439 | 0.1524 | 0.0371 | 2.591 | 0.0181 | 0.847 |
| T1_seed1 | 10.346 | 4.19 | 0.00138 | 0.00080 | 0.00346 | +0.214 | 0.0927 | 0.0968 | 2.827 | 0.0792 | 4.028 |
| T2_seed1 | 10.564 | 4.35 | 0.00235 | 0.00174 | 0.00500 | +0.224 | 0.3584 | 0.1689 | 1.901 | 0.0884 | 2.090 |
| B_seed2 | 9.326 | 4.13 | 0.00182 | 0.00134 | 0.00423 | +0.338 | 0.1153 | 0.0741 | 2.724 | 0.0588 | 2.882 |
| T0_seed2 | 11.941 | 6.32 | 0.00354 | 0.00346 | 0.00748 | +0.113 | 0.3928 | 0.2033 | 1.703 | 0.0932 | 2.269 |
| T1_seed2* | 10.774 | 4.40 | 0.00751 | 0.01112 | 0.02194 | −0.300 | 30.0710 | 29.8816 | 4.190 | 0.5439 | 3.196 |
| T2_seed2 | 10.019 | 4.30 | 0.00318 | 0.00298 | 0.00728 | +0.635 | 0.7201 | 0.5306 | 1.265 | 0.1805 | 3.273 |
| B_seed3 | 9.453 | 4.13 | 0.00079 | 0.00120 | 0.00284 | +0.253 | 0.0775 | 0.1120 | 2.876 | 0.0853 | 4.546 |
| T0_seed3 | 9.846 | 4.26 | 0.00175 | 0.00354 | 0.00805 | −0.033 | 0.2226 | 0.0342 | 2.531 | 0.0223 | 0.164 |
| T1_seed3 | 9.998 | 4.18 | 0.00124 | 0.00214 | 0.00470 | +0.035 | 0.0010 | 0.1884 | 3.686 | 0.3171 | 14.223 |
| T2_seed3 | 11.304 | 5.30 | 0.00331 | 0.00676 | 0.01404 | −0.318 | 0.2249 | 0.0354 | 2.193 | 0.0179 | 0.205 |

`*` T1_seed2 is the pre-specified collapse outlier (val600: sustained exchange from 363.2 ps, T≈3062 K, D≈59.5; aggregate mean shown).

Key numbers (excluding T1_seed2, n=11):
- k=1 relative Frobenius defect: Spearman ρ = +0.836 with D_raw, −0.827 with internal KE, +0.227 with |D−D_ref|, +0.100 with RDF RMSE, −0.373 with orientation deviation.
- k=2: +0.545 / −0.464 / +0.182; k=4: +0.655 / −0.582 / +0.118. Only k=1 is |ρ|≥0.6 for both signed D_raw and internal KE.
- Leave-one-seed-out k=1 ρ(D_raw): drop seed1 0.821, drop seed2 0.857, drop seed3 0.786 (same-seed within-seed rank ρ=0.8,0.8,0.8 across B/T0/T1/T2).
- T0-vs-B direction (compared with pooled relation sign): D_raw 3/3, internal KE 3/3 for k=1; k=2/k=4 each 2/3 for both when requiring direction consistent with the negative KE relation. T2-vs-B D_raw direction 3/3; T1-vs-B 2/3 (T1_seed3 is the mismatch: near-zero diffusion and poor RDF/orientation despite only modestly elevated k=1 defect).
- Pattern decomposition of k=1 pair defect (ρ with D_raw / internal KE): local_internal +0.90/−0.91, local_rotation −0.05/+0.10, long_wave_collective +0.38/−0.35, local_collective_mixed +0.78/−0.79; cross-pattern leakage +0.855/−0.873. The signal is local-internal-row dominated, not a global phase-space property.
- Including T1_seed2 (n=12 sensitivity): k=1 ρ(D_raw)=0.874, ρ(internal KE)=−0.406; T1_seed2 has the largest defect (k=1 0.00751 vs B 0.001–0.002) and the most extreme NVE drift (−0.300 eV), but its aggregate internal KE is contaminated by the 3062 K collapse.

Redundancy/confounding:
- Across the 11 models, D_raw and internal KE are almost perfectly rank-correlated: ρ = −0.991.
- Partial Spearman: k1–D_raw | internal KE = +0.22; k1–internal KE | D_raw = +0.02; k1–D_raw | position RMSE = +0.664; k1–D_raw | internal KE and position RMSE = +0.021; D_raw–internal KE | k1 = −0.971. local_internal pair defect–D_raw | internal KE = −0.015.
- One-step position RMSE itself has ρ=+0.736 with D_raw, and one-step internal-KE bias explains a different axis (D_abs_error ρ=+0.655, RDF +0.655, orientation +0.673, but D_raw −0.200).

#### Multi-frame replication (8 frames: TRAIN0–3 + VAL0–3; k=1; ε=0.02)

The single-frame k=1 result is **not stable across reference frames**. Per-frame Spearman ρ across the 11 models (T1_seed2 excluded):

| metric | per-frame ρ(D_raw): min / median / max | positive frames | frames with \|ρ\|≥0.6 | per-frame ρ(KE_internal): min / median / max | negative frames |
|---|---|---|---|---|---|
| k=1 relative Frobenius defect | 0.055 / 0.455 / 0.836 | 8/8 | 3/8 | −0.827 / −0.391 / +0.009 | 7/8 |
| k=1 canonical-pair mean | 0.045 / 0.318 / 0.791 | 8/8 | 2/8 | −0.755 / −0.268 / +0.009 | 7/8 |
| k=1 cross-pattern leakage RMS | 0.127 / 0.555 / 0.855 | 8/8 | 4/8 | −0.873 / −0.559 / −0.073 | 8/8 |
| k=1 local_internal pair defect | −0.527 / 0.309 / 0.900 | 6/8 | 3/8 | −0.909 / −0.323 / +0.482 | 6/8 |
| k=1 local_rotation pair defect | −0.091 / 0.082 / 0.336 | 6/8 | 0/8 | −0.264 / −0.032 / +0.155 | 4/8 |
| k=1 long_wave_collective pair defect | 0.300 / 0.405 / 0.555 | 8/8 | 0/8 | −0.573 / −0.382 / −0.255 | 8/8 |
| k=1 local_collective_mixed pair defect | 0.118 / 0.395 / 0.782 | 8/8 | 1/8 | −0.791 / −0.382 / −0.109 | 8/8 |

Model-level aggregation across the 8 frames (rank across 11 models): overall k=1 relative defect median-over-frames ρ(D_raw)=0.627, ρ(KE_internal)=−0.564; mean-over-frames 0.636 / −0.582. Cross-pattern leakage median 0.673 / −0.682 (mean 0.782 / −0.773). Local_internal pair defect median 0.491 / −0.418 (mean 0.800 / −0.755, driven by outlier-sensitive extremes). Rotation remains ≈0; long-wave remains ≈0.35–0.45. Within-model frame-to-frame standard deviation is a median 28.2% of the model median (range 13.1–50.9%), while between-model median coefficient of variation (excluding T1_seed2) is 35.1%: between-model differences are comparable to frame-to-frame probe fluctuations. B-only ordering remains non-monotonic (medians B_seed1 0.00113, B_seed2 0.00120, B_seed3 0.00108 vs D_raw 0.190, 0.115, 0.0775). Aggregate-frame partial correlations remain unstable: for median-over-frames overall k1, ρ(D|KEint)=0.619; for median cross leakage ρ(D|KEint)=−0.029 and ρ(KEint|D)=−0.153; for mean cross leakage ρ(D|KEint)=0.189.

Conclusion of replication: the single chosen probe frame produced a threshold-crossing correlation, but the same probe on other fixed TRAIN/VAL frames gives much weaker and variable correlations; sign is mostly consistent (positive with D_raw, negative with KEint) but magnitude is not. The candidate symplectic hypothesis is therefore **not robustly supported**.

### 3.3 Branch ablation: collective vs refinement/local backbone

All 12 B/T0/T1/T2 checkpoints (results in `branch_ablation.csv`, `branch_symplectic.csv`):

- One-step probe loss: `collective_off / full` = 1.0135–1.0329 (+1.4–3.3%); `proposal_only / full` = 9.5–13.8×.
- One-step internal-KE bias: full ranges −0.0200 to +0.0063 eV; collective_off −0.0211 to +0.0048 eV (small mixed shifts); proposal_only is positive in all 12 models, +0.0272 to +0.0603 eV. The correction/refinement stage is required for correct internal energy partition; the collective branch is not.
- 30-step NVE Δtotal KE: collective_off is lower than full in 12/12 models (e.g. T0_seed1 0.439→0.372 eV, T2_seed2 0.635→0.577 eV, T2_seed3 −0.318→−0.401 eV); proposal_only is more positive than full in 11/12 and larger in magnitude (up to 1.135 eV for T0_seed1). Collective removal consistently reduces NVE KE drift by ~0.05–0.10 eV, while it is not sufficient for stability.
- k=1 symplectic probe under ablation: collective_off increases relative Frobenius defect in 12/12 (median ratio 1.188, range 1.061–1.336), cross-pattern leakage in 12/12 (median 1.155, range 1.057–1.413), and local_internal pair defect in 12/12 (median 1.298, range 1.065–23.2; near-zero baselines B_seed3 0.00007→0.00099 and T1_seed3 0.00004→0.00091 dominate the high ratios). Proposal_only inflates relative defect (median 4.69×, range 1.24–10.2×), dominated by cross-pattern leakage (~0.0073–0.0079 vs full ~0.0008–0.0061).
- Implication: the collective branch slightly improves tangent-form preservation even though it slightly worsens one-step loss and NVE drift; the k=1 defect is carried by the local proposal/refinement mapping and its cross-mode coupling, not by the collective operator. Branch ablation therefore does not rescue a collective-focused corrective hypothesis, nor does it identify a simple branch-level cause of the cross-seed differences.

### 3.4 NVE vs NVT thermostat control

Official VAL frame 0, 100 steps (0.5 ps) at 5 fs; NVE has no thermostat and no momentum removal, NVT uses CSVR T=300 K, Tdamp=50 fs, extra_dof=6 with official linear/angular momentum removal. CPU single-stream RNG reset to seed 42 per model/protocol. All runs finite. Results (`thermostat_control.csv`, `thermostat_control.json`, time series `thermostat_series.npz`):

| id | NVE ΔKE_tot (eV) | NVE ΔKE_int (eV) | NVE mean T (K) | NVE final T (K) | NVE final internal MSD (Å²) | NVT ΔKE_tot (eV) | NVT ΔKE_int (eV) | NVT mean T (K) | NVT final T (K) | NVT final internal MSD (Å²) |
|---|---|---|---|---|---|---|---|---|---|---|
| B_seed1 | +0.269 | +0.048 | 295.7 | 300.1 | 1.084 | +0.438 | +0.118 | 292.6 | 306.9 | 0.886 |
| B_seed2 | −0.140 | −0.097 | 296.2 | 283.4 | 0.824 | +0.102 | +0.179 | 292.2 | 293.3 | 0.829 |
| B_seed3 | +0.199 | +0.383 | 295.5 | 297.2 | 0.864 | +0.262 | +0.288 | 293.3 | 299.8 | 0.937 |
| T0_seed1 | +0.975 | +0.665 | 302.6 | 328.8 | 1.131 | +0.659 | +0.445 | 295.1 | 316.0 | 0.921 |
| T0_seed2 | −0.044 | −0.249 | 287.9 | 287.3 | 1.049 | +0.753 | +0.053 | 290.5 | 319.8 | 0.746 |
| T0_seed3 | −0.689 | −0.001 | 278.8 | 261.1 | 0.930 | −0.179 | +0.100 | 285.9 | 281.8 | 1.093 |
| T1_seed1 | −0.728 | −0.221 | 289.0 | 259.5 | 1.098 | +0.266 | +0.413 | 290.9 | 300.0 | 1.042 |
| T1_seed2 | −1.085 | −0.886 | 258.4 | 244.9 | 0.833 | +0.094 | −0.755 | 280.2 | 293.0 | 1.224 |
| T1_seed3 | −0.480 | +0.447 | 284.7 | 269.6 | 0.824 | +0.033 | +0.389 | 289.3 | 290.5 | 0.877 |
| T2_seed1 | +0.438 | +0.152 | 291.9 | 306.9 | 1.037 | +0.813 | +0.359 | 291.7 | 322.2 | 0.928 |
| T2_seed2 | +0.642 | +0.086 | 306.5 | 315.3 | 1.201 | −0.085 | −0.327 | 295.9 | 285.7 | 1.111 |
| T2_seed3 | −1.119 | −0.318 | 264.8 | 243.6 | 0.792 | −0.122 | +0.269 | 281.6 | 284.1 | 0.953 |

- Propagator vs thermostat: NVE already shows large, model-dependent KE drift in 0.5 ps, including opposite signs among the three original B seeds; the frozen maps are not thermodynamically neutral. CSVR constrains the total-KE exchange around the target and changes short-time internal-KE exchange substantially (for several checkpoints the sign of ΔKE_tot flips; short-window final T still spans 281.8–322.2 K), so thermostat/interface mismatch is a real short-time amplifier, but it does not explain away the propagator differences and does not rescue T1_seed2's internal-KE collapse (−0.755 eV in 0.5 ps under NVT) or anomalous internal MSD (1.224 Å², largest).
- Correlations with 500 ps behavior excluding T1_seed2 (n=11; descriptive): NVE ΔKE_tot vs D_raw ρ=+0.282, NVE ΔKE_int vs D_raw ρ=−0.364, NVE final internal MSD vs D_raw ρ=+0.355; NVT ΔKE_int vs D_raw ρ=−0.655, NVT ΔKE_int vs KE_internal ρ=+0.645, NVT final internal MSD vs D_raw ρ=+0.218. These short-window metrics are weak or confounded and do not provide a clean mechanism; they do show that thermostat coupling can induce a short-time internal-KE signature correlated with D_raw that is weaker in NVE (NVE ΔKE_int vs D_raw −0.364 vs NVT −0.655), which is consistent with the CSVR interface amplifying an underlying internal-mode distortion.

## 4. Pre-registered decision evaluation

Config criteria (verbatim):
- Symplectic hypothesis: supported only if short-k symplectic defect ranks consistently with long-term diffusion/internal-KE across frozen B seeds and R15 arms (|Spearman ρ|≥0.6 with consistent sign after excluding T1_seed2, and consistent T0-vs-B direction for ≥2/3 seeds); otherwise abandon without training.
- Flat-manifold hypothesis: supported if B→T0 relative parameter distance / loss change is small while long-term observable changes are large, and path loss curvature is much smaller than equal-norm random perturbation.

Evaluation:
- **Flat-manifold:** supported as a descriptive phenomenon (strongest seeds 1/3; seed2 is an ill-conditioned non-flat-loss direction with huge long-time change; no training implication alone).
- **Symplectic hypothesis:** only the single-frame k=1 aggregate metric meets the numerical correlation/T0-direction thresholds, and only for the signed transport/internal-KE axis; it does not meet them for k=2/4, for D_abs_error/RDF/orientation, is concentrated in one probe pattern, and adds essentially no information beyond internal KE. Multi-frame replication shows per-frame median ρ(D_raw)=0.455 and ρ(KEint)=−0.391, and aggregated-frame median ρ(D_raw)=0.627 / ρ(KEint)=−0.564 (mean 0.636/−0.582); the pre-registered |ρ|≥0.6 threshold is therefore not robustly met for both transport and internal KE across frames. Therefore the hypothesis as a general mechanism for cross-seed/Round-15 behavior is **not supported**, and no structure-inducing training is authorized.
- **No-training rule:** this diagnostic round performed zero optimizer updates and authorizes no Round 16; any future intervention needs a separately pre-registered protocol.

## 5. Limitations

- Three independent seeds only; T0/T1/T2 are 0.13–0.16% perturbations of the same B checkpoints and share initial states; all cross-model correlations are descriptive and non-independent.
- Primary symplectic probe uses one reference graph and one finite-difference step; probe patterns are a small subset of phase space; DSRT is a non-Hamiltonian displacement/velocity map, so symplectic defect is a diagnostic score, not a physical conservation-law violation.
- Behavior metrics depend on the Round-15 500 ps rollouts/reference MD window; T1_seed2 is a physical collapse outlier; aggregate two-initial means can be dominated by one collapsed trajectory.
- D_raw and internal KE are nearly collinear across the 11 models, so attribution to one over the other is not identifiable from this observational analysis; partial correlations are descriptive only.
- Branch ablations are static inference-time zeroings on frozen weights, not retrained models; they isolate which sub-computation contributes to the observed map, not which component would matter after adaptation. Only 30-step (0.15 ps) NVE drift from one TRAIN probe frame and 100-step (0.5 ps) NVE/NVT from one VAL initial state were measured; short trajectories cannot predict 500 ps transport reliably.
- Thermostat control is CPU single-stream with seed reset per model, not the official GPU RNG stream allocation; the constant target temperature makes the CSVR rescaling equations identical, but individual noise realizations and short-window temperatures differ from the GPU rollout. NVE results have no thermostat randomness.
- The single-frame symplectic result is sensitive to the probe frame (per-frame median ρ(D_raw)=0.455 across 8 frames; within-model relative SD median 28.2%); the script probe uses only four pattern families and q/p directions (8 of 384 coordinates), so it is a sampled tangent probe, not the full Jacobian defect. The k=1/2/4 defects are small (O(10⁻³)) relative to the probe norm and finite-difference noise (~10–15% on B_seed1), so only large model differences are meaningful.
- No TEST split was used anywhere in this diagnostic round.

## 6. Recommended next steps (no training yet)

1. Treat single-step loss parity as insufficient evidence of dynamical equivalence; report the flat-manifold/seed sensitivity result as a central negative/mechanistic finding.
2. Keep the k=1 local-internal tangent defect only as a candidate diagnostic covariate; do not add a symplectic penalty or launch Round 16 from the current evidence. If a future intervention is considered, it must be a minimal, pre-registered, independently seeded test with unseen initial states and validation-only selection.
3. Resolve reference-MD protocol differences (Water bond-angle force-field mismatch; Quartz electrostatics treatment) before making absolute physical-fidelity claims; repeat frozen-weight diagnostics on Quartz as a cross-system check.
4. For publication positioning, build the evidence matrix around (a) reproducible cross-system results, (b) the flat-manifold/ill-conditioning result, (c) clean negative Round-15 result with corrected T1 noise-floor interpretation, and (d) explicit limitations; do not target NMI on the current evidence.
