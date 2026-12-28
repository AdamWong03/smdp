# Post-Round-15 Frozen-Weight Phase-Space Diagnostics v2 (Corrected)

**Generated:** 2026-12-29 (Asia/Shanghai)  
**Nature:** zero-training frozen-weight diagnostic correction; **zero optimizer updates**, no new rollouts, no TEST split.  
**Scope:** replaces the symplectic-probe part of `results/phase_space_diagnostics/` / `PHASE_SPACE_DIAGNOSTICS_REPORT.md` for the three-independent-pattern analysis. All v1 files are retained unchanged as historical outputs.  
**Config:** `configs/phase_space_diagnostics_v2.json` (SHA-256 `364177b5c43f86f16350b389c6e0779d21245859053755d8fc1940d09ef4b343`).  
**Code:** `code/phase_space_diagnostics_v2.py`, `code/test_phase_space_v2.py`, `code/phase_space_finalize_v2.py`, `code/round16_run_p0_v2.sh`.  
**Outputs:** `results/phase_space_diagnostics_v2/` (`diagnostics_v2.json/.csv`, `replication_v2.json/.csv`, `branch_v2.json/.csv`, `branch_ablation_v2.csv`, `tensors/`, `finalize_v2.json`, `regression_test_v2.json`).

## 0. Bottom line

1. **The v1 fourth probe direction was numerically degenerate and has been removed.** v1 defined `local_collective_mixed = local_internal + 0.85*long_wave_collective` and then Gram–Schmidt normalised four directions. The fourth lies exactly in the span of the first and third; v1 normalised a floating-point residual (~1e-17) and produced `s0_expected_max_abs_err` of 0.43–0.82. v2 uses only the three linearly independent patterns `local_internal`, `local_rotation`, `long_wave_collective`.
2. **v2 float64 basis checks pass at machine precision.** On the primary TRAIN0 frame: rank 3/3, singular values `[1.00585, 0.999999, 0.994115]`, pre-normalization residual norms `[1.0, 1.0, 0.999931]`, `max|Q Qᵀ − I| = 4.44e-16`, and on all 12 checkpoints `max|S0 − Ω_probe| = 2.22e-16` (`< 1e-10` requirement). Regression tests reject a linearly dependent fourth direction (`rank 3 < 4`, smallest singular value 3.15e-16) and a zero direction instead of silently normalising them.
3. **Corrected TRAIN0 correlations reproduce the expected reference values** (11 models excluding the pre-specified T1_seed2 collapse outlier): k=1 `ρ(D_raw)=0.764`, `ρ(D_abs_error)=0.182`; k=2 `0.518 / 0.155`; k=4 `0.573 / 0.155` (observed 0.7636/0.1818, 0.5182/0.1545, 0.5727/0.1545; differences ≤0.0005).
4. **The multi-frame conclusion is unchanged:** the single-frame k=1 correlation is not robust across the 8 fixed TRAIN/VAL frames (per-frame `ρ(D_raw)` min/median/max = −0.018 / 0.423 / 0.791; positive in 7/8; `|ρ|≥0.6` in only 2/8; k=1 median `ρ(KE_internal) = −0.350`; mean within-model frame-to-frame SD ≈ 21% of median). The symplectic-structure hypothesis is **not** robustly supported; **no symplectic-structure loss training is authorized**.
5. **Two wording corrections to the old report** (numbers verified in v2):
   - `collective_off` lowers the **signed** 30-step NVE `ΔKE_total` in **12/12** checkpoints, but the **absolute** `|ΔKE_total|` decreases in only **8/12** (not lower for `T0_seed3`, `T1_seed2`, `T1_seed3`, `T2_seed3`).
   - `collective_off` **increases** one-step probe loss in **12/12** (ratio 1.0135–1.0329, median 1.0276), i.e., the collective branch makes a small **positive** contribution to one-step prediction; it is not accuracy-neutral/negative.

## 1. Fix and verification of probe basis

- Three independent patterns are built in float64 mass-weighted coordinates `x_q = √M q` with COM removal (`local_internal`, `local_rotation`, smooth `long_wave_collective` sine mode), then orthonormalised by two-pass modified Gram–Schmidt.
- Explicit guards (all raise rather than normalize):
  - non-finite input or raw norm `< 1e-12`;
  - SVD rank `< P` (rank tolerance `1e-12`);
  - smallest singular value `< 1e-6`;
  - pre-normalization residual norm `< 1e-6` for any pattern after two reorthogonalization passes;
  - final `max|Q Qᵀ − I| >= 1e-10`;
  - `max|S0 − Ω_probe| >= 1e-10`.
- Regression test `code/test_phase_space_v2.py` (`regression_test_v2.json`): all pass. A dependency input equal to v1's four-pattern construction raises `linearly dependent probe patterns: rank 3 < 4, singular_values=[..., 3.15e-16]`; near-zero input raises `near-zero probe pattern(s) before normalization`.
- All full tensors are saved so no re-inference is needed for re-analysis: `results/phase_space_diagnostics_v2/tensors/main_tensors.npz` (basis, S0, S0_expected, Sk and tangent A matrices for k=1/2/4 for all 12 checkpoints), `replication_tensors_v2.npz` (12 models × 8 frames × k=1/2/4), `branch_tensors_v2.npz` (full / collective_off / proposal_only × 12 checkpoints × primary frame), plus JSON containing canonical pair values, cross-pattern block norms and full 2×2 cross-block matrices.

## 2. TRAIN0 corrected results (12 checkpoints, 3 patterns)

Probe: fixed TRAIN frame 0; ε=0.02; k=1/2/4; 6 canonical tangent directions (3 patterns × q/p). `S0` error 2.22e-16 for every checkpoint. Correlations exclude the pre-specified collapse outlier `T1_seed2` (n=11); descriptive only (3 independent base seeds, derived arms share weights).

| k | `ρ(D_raw)` | `ρ(D_abs_error)` | `ρ(KE_internal)` | expected v1-check `ρ(D_raw)/ρ(D_abs)` | match |
|---|---|---|---|---|---|
| 1 | **0.7636** | **0.1818** | −0.7273 | 0.764 / 0.182 | ≤0.0004 |
| 2 | **0.5182** | **0.1545** | −0.4364 | 0.518 / 0.155 | ≤0.0005 |
| 4 | **0.5727** | **0.1545** | −0.5000 | 0.573 / 0.155 | ≤0.0005 |

Key pattern decomposition at k=1: `local_internal` pair defect ρ(D_raw)=+0.900 / ρ(KE)=−0.909; `long_wave_collective` +0.382 / −0.345; `local_rotation` −0.055 / +0.100; cross-pattern leakage +0.618 / —. The single-frame signal remains concentrated in the `local_internal` block, not a global phase-space property.

Finite-difference convergence (B_seed1, TRAIN0, 3-pattern v2 basis; `S0` error 2.22e-16 at every ε):

| ε | k=1 rel. defect | k=2 rel. defect | k=4 rel. defect |
|---|---|---|---|
| 0.002 | 0.0014717 | 0.0010373 | 0.0039928 |
| 0.005 | 0.0014235 | 0.0006788 | 0.0035182 |
| 0.01 | 0.0013857 | 0.0007009 | 0.0035900 |
| 0.02 | 0.0013776 | 0.0007363 | 0.0035766 |
| 0.04 | 0.0013355 | 0.0006941 | 0.0035423 |

At primary ε=0.02, relative variation versus ε=0.01 is ~0.6% (k=1), 4.8% (k=2), 0.4% (k=4); small absolute defects (~1e-3–4e-3) remain at the finite-difference noise floor.

## 3. Eight-frame TRAIN/VAL replication (v2, k=1/2/4)

Frames: TRAIN0–3 and VAL0–3 (first 4+4 fixed probe graphs); 12 checkpoints; ε=0.02; 3 patterns; excluding `T1_seed2`, n=11. Each row has 8 per-frame Spearman correlations vs 500 ps behavior from Round 15.

| metric | ρ(D_raw) min / median / max | positive frames | frames \|ρ\|≥0.6 | ρ(KE_int) median | ρ(D_abs) median |
|---|---|---|---|---|---|
| k=1 relative Frobenius defect | −0.018 / **0.423** / 0.791 | 7/8 | 2/8 | −0.350 | 0.064 |
| k=2 relative Frobenius defect | 0.136 / 0.491 / 0.709 | 8/8 | 2/8 | −0.414 | 0.159 |
| k=4 relative Frobenius defect | 0.127 / 0.450 / 0.882 | 8/8 | 2/8 | −0.382 | 0.127 |
| k=1 canonical-pair mean | −0.082 / 0.345 / 0.727 | 7/8 | 2/8 | −0.277 | — |
| k=1 cross-pattern leakage | −0.300 / 0.246 / 0.618 | 6/8 | 1/8 | −0.259 | — |
| k=1 pair defect local_internal | (see JSON) | — | — | — | — |

Per-frame k=1 overall ρ(D_raw): train0 0.764, train1 0.355, train2 0.582, train3 0.100, val0 −0.018, val1 0.491, val2 0.791, val3 0.236. Per-model k=1 frame-to-frame SD / median = 0.11–0.49 (median 0.21); the single-frame threshold crossing does not survive frame variation. Sign consistency is moderately positive for D_raw but magnitude is not stable; D_abs_error remains essentially uncorrelated.

## 4. Branch controls (full / collective_off / proposal_only; 12 checkpoints)

v2 re-ran both symplectic probe (k=1/2/4, primary TRAIN0) and one-step loss / mode-bias / 30-step NVE ablation for all 12 B/T0/T1/T2 checkpoints under the corrected 3-pattern basis.

- **One-step loss:** `collective_off / full` = 1.0135–1.0329 (median 1.0276), **12/12 increased** → collective branch makes a small positive one-step contribution. `proposal_only / full` = 9.48–13.83× (median 11.81×), confirming refinement/local backbone dominates accuracy.
- **30-step NVE signed ΔKE_total:** `collective_off` is lower than `full` in **12/12** (range of differences ~−0.05 to −0.10 eV), as in v1.
- **30-step NVE absolute |ΔKE_total|:** lower in only **8/12**; not lower for `T0_seed3`, `T1_seed2`, `T1_seed3`, `T2_seed3`. The old report's statement must therefore be read as signed lowering (12/12), not absolute-drift reduction.
- **Proposal-only** makes NVE drift more positive in the expected subset and strongly increases symplectic defects.
- **v2 symplectic defect ratios:** `collective_off/full` k=1 median 1.168 (range 1.063–1.299, 12/12 >1), k=2 median 1.221, k=4 median 1.160; `proposal_only/full` k=1 median 5.318 (range 1.79–12.46). Cross-leakage ratios: collective_off k=1 median 1.015 (mean 1.032), proposal_only 8.17×. The qualitative v1 conclusion holds: the local proposal/refinement backbone carries the k=1 tangent-form defect and the collective branch slightly improves it, despite increasing one-step loss slightly.

## 5. Pre-registered interpretation

- The corrected probe still shows a **single-frame** k=1 association with D_raw and internal KE, but it does not generalize across fixed frames (median ρ(D_raw)=0.423, 2/8 frames with |ρ|≥0.6), does not explain `D_abs_error` (median 0.064), and remains dominated by the internal pattern. The symplectic-structure hypothesis is **not supported as a robust general mechanism**.
- The corrected report does not change the earlier decision: **no symplectic-structure loss, no additional statistical-matching loss, no new training direction** is authorized by these diagnostics.
- All old `results/phase_space_diagnostics/` and `PHASE_SPACE_DIAGNOSTICS_REPORT.md` files remain unmodified for provenance; v2 replaces only the symplectic correlation conclusions for the Round-16 record.
