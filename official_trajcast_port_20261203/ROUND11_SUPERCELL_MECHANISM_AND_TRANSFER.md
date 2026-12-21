# ROUND11_SUPERCELL_MECHANISM_AND_TRANSFER

Sync time: **2026-12-21 ~21:45 CST** (post-completion synchronization; supercell new-state/S1-S2-S3/fixed_C GPU controls and second-seed transfer were **not launched** because all shared GPUs remained occupied by other users — see §3.4/R11-11; no new supercell rollout result is claimed). Original report snapshot: 2026-12-18 ~18:02 CST. Scope: frozen DSRT-C v2 B/C checkpoints on 1536-atom 2×2×2 Water supercells (and matching Quartz 1296-atom diagnostics), protocol `round6-com-v1` (Water 5 fs, 50 fs CSVR, linear momentum every step, angular every 100; Quartz 30 fs, 75 fs CSVR, linear every step, angular off), same initial positions/velocities/cell per comparison. No spectral weights were retrained.

## 1. P1-A1 — Mathematical / implementation verification

Source: `code/spectral_collective.py` (`_modes_for_cell_cpu`, `SpectralCollective._normalization`), `code/spectral_fixed_physical_utils.py`, `code/round11_spectral_replication_audit.py`, outputs `results/round11/supercell/spectral_replication_audit.json` / `results/round11/plot_data/spectral_replication_audit.json`. Code verified actual mode selection:
- Reciprocal lattice rows `2π (A^{-1})^T`; zero mode `(0,0,0)` is excluded; the complete ± mode set is enumerated/sorted deterministically.
- Relative operator: grid `[-4,4]^3` excluding zero, selected `|k| <= 2 k_min(cell)`; on a 2×2×2 supercell `k_min` halves so `k_max` halves while K stays 32 (Water) / 18 (Quartz).
- Fixed-physical operator: explicit cutoff from `configs/spectral_fixed_physical.json`, integer enumeration range derived from `|n_i| <= cutoff ||a_i||/(2π)` with no fixed cap; selects all ± reciprocal vectors inside the physical cutoff (with boundary tolerance `max(1e-9, 1e-6*cutoff)`). Water `k_cut = 1.012013 Å⁻¹`, `K_train = 32`; Quartz `k_cut = 0.774956 Å⁻¹`, `K_train = 18`.
- Per-mode learned norm filters `s_filter(|k|), v_filter(|k|)` are applied identically to cos/sin coefficients; reconstruction is divided by `K_train` for S2 (`normalization_mode="training_cell"`) or by actual target-cell mode count `K_current` for S3 (`normalization_mode="current_cell"`, new backward-compatible Round-11 diagnostic; learned weights unchanged). No mode-dependent trainable weights other than norm filters; parameter count unchanged (`2,365,642`, spectral module `8,026`).

### Mode counts and exact replication consistency

| System | Training-cell modes relative/fixed | 2×2×2 supercell modes relative/fixed | Shared training-cell modes in supercell | New supercell modes | Relative k_max primitive / supercell (Å⁻¹) | Fixed k_max primitive / supercell (Å⁻¹) |
|---|---:|---:|---:|---:|---|---|
| Water | 32 / 32 | 32 / 256 | 32 | 224 | 1.012013 / 0.506007 | 1.012013 / 1.012013 |
| Quartz | 18 / 18 | 18 / 142 | 18 | 124 | 0.774956 / 0.387478 | 0.774956 / 0.774956 |

Exact 2×2×2 tiling tests (primitive atom-major tiling; supercell residual evaluated on the first-tile atoms; `code/round11_spectral_replication_audit.py`):
- Non-mapped supercell coefficients cancel as expected on exact tiling: FP64 max abs for unmapped modes `2.99e-14` (Water 224 unmapped) / `3.00e-14` (Quartz 124 unmapped); mapped coefficients match `8×` primitive unweighted sum to `2.13e-14` (Water) / `1.11e-14` (Quartz). FP32 roundoff is `1.28e-5` (Water unmapped) / `9.68e-6` (Quartz unmapped), with mapped `8×` diff `1.53e-5` / `6.68e-6`.
- Spectral-operator tiling scalar residual ratio (tiled first tile / primitive) and max abs difference (zero-bias random module, FP64/FP32; authoritative current `spectral_replication_audit.json`):
  - S2 (`training_cell` normalization, K_train): Water ratio `1.0`, max diff `0.0` FP64 and `4.66e-10` FP32; Quartz ratio `1.0`, max diff `0.0` FP64 and `6.24e-10` FP32. S2 preserves exact replication amplitude/consistency to numerical precision.
  - S3 (`current_cell` normalization, K_current=256/142): Water tiled/primitive scalar residual ratio **`0.125`** (1/8) and max diff `8.553e-4`; Quartz ratio **`0.126761`** (18/142) and max diff `7.099e-4` (FP64 and FP32 essentially same). This reflects the deliberate division by `K_current` instead of `K_train`: S3 breaks exact replication amplitude scaling (it systematically scales the mode sum by K_train/K_current on the supercell) and is therefore a **distribution-shift/amplitude-scaling diagnostic**, not an exact-replication-preserving operator. This is an important mechanism limitation of S3 (anomaly R11-03), not an error in S2.
- Full frozen-model single-step tiled consistency on real official Water/Quartz frames (first-tile max abs difference vs primitive):
  - Water FP32: pos `3.986e-6 Å`, vel `3.055e-7 Å/fs` (primitive displacement RMS `0.05749 Å`); FP64: pos `2.089e-6 Å`, vel `2.130e-7 Å/fs`.
  - Quartz FP32: pos `1.188e-6 Å`, vel `8.661e-8 Å/fs` (primitive displacement RMS `0.07374 Å`); FP64: pos `1.077e-6 Å`, vel `6.724e-8 Å/fs`.
  These FP32/FP64 errors are near numerical precision/implementation accumulation levels, confirming the implementation respects periodic tiling; they are **not** evidence of real equilibrated-supercell dynamical accuracy.

## 2. P1-A2 — S1/S2/S3 definitions on the same frozen B checkpoint

| Variant | Reciprocal cutoff | Reconstruction normalization | Meaning |
|---|---|---|---|
| S1 = original B (`orig_B`) | Relative: `|k| ≤ 2 k_min(cell)`, K=32 on 2×2×2 Water | Target-cell mode count K_current (32) | Original frozen B; on 2×2×2 supercell physical `k_max` halves vs training cell |
| S2 = `fixed_B` (`spectral_fixed_physical` default) | Fixed physical cutoff from training cell, K=256 Water (142 Quartz) | `K_train` (32 Water / 18 Quartz) | Preserves training-cell reconstruction normalization and adds physical high-k modes; exact tiling-preserving |
| S3 = `fixed_B_S3` (`normalization_mode="current_cell"`) | Fixed physical cutoff, K=256/142 | `K_current` (256/142) | Tests whether dividing by enlarged mode count changes amplitude/behavior; breaks exact replication scaling ratio 0.125 / 0.1268, so interpreted as distribution-shift diagnostic |
| `fixed_C` | Fixed physical cutoff, K=256/142 | `K_train` (32/18) | Same operator/normalization as S2 applied to frozen C checkpoint (current-position/current-velocity collective) |

No retraining of spectral weights was performed. S1/S2 differ only in reciprocal cutoff/mode set; S2/S3 differ only in reconstruction normalization; fixed_B/fixed_C add the checkpoint difference.

## 3. P1-A3 — Real independently equilibrated supercells

### 3.1 Initial states and provenance

| State label | File | Provenance / number | Temperature (3N−3 frame) | Use status |
|---|---|---|---|---|
| state0 | `size_generalization/water_super_initial.extxyz` | frame 0 of 20 ps independent NVT short dump `traj.super.water.short.dump` (1536 atoms, 24.8344 Å cubic) | see `supercell_states_metadata.json` / protocol | Round-10 A/orig_B/fixed_B 500 ps complete |
| frame250ps | `size_generalization/water_super_initial_frame250ps.extxyz` | frame at 250 ps (step 500000) of 500 ps Reference long dump `traj.super.water.long.dump` | `295.08 K` from protocol (`295.1 K` per extraction) | Round-10 fixed_B 500 ps complete; Round-11 analysis complete |
| frame100ps (new) | `size_generalization/water_super_initial_frame100ps.extxyz` | frame 1000 / LAMMPS step 200000 / t=100.0 ps of same long dump; SHA `5a0ff3…`; `results/round11/supercell/additional_initial_states.json` | `292.72 K` (3N−3) | New independent equilibrated configuration; not an exact copy; short/500 ps diagnostics not launched as of 2026-12-21 sync (deferred, R11-11) |
| frame400ps (new) | `size_generalization/water_super_initial_frame400ps.extxyz` | frame 4000 / LAMMPS step 800000 / t=400.0 ps of same long dump; SHA `a2dde0…`; 1536 atoms, 24.8344 Å cell | `300.19 K` (3N−3) | New independent equilibrated configuration; not an exact copy; short/500 ps diagnostics not launched as of 2026-12-21 sync (deferred, R11-11) |

All four are distinct equilibrium configurations sampled at widely separated times from the 1536-atom Reference MD long dump / its 20 ps equilibration; none is a copied periodic image of another initial state. The 1536-atom Reference MD has 512 water molecules (`24.8344 Å` cubic cell) and forms the size-matched reference: `results/round10_super500_cache/reference_500ps.npz`, `size_generalization/traj.super.water.long.dump`, `size_generalization/water_super_reference.json`. Do not use the 192-atom 0.189463 reference for 1536-atom diffusion; use the 1536 reference block-D `0.225908 ± 0.016383 Å²/ps` (5×100 ps blocks, 10–90 ps fit, from `ROUND10_WATER_SUPER_500PS_ANALYSIS.json` `reference.oxygen_msd.blocks`; earlier docs also quote `0.2249 ± 0.0163`, but the stored block analysis gives `0.225908 ± 0.016383` and is the authoritative comparison value).

### 3.2 Completed 500 ps state-0 matrix (Round 10 reuse + Round 11 checks)

Source: `ROUND10_WATER_SUPER_500PS_ANALYSIS.json`, `ROUND10_WATER_SUPER_500PS.md`, `results/round11/plot_data/supercell_summary.csv`. Protocol `round6-com-v1` Water, 5 fs, 50 fs CSVR, linear every step/angular every 100, seed 42, frames sampled every 0.1 ps (5001 frames over 500 ps). Reference T = `300.20 ± 6.24 K`; KE trans/rot/int = `19.910/19.878/19.633 eV` (total `59.422 eV`); block D = `0.225908 ± 0.016383 Å²/ps` (5×100 ps, 10–90 ps); RDF RMSE reference self = `0.0109/0.0066/0.0065` (O–O/O–H/H–H); no topology events (max assigned O–H 1.158 Å); COM VACF integral 0–1 ps `0.0313 ps`, first zero 0.2 ps.

| Config | T (K) | RDF RMSE O–O/O–H/H–H | KE trans/rot/int (eV) | block D ± SD (Å²/ps) | abs D err vs 1536 ref | Fit D 50–400 ps | MSD 1/10/100/end ps (Å²) | COM VACF int 0–1 ps / zero (ps) | Topology event | Step time (s, shared GPU log) |
|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|
| reference 1536 MD | 300.20 ± 6.24 | 0.0109 / 0.0066 / 0.0065 | 19.910 / 19.878 / 19.633 | 0.2259 ± 0.0164 | 0 | 0.2345 | 2.059 / 14.532 / 137.16 / 677.32 | 0.0313 / 0.20 | none | NA |
| A | 420.45 ± 61.87 | 0.5780 / 0.2659 / 0.7226 | 55.797 / 14.443 / 13.639 | 4.6662 ± 1.6199 (post-event pathological; not normal D) | 4.4403 | 4.6985 | 20.916 / 268.305 / 2903.02 / 13318.64 | 0.0928 / 4.30 | **43.0 ps, max 1019, max O–H 21.43 Å** | 0.1414 |
| orig_B = S1 | 316.18 ± 39.96 | 0.0910 / 0.0590 / 0.1059 | 26.280 / 20.103 / 16.073 | 1.0184 ± 1.3573 (includes post-event block; not normal D) | 0.7925 | 0.5689 | 5.922 / 58.976 / 402.95 / 2945.49 | 0.0605 / 0.30 | **408.8 ps, max 832, max O–H 21.30 Å** | 0.1197 |
| fixed_B = S2 | 300.12 ± 6.35 | 0.0327 / 0.0208 / 0.1073 | 20.774 / 20.127 / 18.428 | 0.2838 ± 0.0195 | 0.0579 | 0.2701 | 2.358 / 17.897 / 167.50 / 837.60 | 0.0340 / 0.20 | none (max assigned O–H 1.179 Å) | 0.1082 |

Geometry/Maxwell checks (state-0): reference bond `1.0311 Å`, angle `107.67°`, O/H velocity std ratios `1.001/0.999`; A bond `9.3696 Å`, angle `91.74°` (collapsed), O/H ratios `1.472/0.644`; orig_B bond `2.0391 Å`, angle `106.67°` (degraded), ratios `1.121/0.933`; fixed_B bond `1.0335 Å`, angle `109.17°`, ratios `1.020/0.989` (stable/reference-like). The fixed-physical cutoff + training normalization S2 keeps the 1536-atom supercell physically stable and improves collective density/current correlations substantially vs S1/A: shared-k F RMSE (0.1–2 ps) A `0.104`, orig_B `0.083`, fixed_B `0.036`; CL RMSE `0.046 / 0.017 / 0.014`; CT RMSE `0.102 / 0.039 / 0.011`; coarse spectrum RMSE `0.009 / 0.008 / 0.005` (from `ROUND10_COLLECTIVE_DYNAMICS_SUMMARY.json`; temporal window dispersion caveats in that report).

### 3.3 Round-11 quality-checked completed second-state fixed_B (frame250ps, 500 ps)

Recovered from Round-10 completed `results/round10_water_super_extension/fixed_B_frame250ps_500ps/` (100000 steps = 500 ps, `COMPLETED`, protocol `round6-com-v1`, initial T `295.08 K`? protocol; analysis via `code/round11_analyze_supercell_run.py` → `results/round11/supercell/analysis/fixed_B_frame250ps_500ps.json`; 5001 sampled frames, dt=0.1 ps):
- T = `300.07 ± 6.19 K` (min 276.99, max 327.48 K).
- RDF RMSE vs 1536 reference: O–O `0.0341`, O–H `0.0206`, H–H `0.1086`; peaks O–O `2.74 Å` (g=3.013), O–H `1.02 Å` (g=30.25), H–H `1.70 Å` (g=2.908).
- KE trans/rot/internal/total: `20.828 / 20.116 / 18.417 / 59.361 eV`.
- Block D (5×100 ps blocks, 10–90 ps): **`0.2976 ± 0.0135 Å²/ps`** (abs err vs 1536 reference `0.0717`, signed `+0.0717`). This is higher than state-0 fixed_B `0.2838 ± 0.0195` (both on same reference `0.225908`), showing initial-state sensitivity: fixed_B is stable/reference-like on two distinct equilibrated states, but its absolute diffusion error differs by state and is positive in both (`+0.058` and `+0.072 Å²/ps`), not zero.
- COM VACF integral 0–1 ps `0.0340 ps`, first zero 0.2 ps.
- Topology events: none; max assigned O–H `1.199 Å`; max exchange count 0; geometry bond/angle stable (see JSON).
- Caveat: this trajectory starts at frame 250 ps of the same long Reference MD dump; it is a distinct equilibrated configuration, not an exact copy, but there is no separately started 500 ps length-matched reference trajectory originating at frame 250 ps. Comparison uses the equilibrium 1536-atom reference ensemble/500 ps reference; this is labeled as a second-initial-state transfer test against equilibrium reference, not a paired same-time trace.

### 3.4 New independent initial states (frame100ps/frame400ps) and controls status

States frame100ps and frame400ps are extracted and QC'd (`results/round11/supercell/additional_initial_states.json`: frame100ps T `292.72 K`, SHA-256 `5a0ff323a8077a41f1e471c37ff886502dd0b29a71ad23d29638b4fb50f4743e`; frame400ps T `300.19 K`, SHA-256 `a2dde0ed2016c59824638959717f627e32fe9178b1362d24f22ef5d8ccd2ad13`; both 1536 atoms, 24.8344 Å cell), and a runner + analyzer are ready (`code/round11_supercell_runner.sh`, `code/round11_analyze_supercell_run.py`). **Status at 2026-12-21 sync: no supercell rollout on these two new states (nor any new S1/S2/S3/fixed_C or second-seed transfer run) has been launched/completed.** All six shared GPUs were occupied by other users' processes at every check during Round-11 completion and at sync (2026-12-21 21:42 CST: free memory 1.6–47.6 GiB, utilization 35–100%, all compute processes from other users; no project GPU job remained). This is recorded as remaining/deferred work (R11-11), not as a completed or failed experiment. Planned comparison matrix (not yet results): S1 (orig_B), S2 (fixed_B), S3 (fixed_B current-cell norm), fixed_C on three independent states (state0/frame250ps + at least frame100ps/frame400ps) at 50–100 ps diagnostics, then 500 ps S1/S2/fixed_C across three states as resources permit; S3 at least one pre-determined state 500 ps; second training seed B (`runs/dsrt_independent_water_B_50k/best.pt`) scale transfer on at least one additional state. None of these pending rollouts is reported as completed here.

### 3.5 Common pre-event window analyses (completed reanalyses)

For trajectories with topology events, full-horizon statistics are contaminated and must be paired with common pre-event windows. Completed Round-11 reanalyses of the existing Round-10 state-0 trajectories use the previously sampled 0.1 ps arrays (`results/round10_super500_cache/{A,orig_B,fixed_B}.npz`, no new simulation) and the exact frozen analyzer; outputs `results/round11/supercell/analysis/{orig_B_state0_20_400ps,fixed_B_state0_20_400ps,A_state0_20_40ps}.json`. For the 20–400 ps window (380 ps duration), block-D is 3×100 ps temporal blocks within that window (fit 10–90 ps), reported as a common-window diagnostic distinct from full 500 ps/5-block values.

| Config / window | T (K) | KE trans/rot/int/total (eV) | RDF RMSE O–O/O–H/H–H | Block D ± SD (Å²/ps) (blocks) | abs D err vs 1536 ref 0.225908 | Topology within window | COM VACF int 0–1 ps (ps) | Geometry bond Å / angle° |
|---|---:|---|---:|---:|---:|---|---:|---|
| orig_B (S1), 20–400 ps common window | 298.95 ± 6.23 | 21.590 / 20.564 / 17.040 / 59.193 | 0.0545 / 0.0323 / 0.1120 | 0.3444 ± 0.0040 (3×100 ps) | 0.1185 | none; max assigned O–H 1.200 Å; full-run event at 408.8 ps lies outside window | 0.0372 | 1.033 / 109.18 |
| fixed_B (S2), 20–400 ps common window | 300.26 ± 6.29 | 20.726 / 20.202 / 18.523 / 59.451 | 0.0322 / 0.0210 / 0.1090 | 0.2819 ± 0.0175 (3×100 ps) | 0.0560 | none; max assigned O–H 1.179 Å | 0.0339 | 1.034 / 109.17 |
| A, 20–40 ps valid short window | 302.17 ± 6.47 | 18.566 / 18.565 / 22.785 / 59.916 | 0.0540 / 0.0387 / 0.1075 | **not estimable / None** | **not estimable** | none in 20–40 ps; full-run collapse event occurs at 43.0 ps (after window) | 0.0225 | 1.035 / 109.10 |

Interpretation of common-window result: before orig_B's 408.8 ps topology event (20–400 ps), fixed_B=S2 still shows lower RDF RMSE (O–O 0.0322 vs 0.0545; O–H 0.0210 vs 0.0323), closer KE partitioning (internal 18.52 eV vs 17.04 eV; source reference 19.63 eV; translation 20.73 vs 21.59 eV; reference 19.91 eV), and smaller absolute D error (0.0560 vs 0.1185 Å²/ps) than orig_B. Thus the state-0 S2 vs S1 improvement is not solely an artifact of post-event divergence. However orig_B's 20–400 ps D (0.344 ± 0.004) differs from its full-run fit (50–400 ps 0.5689) because full-run statistics are event-contaminated; the pre-event window is the appropriate normal comparison. A's only valid diffusion-free window is 20–40 ps (20 ps << formal 100 ps block), so no A diffusion coefficient is claimed for that window; only descriptive T/KE/RDF/geometry are reported, with full A trajectory values above explicitly marked as collapsed/post-event. These reanalyses are of already-completed Round-10 state-0 trajectories, not new simulations or new initial states.

### 3.6 Existing incomplete 2.5 ns fixed_B supercell

`results/round10_water_super_extension/fixed_B_2p5ns/` remains **partial/incomplete** (~473,558/500,000 steps ≈ 2365 ps; no `COMPLETED`, no saved RNG/state checkpoint). It is not labeled completed 2.5 ns, is excluded from completed supercell evidence, and no new large 2.5 ns supercell trajectory was launched in Round 11 (per prompt; the complete state-0 and frame250ps 500 ps runs are retained). Anomaly R11-05.

## 4. P1-A5 — Quartz supercell / exact replication + normalization diagnostics

Existing Quartz 15 ns formal matrix (8 trajectories: orig/ind B/C × VAL300/600; `results/round7_quartz_15ns/`) was reused; no new large Quartz long MD launched. Frozen definitions:
- Corrected protocol `round6-com-v1`: 30 fs, 75 fs CSVR, linear momentum every step, angular off, `extra_dof=3`; corrected initial states `results/round7_quartz_init/val{300,600}_seed42.extxyz` with saved shared velocities; no wrong historical velocity labels/mismatched potential COM artifacts.
- Quartz `analysis.json` full-production RDF vs first 1 ns block RDF are separate: full 15 ns Si–O RDF RMSE has C < B in **3/4** pairings (independent VAL600: B `0.1042` < C `0.1104`); first-block Si–O has C < B in **4/4** pairings; do not revive old “15 ns = first-block” claim. Round-11 report inherits `results/paper_results_audit/quartz_15ns_summary.csv` in plot_data with both columns separate.
- Quartz 15 ns potential-energy distribution is **unavailable**; the 1 ns `energy_nvt.json` rerun is not a 15 ns PE substitute. Quartz VDOS results are primarily temporal overlap vs first window (not external-reference accuracy).
- Exact replication audit (same current audit JSON): Quartz training cell 18 modes, 2×2×2 supercell relative 18 / fixed 142 (18 shared, 124 new); non-mapped coefficient cancellation FP64 max `3.00e-14` and mapped-vs-8×-primitive diff `1.11e-14`, FP32 `9.68e-6` / `6.68e-6`; S2 training-cell normalization preserves tiled/primitive scalar residual ratio 1.0 (max diff `0.0` FP64 / `6.24e-10` FP32); S3 current-cell normalization breaks exact replication scaling with ratio `0.126761` (=18/142) and max diff `7.099e-4`; full-model first-tile consistency FP32 pos `1.188e-6 Å` / vel `8.66e-8 Å/fs`, FP64 `1.077e-6` / `6.72e-8` (primitive displacement RMS 0.07374 Å). Existing Quartz supercell 100 ps diagnostics (`results/round10_collective_cache/quartz_super_*`, `ROUND10_COLLECTIVE_DYNAMICS.json`) retained in plot_data collective tables; no new large Quartz supercell MD.
- Mixed/negative Quartz evidence preserved; no claim that Water cutoff/normalization findings transfer identically to Quartz.

## 5. Answers to Q6/Q7 with current evidence

- **Q6 (do fixed physical cutoff and reconstruction normalization independently explain supercell changes?):** Implementation/replication diagnostics establish that S1 vs S2 changes physical reciprocal cutoff/mode coverage (32→256 Water modes; 256 includes new physical high-k modes) while S2 vs S3 changes only reconstruction normalization (`K_train` vs `K_current`), and S3 breaks exact replication scaling (`1/8` Water). Thus the two factors are cleanly separable in code and exact-tiling math. Existing state-0 results show S2 (fixed cutoff + training norm) is stable and much closer to reference/collective dynamics than S1 (relative cutoff) and A; however S3 real-trajectory behavior and multiple new-state controls are not yet executed, so we cannot yet isolate the normalization effect empirically on physical dynamics beyond exact-replication diagnostics. Do not attribute the state-0 S1→S2 improvement solely to cutoff until S3/new-state runs complete.
- **Q7 (do supercell improvements persist across initial states and common pre-event windows?):** With two completed initial states (state0, frame250ps), fixed_B=S2 is stable/reference-like on both (no events, T ~300 K, KE internal ~18.4 eV, RDF O–O 0.033–0.034, block D 0.284 / 0.298 vs reference 0.226). That is encouraging but only two states, both fixed_B/S2; S1, S3, fixed_C on extra states and common pre-event window comparisons are not yet complete, and fixed_B's absolute D error is positive on both states (state difference ~0.014 Å²/ps). Claims of general supercell improvement remain **preliminary / in progress**, not three-state or mechanism-confirmed.

## 6. Files and commands

- Code: `code/spectral_collective.py`, `code/spectral_fixed_physical_utils.py`, `code/round11_spectral_replication_audit.py`, `code/round11_prepare_supercell_states.py`, `code/round11_supercell_runner.sh`, `code/round11_analyze_supercell_run.py`, `code/run_dsrt_rollout.py` (`--spectral-normalization-mode current_cell`), `code/round11_build_plot_data.py`.
- Results: `results/round11/supercell/spectral_replication_audit.json`, `additional_initial_states.json`, `analysis/fixed_B_frame250ps_500ps.json`, `analysis/*_20_400ps.json`/`A_state0_20_40ps.json` (when complete), `results/round11/plot_data/supercell_summary.csv`, `spectral_replication_audit.json`, `spectral_replication_flat.csv`, `inherited_audit/quartz_*`, `collective_*`.
- Initial states: `size_generalization/water_super_initial.extxyz`, `water_super_initial_frame100ps.extxyz`, `water_super_initial_frame250ps.extxyz`, `water_super_initial_frame400ps.extxyz`; reference `size_generalization/traj.super.water.long.dump`, `water_super_reference.json`, `results/round10_super500_cache/reference_500ps.npz`.
- Logs: `logs/round11_supercell_window_*.log`, `logs/round11_supercell_*.log`.
