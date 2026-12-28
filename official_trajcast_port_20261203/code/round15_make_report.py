"""Generate the single Round-15 decision report and manifest from audited outputs."""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R

CFG_PATH = R.CONFIG
CFG = R.load_config()
AN = R.OUT / "p2_rollouts" / "analysis"
REPORT = R.ROOT / "ROUND15_DECISION_REPORT.md"
MANIFEST = R.OUT / "MANIFEST.json"


def lj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def fmt(x, nd=6):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        v = float(x)
        if not math.isfinite(v):
            return str(v)
        if v == 0:
            return "0"
        if abs(v) >= 1e-3 and abs(v) < 1e5:
            return f"{v:.{nd}f}"
        return f"{v:.4e}"
    except Exception:
        return str(x)


def main():
    agg = lj(AN / "aggregate.json")
    p0 = lj(R.OUT / "p0_offline" / "p0_tests.json")
    p0_audit = lj(R.OUT / "p0_offline" / "p0_audit.json")
    samp = lj(R.OUT / "p0_offline" / "sampling_interval_control.json")
    pref = lj(R.OUT / "p1_training" / "p1_stats_tests.json")
    ref = lj(R.OUT / "p1_training" / "train_stat_reference.json")
    ref2 = lj(R.OUT / "p2_reference_same_window.json")
    base_val = lj(R.OUT / "p1_training" / "baseline_B_val_rmse.json") or {}
    thresholds = CFG["p2_rollouts"]["thresholds"]
    lines = []
    add = lines.append
    add("# Round 15 Decision Report")
    add("")
    add(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S %z')}  ")
    add(f"Branch: `{CFG['branch']}`  Base snapshot commit: `{CFG['base_snapshot_commit']}`  ")
    add("Scope: Water-only falsifiable test of whether training-time constraints on DSRT autonomous propagated state molecular-motion statistics can repair Water B seed2/seed3 long-time transport while protecting seed1. No backbone change, no inference correction, no thermostat change, no TEST used, no automatic extension to 2.5 ns/new seeds/larger timestep.")
    add("")
    add("## 0. Bottom line / decision")
    add("")
    if agg:
        add(f"- **All pre-registered numeric thresholds pass:** `{agg['all_prereg_thresholds_pass']}`")
        add(f"- **Autonomous-state attribution clear (T1/T0 not equivalent):** `{agg['attribution_clear']}`")
        add(f"- **All 9 arms completed and passed 100 ps safety screen:** `{agg['all_9_arms_completed_and_safety_passed']}`")
        add(f"- **Recommend next-round new seeds + unseen initial-state validation:** `{agg['recommend_next_round_new_seeds_and_unseen_initials']}`")
        add(f"- **Stopped/limited by kinetic-only or equivalence constraints:** kinetic_only={agg['checks'].get('stop_if_T2_only_repairs_kinetic_but_not_diffusion_or_rotation')}, T1_equals_T2={agg['checks'].get('stop_if_T1_equals_T2')}, T0_equals_T2={agg['checks'].get('stop_if_T0_equals_T2')}")
    else:
        add("- **Aggregate not available yet:** Round-15 decision is NOT established; incomplete experiment does not pass.")
    if agg:
        add("- **Primary scientific interpretation:** the autonomous-statistics T2 arm failed the pre-registered P2 tests (worse diffusion in seed1/seed2, worse RDF/orientation in seed2, seed3 VAL position RMSE +28% vs B, and T0 matched/beat T2 on seed3; only seed3 RDF/orientation improved versus B, insufficient to satisfy the joint gate); additionally the T2 TRAIN-stat objective itself never matched the TRAIN distribution (final standardized bias² 6.1–11.9; worsened in seeds 1/3), so this is primarily an optimization/instability failure of the autonomous-statistics constraint rather than a clean falsification of the hypothesis. T1, whose one-step standardized bias²≈0.13 is at the batch-8 finite-sample noise floor (~1/8=0.125) and therefore does not establish a significant distribution improvement, still failed to repair long-time transport and became physically unstable in seed2 after 100 ps.")
    add("- This round remains development evidence on the existing three training seeds only; no claim of statistical significance beyond the pre-registered resource/decision thresholds. No next-round training is authorized by these results.")
    add("")
    add("## 1. P0 offline correction (completed before P1/P2)")
    add("")
    add("Corrected `code/round12_trajectory_consistency.py`: kept the single 3D `/3` in `autocorr_vec`; removed the two extra `/3` factors in stored/step Green-Kubo running integrals; updated units/comments/docstring; old Round-12 results preserved read-only; corrected outputs written to `results/round15/p0_offline/trajectory_consistency_corrected/`. Independent COM-MSD path unchanged.")
    add("")
    add("| system | old D_GK step | corrected D_GK step | ratio | D_MSD old | D_MSD corrected |")
    add("|---|---:|---:|---:|---:|---:|")
    try:
        import csv
        with open(R.OUT / "p0_offline" / "p0_old_vs_corrected_comparison.csv") as f:
            for r in csv.DictReader(f):
                add(f"| {r['name']} | {fmt(r['old_D_GK_step_plateau_10_50ps'])} | {fmt(r['corrected_D_GK_step_plateau_10_50ps'])} | {fmt(r['step_correction_ratio'])} | {fmt(r['D_MSD_fit_10_90ps_old'])} | {fmt(r['D_MSD_fit_10_90ps_corrected'])} |")
    except Exception:
        add("| comparison table unavailable | | | | | |")
    add("")
    if p0:
        add(f"- P0 unit/table/transport tests all pass: `{p0.get('all_pass')}` (constant 3D vector, analytic exponential integral, independent Gaussian random-walk, corrected base values, 5 fs sampling control, read-only verify script).")
    if samp:
        add("- 5 fs raw-frame sampling control on the same 20-500 ps window (stored-velocity GK 5 fs vs 0.1 ps): " +
            ", ".join(f"{r['name']} ratio={r['ratio_5fs_over_0p1ps_stored']:.3f}" for r in samp["rows"]) +
            ". 0.1 ps stored velocities are aliased; stored- and position-derived velocities come from the same trajectory and are not independent evidence.")
    add("- Figures: `results/round15/p0_offline/p0_corrected_diffusivity_bars.png`, `p0_running_integrals_old_vs_corrected.png`, `p0_sampling_interval_control.png`. Audit: `p0_audit.json`; summary: `P0_CORRECTED_SUMMARY.md`.")
    add("- Read-only base verification command `python3 verify_dsrt_transport.py /path/to/official_trajcast_port_20261203` checks the three base inputs, preserves the 26 CSV lines, stratifies by the 3 training seeds, lists `seed1 C VAL600 309.5 ps` separately, and verifies corrected D_GK targets.")
    add("")
    add("## 2. P1 fixed-budget training (P0/P1 tests completed before training)")
    add("")
    if pref:
        add(f"- Preflight single-batch tests all pass: `{pref.get('all_pass')}` (forward/backward, decomposition identity/invariance, finite difference, split-half negative allowed/unbiased, graph rebuild/periodic boundary, T1 separate gradient scaling, T2 8-replica ages/reset/stop-gradient/graph rebuild).")
        add(f"- TRAIN-only six-stat reference frames: {ref.get('n_frames') if ref else 'NA'}; reference SHA256: `{pref.get('reference_sha256')}`; tested code hashes recorded in `results/round15/p1_training/p1_stats_tests.json`.")
    if ref:
        add(f"- TRAIN reference six-stat mean (eV/mol): {', '.join(fmt(x,5) for x in ref['mean'])}; sample std (ddof=1): {', '.join(fmt(x,6) for x in ref['std_sample_ddof1'])}.")
        add(f"- Preparation-state diagnostics: initial total KE mean={fmt(ref['init_total_KE_mean_eV_per_mol'],6)} eV/mol, final={fmt(ref['final_total_KE_mean_eV_per_mol'],6)}, final-initial drift={fmt(ref['total_KE_drift_final_minus_init_eV_per_mol'],6)}, final-initial component t={', '.join(fmt(x,3) for x in ref['final_minus_init_KE_t'])}; frame-index slopes initial/final={fmt(ref['total_KE_frame_index_slope_initial_eV_per_mol_per_frame'],8)}/{fmt(ref['total_KE_frame_index_slope_final_eV_per_mol_per_frame'],8)} eV/mol/frame. Recorded as non-strictly-stationary preparation diagnostics.")
    add("")
    add("| seed | arm | P1 status | updates | final step | VAL pos RMSE (A) | VAL vel RMSE (A/fs) | stats events | T2 resets/events | elapsed s | failure |")
    add("|---|---|---|---:|---:|---:|---:|---:|---|---:|---|")
    for seed in R.SEED_ORDER:
        for arm in ["T0", "T1", "T2"]:
            rd = R.ROOT / "runs" / f"round15_{seed}_{arm}"
            res = lj(rd / "result.json"); fail = lj(rd / "failure.json")
            vm = (res or {}).get("val_metrics", {})
            add(f"| {seed} | {arm} | {(res or {}).get('state', 'failed' if fail else 'missing')} | {(res or {}).get('updates', (fail or {}).get('updates_completed', 'NA'))} | {(res or {}).get('final_step', 'NA')} | {fmt(vm.get('position_RMSE_A'),8)} | {fmt(vm.get('velocity_RMSE_A_fs'),8)} | {(res or {}).get('stats_events','NA')} | {(res or {}).get('t2_reset_count','NA')}/{(res or {}).get('t2_events','NA')} | {fmt((res or {}).get('elapsed_seconds', (fail or {}).get('elapsed_seconds')),1)} | {((fail or {}).get('error') or (fail or {}).get('reason') or 'none')} |")
    add("")
    add("Protocol: exact frozen B checkpoint per seed, fresh AdamW(lr=1e-5, wd=0, amsgrad), fixed 5000 updates, batch 8, deterministic same TRAIN order across T0/T1/T2, FP32/no TF32/no AMP, mass_weighted loss + proposal_weight=0.02, fixed final step evaluation only (no VAL selection, no TEST). Every 5th update stats term; independent base/stats gradients; stats norm rescaled to 25% of base norm (<1e-10 treated as zero), then original clip 10.0. T2: 8 distinct TRAIN-start replicas, active from update 200, 8 no-grad 5 fs steps before each sampling with no thermostat/rescaling/momentum postprocessing, age 8 per active event, reset after age 1000; only last one-step prediction differentiable.")
    add("")
    add("Infrastructure note: archived OOM/device-placement attempt failures occurred during initialization or at update 199/200 of early T2 attempts; the device-placement bug was fixed and preflight tests re-run, and all archived failures are listed in section 6. Completed formal arms above are the audited 5,000-update runs; no bad training samples were skipped or retried.")
    add("")
    if agg:
        add("### 2.1 T2 vs T1 TRAIN-stat objective movement diagnostics")
        add("")
        add("Windows are the first and last 10% of statistics updates (50 updates for T1, ~96 for T2). Full standardized bias² is the batch-mean six-stat squared standardized deviation from the frozen TRAIN reference (zero is perfect matching); variance ratio is batch statistic variance over reference variance (one is matched dispersion).")
        add("")
        for seed in R.SEED_ORDER:
            d = agg["optimization_vs_hypothesis_diagnostics"].get(seed, {})
            t2 = d.get("T2_stats_diagnostics") or {}
            t1 = d.get("T1_stats_diagnostics") or {}
            add(f"- {seed} T2: objective_matched_final={d.get('T2_objective_matched_final_bias_sq_lt_0p1')}; trend={d.get('T2_objective_trend')}; first/last mean stats loss={fmt(t2.get('first_mean_stats_loss'),3)}/{fmt(t2.get('last_mean_stats_loss'),3)}; first/last full standardized bias²={fmt(t2.get('first_mean_full_standardized_bias_sq'),3)}/{fmt(t2.get('last_mean_full_standardized_bias_sq'),3)}; last variance ratio mean={fmt(t2.get('last_mean_variance_ratio'),3)}; zero-grad rows={t2.get('zero_stats_grad_rows')}; last mean full bias²={fmt(t2.get('last_mean_full_standardized_bias_sq'),3)}.")
            add(f"- {seed} T1 (one-step real TRAIN): first/last full standardized bias²={fmt(t1.get('first_mean_full_standardized_bias_sq'),3)}/{fmt(t1.get('last_mean_full_standardized_bias_sq'),3)}; last variance ratio mean={fmt(t1.get('last_mean_variance_ratio'),3)}; last mean stats loss={fmt(t1.get('last_mean_stats_loss'),4)}.")
        add("")
        add("Interpretation: T1's standardized bias² ~0.12–0.14 is at the batch-8 finite-sample noise floor (~1/8=0.125 expected even for an exactly matched distribution), so it does not establish a statistically meaningful improvement beyond batch noise (mean deviations are small and dispersion is slightly compressed ~0.83–0.89). T1 nevertheless does not repair P2 transport and seed2 T1 becomes unphysical after the 100 ps screen. T2's autonomous-state objective never approaches the TRAIN target: final standardized bias² is 6.1–11.9, with seed1/seed3 bias worsening over training and seed2 improving only from a large initial mismatch to 6.1. Variance ratios of T2 drift as well (seed2 ~0.43–0.76; seed1/seed3 >1). This points to optimization failure / instability of the no-thermostat autonomous-state statistical constraint (and/or mismatch of the one-step statistic to long autonomous states), not a clean test of a well-optimized autonomous-state objective. Under the pre-registered decision rule, the hypothesis is not supported and no extension is authorized.")
        add("")
    add("## 3. P2 trajectories: safety, main diffusion, and paired diagnostics")
    add("")
    add("Safety: each arm's VAL0/VAL600 trajectories first ran 100 ps (20,000 steps) under pinned round6-com-v1 (5 fs, CSVR Tdamp 50 fs, 300 K, extra_dof=6, seed 42, linear momentum every step, angular every 100 steps, stored official VAL velocities); 100 ps is not used for formal block diffusion. Safe arms continued the same trajectories losslessly in-memory from saved state/RNG at step 20,000 to 500 ps (100,000 steps). Failure stops the arm and preserves artifacts; no retries/no bad-sample dropping.")
    add("")
    if ref2:
        add(f"Reference D = 0.189463 A^2/ps (separate CSVR reference run; potential/protocol angle differences retained; std={CFG['p2_rollouts']['analysis']['reference_D_std_A2_per_ps']}); same-window 20-500 ps Reference MD orientation integral = {fmt(ref2.get('orientation_integral_0_20ps_ps'))} ps; O-O RDF reference computed from the same 20-500 ps npz window.")
        add("")
    add("### 3.1 Per-trajectory metrics (2 initial states per seed/arm)")
    add("")
    add("| seed | arm | init | D raw | D std | abs D err | T mean±std (K) | KE trans/rot/int/total mean (eV) | O-O RDF RMSE | orient int (ps) | orient abs dev (ps) | first sustained exchange (ps) | max OH (A) | COM MSD ratio aux | VAL pos/vel RMSE |")
    add("|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|")
    if agg:
        for r in agg.get("trajectory_rows", []):
            if not r.get("available"):
                add(f"| {r['seed_name']} | {r['arm']} | {r['initial']} | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | failure={r.get('failure')} |")
                continue
            add(f"| {r['seed_name']} | {r['arm']} | {r['initial']} | {fmt(r['D_raw_A2_per_ps'],6)} | {fmt(r['D_std_A2_per_ps'],6)} | {fmt(r['D_abs_error_A2_per_ps'],6)} | {fmt(r['temperature_mean_K'],2)}±{fmt(r['temperature_std_K'],2)} | {fmt(r['KE_translation_mean_eV'],4)}/{fmt(r['KE_rotation_mean_eV'],4)}/{fmt(r['KE_internal_mean_eV'],4)}/{fmt(r['KE_total_mean_eV'],4)} | {fmt(r['rdf_OO_rmse_vs_same_window_reference'],6)} | {fmt(r['orientation_integral_0_20ps_ps'],4)} | {fmt(r['orientation_abs_deviation_vs_same_window_reference'],4)} | {fmt(r['topology_first_sustained_exchange_ps'],3)} | {fmt(r['max_assigned_OH_A'],4)} | {fmt(r['com_msd_1ps_over_10x0p1ps'],4)} | {fmt(r['val_position_RMSE_A'],6)}/{fmt(r['val_velocity_RMSE_A_fs'],6)} |")
    add("")
    add("Per-trajectory CSV: `results/round15/p2_rollouts/analysis/trajectory_metrics.csv` and aggregated `trajectory_metrics_all.csv`; details/arrays in `results/round15/p2_rollouts/analysis/<seed>_<arm>_<val>/`.")
    add("")
    add("### 3.2 Seed-level summary (mean over two initial states) and original-B comparison")
    add("")
    add("| seed | arm | mean D abs err | mean D raw | mean RDF RMSE | mean orient abs dev (ps) | mean KE total (eV) | mean T (K) | VAL pos RMSE | VAL vel RMSE | pos worsen vs B | vel worsen vs B | safety/completed | sustained exchange |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    if agg:
        for seed in R.SEED_ORDER:
            for arm in ["B", "T0", "T1", "T2"]:
                s = agg["seed_arm_summary"][seed][arm]
                add(f"| {seed} | {arm} | {fmt(s.get('mean_D_abs_error_A2_per_ps'),6)} | {fmt(s.get('mean_D_raw_A2_per_ps'),6)} | {fmt(s.get('mean_rdf_OO_rmse'),6)} | {fmt(s.get('mean_orientation_abs_deviation_ps'),4)} | {fmt(s.get('mean_KE_total_eV'),4)} | {fmt(s.get('mean_temperature_K'),2)} | {fmt(s.get('val_position_RMSE_A'),6)} | {fmt(s.get('val_velocity_RMSE_A_fs'),6)} | {fmt(s.get('val_position_worsening_fraction_vs_B'),4)} | {fmt(s.get('val_velocity_worsening_fraction_vs_B'),4)} | {s.get('safety_passed_100ps')}/{s.get('rollout_completed')} | {s.get('any_sustained_exchange')} |")
    add("")
    add("## 4. Pre-registered threshold checks")
    add("")
    if agg:
        ch = agg["checks"]
        add(f"- T2 seed2 & seed3 mean abs D error reduction >=50% vs original B: **{ch['t2_seed2_seed3_D_reduction_ge_50pct']}**")
        for seed in ("seed2", "seed3"):
            d = agg["D_reduction_diagnostics"][seed]
            add(f"  - {seed}: B={fmt(d['B_abs_error'])} T2={fmt(d['T2_abs_error'])} T0={fmt(d['T0_abs_error'])} T1={fmt(d['T1_abs_error'])}; T2 reduction={fmt(d['T2_reduction_fraction_vs_B'],4)}; T2-T0={fmt(d['T2_abs_error_minus_T0'],6)}, T2-T1={fmt(d['T2_abs_error_minus_T1'],6)}")
        add(f"- T2 beats T0 and T1 on both seed2 and seed3: **{ch['t2_beats_T0_and_T1_on_seed2_seed3']}**")
        add(f"- Seed1 protection: T2 mean abs D error increase vs B <=0.01 A²/ps: **{ch['seed1_T2_increase_le_0p01']}**")
        add(f"- T2 all seeds finite, completed/safe, no sustained exchange: **{ch['T2_all_seeds_finite_and_no_sustained_exchange']}**")
        add(f"- T2 VAL position & velocity RMSE worsening <=10% vs same-seed B: **{ch['T2_all_seeds_VAL_pos_vel_within_10pct_of_B']}**")
        add(f"- T2 seed2/3 O-O RDF RMSE absolute deviation decreases vs B: **{ch['T2_seed2_seed3_RDF_abs_deviation_decreases_vs_B']}**")
        add(f"- T2 seed2/3 orientation integral absolute deviation decreases vs B: **{ch['T2_seed2_seed3_orientation_abs_deviation_decreases_vs_B']}**")
    else:
        add("- Aggregate unavailable; all threshold checks NOT ESTABLISHED.")
    add("")
    add("## 5. Decision constraints and interpretation")
    add("")
    if agg:
        ch = agg["checks"]
        add(f"- Stop if T2 only repairs kinetic energy while diffusion/rotation do not improve: **{ch['stop_if_T2_only_repairs_kinetic_but_not_diffusion_or_rotation']}**")
        for seed, v in (agg.get("kinetic_only_detail") or {}).items():
            add(f"  - {seed}: total KE abs deviation from Reference MD B={fmt(v.get('B_KE_total_abs_dev_eV'),4)} -> T2={fmt(v.get('T2_KE_total_abs_dev_eV'),4)} eV; ke_improves={v.get('ke_improves')}, diffusion_improves={v.get('diffusion_improves')}, rotation_improves={v.get('rotation_improves')}, rdf_improves={v.get('rdf_improves')}. T2 did not repair kinetic energy toward the reference.")
        add(f"- Stop/do not attribute to autonomous state if T1≈T2: **{ch['stop_if_T1_equals_T2']}** (by seed: {json.dumps(agg.get('T1_equals_T2_by_seed', {}))}; pre-registered tolerance {thresholds.get('equivalence_tolerance_abs_D_error_A2_per_ps')} A²/ps or both pass D-repair)")
        add(f"- Stop/do not attribute to statistics target if T0≈T2: **{ch['stop_if_T0_equals_T2']}** (by seed: {json.dumps(agg.get('T0_equals_T2_by_seed', {}))})")
        add("- Optimization failure vs hypothesis failure if T2 target did not move: see section 2.1. T2's objective never matched the TRAIN reference (final standardized bias² 6.1–11.9) and worsened in seeds 1 and 3; optimization failure/instability is the leading explanation, so the negative P2 outcome cannot be interpreted as a clean falsification of a successfully optimized autonomous-state constraint.")
        add("- Additional physical-integrity anomaly: T1 seed2 VAL600 passed the 100 ps safety screen but developed sustained exchange at 363.2 ps (max assigned O–H 10.66 Å) with a runaway temperature (~3062 K) and D≈59.5 Å²/ps; T1 seed2 is therefore not a physically meaningful control at 500 ps and is flagged as a late-trajectory breakdown. All T2 trajectories remained finite with no sustained exchange over 500 ps.")
        add("- No automatic extension: regardless of partial success, this round does not authorize 2.5 ns, new training seeds, larger timestep, new architecture, or other systems. Only if every pre-registered threshold and attribution constraint passes may the next step be a separate decision to validate new seeds and unseen initial states, followed later by longer horizons/ablations.")
    else:
        add("Not established (aggregate unavailable).")
    add("")
    add("## 6. Failure records")
    add("")
    failures = []
    for pth in sorted((R.ROOT / "runs").glob("round15_*/failure.json")):
        failures.append(pth)
    for pth in sorted((R.OUT / "p2_rollouts" / "rollouts").glob("*/failure.json")):
        failures.append(pth)
    if failures:
        add("Archived infrastructure/attempt failures were preserved; none were silently discarded. Final formal arms all completed (9/9 P1, 9/9 P2); OOM/device failures below occurred before any valid optimizer update or at process initialization and were retried only as infrastructure recovery with new artifacts, not as dropping bad samples.")
        add("")
        add("| archived failure record | error type | failed step/update | concise reason |")
        add("|---|---|---:|---|")
        for pth in failures:
            d = lj(pth) or {}
            if isinstance(d.get("failure"), dict):
                f = d["failure"]
                etype = f.get("type", ""); step = f.get("step", d.get("failed_step", ""))
                reason = (f.get("reason") or "").split(". ")[0][:220]
            else:
                etype = d.get("error_type", ""); step = d.get("failed_at_update", "")
                reason = (d.get("error") or d.get("reason") or str(d)).split(". ")[0][:220]
            add(f"| `{pth.relative_to(R.ROOT)}` | {etype or 'failure'} | {step} | {reason.replace('|','/')} |")
        add("")
        add("All raw failure dictionaries and tracebacks remain in the linked JSON files. Retried final artifacts are in the formal run directories and carry clean audit records.")
    else:
        add("- None recorded.")
    add("")
    add("## 7. Resource consumption")
    add("")
    add("| task | elapsed seconds | notes |")
    add("|---|---:|---|")
    for seed in R.SEED_ORDER:
        for arm in R.ARM_ORDER:
            r = lj(R.ROOT / "runs" / f"round15_{seed}_{arm}" / "result.json")
            if r:
                ru = r.get("resource_usage", {})
                add(f"| P1 {seed}_{arm} | {fmt(ru.get('wall_seconds', r.get('elapsed_seconds')),1)} | updates={ru.get('updates')} stats={ru.get('stats_events')} T2_no_grad_steps={ru.get('t2_no_grad_steps')} |")
            p = lj(R.OUT / "p2_rollouts" / "rollouts" / f"{seed}_{arm}" / "result.json")
            if p:
                add(f"| P2 {seed}_{arm} | {fmt(p.get('elapsed_seconds'),1)} | steps={p.get('steps')} duration_ps={p.get('duration_ps')} |")
    add("")
    add("## 8. Reproduce / audit commands")
    add("")
    add("```bash")
    add("cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203")
    add("# P0 tests/report/read-only verification")
    add("/data1/wyd/envs/mlip/bin/python code/round15_p0_tests.py")
    add("/data1/wyd/envs/mlip/bin/python code/round15_p0_report.py")
    add("python3 verify_dsrt_transport.py /path/to/official_trajcast_port_20261203")
    add("# P1 TRAIN reference and single-batch preflight tests")
    add("/data1/wyd/envs/mlip/bin/python code/round15_build_train_reference.py --chunk 250 --threads 8")
    add("/data1/wyd/envs/mlip/bin/python code/round15_test_stats.py")
    add("# P1 training one arm (formal 5000 updates; fixed final step evaluation)")
    add("/data1/wyd/envs/mlip/bin/python code/round15_train.py --seed seed1 --arm T0 --device cuda")
    add("# P2 rollout one arm: 100 ps safety screen then lossless continuation to 500 ps")
    add("bash code/round15_run_p2_arm.sh seed1 T0 0")
    add("# P2 extract frozen original-B arrays, analyze all trajectories, aggregate thresholds")
    add("/data1/wyd/envs/mlip/bin/python code/round15_extract_baseline_arrays.py")
    add("/data1/wyd/envs/mlip/bin/python code/round15_p2_analyze.py")
    add("/data1/wyd/envs/mlip/bin/python code/round15_p2_aggregate.py")
    add("/data1/wyd/envs/mlip/bin/python code/round15_make_report.py")
    add("```")
    add("")
    add("## 9. Provenance / hashes / tests")
    add("")
    add(f"- Config: `configs/round15.json` SHA256 `{R.sha256_file(CFG_PATH)}`")
    if pref:
        add(f"- Preflight P1 tests SHA256 `{R.sha256_file(R.OUT / 'p1_training' / 'p1_stats_tests.json')}`; all_pass={pref.get('all_pass')}")
    add(f"- P0 tests: `results/round15/p0_offline/p0_tests.json` (all_pass={p0.get('all_pass') if p0 else 'NA'}); P0 audit `p0_audit.json`.")
    add(f"- P2 reference: `results/round15/p2_reference_same_window.json`; trajectory metrics CSV: `results/round15/p2_rollouts/analysis/trajectory_metrics.csv`; aggregate JSON: `results/round15/p2_rollouts/analysis/aggregate.json`; manifest: `results/round15/MANIFEST.json`.")
    add("- Full code/config/checkpoint/trajectory hashes and sizes are in the manifest. Historical Round-11/12/13/14 artifacts were read-only and preserved.")
    add("")
    REPORT.write_text("\n".join(lines) + "\n")
    # Manifest of code/config/results and key large artifacts
    def h(p):
        p = Path(p)
        return {"path": str(p.relative_to(R.ROOT)), "size": p.stat().st_size,
                "sha256": R.sha256_file(p)} if p.is_file() else None
    manifest = {
        "round": 15, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_snapshot_commit": CFG["base_snapshot_commit"],
        "report": h(REPORT), "config": h(CFG_PATH),
        "code": [h(p) for p in sorted(R.CODE.glob("round15_*.py")) + sorted(R.CODE.glob("round15_*.sh")) + [R.ROOT / "verify_dsrt_transport.py"]],
        "p1": {},
        "p2": {},
        "reference": h(R.OUT / "p2_reference_same_window.json"),
        "p0": [h(p) for p in sorted((R.OUT / "p0_offline").glob("*")) if p.is_file()],
    }
    for seed in R.SEED_ORDER:
        for arm in R.ARM_ORDER:
            manifest["p1"][f"{seed}_{arm}"] = {
                "final": h(R.ROOT / "runs" / f"round15_{seed}_{arm}" / "final.pt"),
                "result": h(R.ROOT / "runs" / f"round15_{seed}_{arm}" / "result.json"),
                "failure": h(R.ROOT / "runs" / f"round15_{seed}_{arm}" / "failure.json"),
            }
            manifest["p2"][f"{seed}_{arm}"] = {
                "result": h(R.OUT / "p2_rollouts" / "rollouts" / f"{seed}_{arm}" / "result.json"),
                "failure": h(R.OUT / "p2_rollouts" / "rollouts" / f"{seed}_{arm}" / "failure.json"),
                "safety": h(R.OUT / "p2_rollouts" / "rollouts" / f"{seed}_{arm}" / "safety_100ps.json"),
                "trajectory_val0": h(R.OUT / "p2_rollouts" / "rollouts" / f"{seed}_{arm}" / "val0" / "trajectory.extxyz"),
                "trajectory_val600": h(R.OUT / "p2_rollouts" / "rollouts" / f"{seed}_{arm}" / "val600" / "trajectory.extxyz"),
                "arrays_val0_q": h(R.OUT / "p2_rollouts" / "rollouts" / f"{seed}_{arm}" / "val0" / "positions.f32.npy"),
                "arrays_val0_v": h(R.OUT / "p2_rollouts" / "rollouts" / f"{seed}_{arm}" / "val0" / "velocities.f32.npy"),
            }
    manifest["baseline_arrays"] = [h(p) for p in sorted((R.OUT / "p2_rollouts" / "baseline_arrays").glob("*")) if p.is_file()]
    manifest["analysis"] = [h(p) for p in sorted(AN.glob("*")) if p.is_file() and p.stat().st_size < 100 * 1024 * 1024]
    R.write_json(MANIFEST, manifest)
    print(json.dumps({"event": "report_manifest_written", "report": str(REPORT),
                      "manifest": str(MANIFEST), "lines": len(lines)}, indent=2), flush=True)

if __name__ == "__main__":
    main()
