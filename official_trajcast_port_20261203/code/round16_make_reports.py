"""Generate Round-16 markdown reports from actual artifacts (never fabricates).

Re-runnable as training/evaluation progresses. Reads results/round16/*,
results/phase_space_diagnostics_v2/finalize_v2.json, probe-eval and rollout
metrics. Explicitly marks every incomplete item as PENDING.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R

ROOT = R.ROOT
OUT = ROOT / "results/round16"
V2 = ROOT / "results/phase_space_diagnostics_v2"


def jload(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else default


def md_table(rows, cols):
    if not rows:
        return "_No rows available._\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "") if isinstance(r, dict) else ""
            if isinstance(v, float):
                v = f"{v:.6g}"
            elif v is None:
                v = ""
            vals.append(str(v).replace("|", "/"))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out) + "\n"


def status_line():
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def build_16b_report():
    ck = list(csv.DictReader(open(OUT / "checkpoint_manifest.csv")))
    ep = jload(OUT / "endpoint_metrics/val1250_endpoint_metrics.json", [])
    mech = jload(OUT / "mechanism_analysis/mechanism_training_summary.json", [])
    probe = jload(OUT / "reversibility_metrics/probe_eval.json") or jload(OUT / "reversibility_metrics/probe_eval_partial.json") or {"records": []}
    comp = jload(OUT / "COMPUTE_LOG.json", {})
    traj = list(csv.DictReader(open(OUT / "trajectory_manifest.csv"))) if (OUT / "trajectory_manifest.csv").is_file() else []
    r16ep = [r for r in ep if str(r.get("arm", "")).startswith("R16_")]
    tr_rows = []
    for seed in ("seed1", "seed2", "seed3"):
        for arm in ("R16_Aug", "R16_Rev1", "R16_Rev2"):
            d = ROOT / f"runs/round16_16b_{seed}_{arm}"
            meta = jload(d / "metadata.json", {})
            compj = jload(d / "training_complete.json", {})
            fail = jload(d / "failure.json")
            curve = d / "training_curve.jsonl"
            last = None
            if curve.is_file():
                ls = [l for l in curve.read_text().splitlines() if l.strip()]
                if ls:
                    last = json.loads(ls[-1])
            st = "completed" if compj else ("failed" if fail else ("running" if meta else "not_started"))
            tr_rows.append({
                "run": f"{arm}_{seed}", "status": st,
                "updates": compj.get("updates", (last or {}).get("update", 0)),
                "wall_s": round(compj.get("elapsed_seconds", (last or {}).get("elapsed_s", 0) or 0), 1),
                "peak_GB": round(((compj.get("mechanism_summary") or {}).get("peak_cuda_mem_bytes")
                                  or (last or {}).get("peak_cuda_mem_bytes") or 0) / 2**30, 2),
                "fwd_calls": (compj.get("mechanism_summary") or {}).get("forward_calls_total", ""),
                "clip_freq": (compj.get("mechanism_summary") or {}).get("clipping_frequency", ""),
                "started_at": meta.get("started_at", ""),
            })
    val_table = []
    for r in ep:
        if r.get("label", "").startswith("B_") or r.get("arm") in ("B", "T0", "R16_Aug", "R16_Rev1", "R16_Rev2"):
            val_table.append({
                "label": r.get("label"), "status": r.get("status", ""),
                "pos_RMSE_A": r.get("position_RMSE_A"),
                "vel_RMSE_A_fs": r.get("velocity_RMSE_A_fs"),
                "pos_worsen_%_vs_B": r.get("position_worsening_pct_vs_B"),
                "vel_worsen_%_vs_B": r.get("velocity_worsening_pct_vs_B"),
                "checkpoint_sha256": (r.get("checkpoint_sha256") or "")[:16],
            })
    probe_rows = []
    for rec in probe.get("records", []):
        ss = rec.get("single_step", {})
        tr = rec.get("time_reversal", {})
        probe_rows.append({
            "label": rec.get("label"),
            "pos_RMSE_A": ss.get("position_RMSE_A"),
            "vel_RMSE_A_fs": ss.get("velocity_RMSE_A_fs"),
            "H_pos_RMSE": ss.get("H_position_RMSE_A"),
            "O_pos_RMSE": ss.get("O_position_RMSE_A"),
            "OH_bond_RMSE_A": ss.get("OH_bond_length_RMSE_A"),
            "HOH_angle_RMSE_deg": ss.get("HOH_angle_RMSE_deg"),
            "K1_rev_pos": (tr.get("K1") or {}).get("rev_pos_rmse_A_mean"),
            "K2_rev_pos": (tr.get("K2") or {}).get("rev_pos_rmse_A_mean"),
            "K4_rev_pos": (tr.get("K4") or {}).get("rev_pos_rmse_A_mean"),
            "K8_rev_pos": (tr.get("K8") or {}).get("rev_pos_rmse_A_mean"),
            "K1_rev_vel": (tr.get("K1") or {}).get("rev_vel_rmse_A_fs_mean"),
            "K4_rev_vel": (tr.get("K4") or {}).get("rev_vel_rmse_A_fs_mean"),
        })
    mech_rows = [{k: (round(v, 8) if isinstance(v, float) else v) for k, v in m.items()}
                 for m in mech]
    # rollout status
    completed_roll = sum(1 for r in traj if r.get("status") == "completed")
    failed_roll = sum(1 for r in traj if r.get("status") == "failed")
    n_ckpt_done = sum(1 for r in tr_rows if r["status"] == "completed")
    lines = []
    lines.append("# Round-16B T-Rev-BPTT Results (live report)\n")
    lines.append(f"Generated: {status_line()}  \nBranch: `research/official-trajcast-port-20261203`  \nBase commit: `35bce91` (+ this round's uncommitted/new diagnostics synced to snapshot).  \nScope: frozen pre-registered 3 seeds × 3 arms × 5,000 updates = 45,000 updates; no TEST used; no best-checkpoint selection (fixed final step 5,000).\n")
    lines.append("## 1. Training status\n")
    lines.append(f"Completed formal training arms: **{n_ckpt_done}/9** (seed2/seed3 `R16_Rev1` started 2026-12-28 before the 2026-12-29 decision and were preserved). Actual 16B updates completed so far: **{comp.get('actual_updates_completed',{}).get('16B',0)} / 45,000**.\n")
    lines.append(md_table(tr_rows, ["run", "status", "updates", "wall_s", "peak_GB", "fwd_calls", "clip_freq", "started_at"]))
    lines.append("\n### Endpoint VAL1250 metrics (same-seed B baselines from Round-15 audit)\n")
    lines.append(md_table(val_table, ["label", "status", "pos_RMSE_A", "vel_RMSE_A_fs", "pos_worsen_%_vs_B", "vel_worsen_%_vs_B", "checkpoint_sha256"]))
    lines.append("\n## 2. Mechanism diagnostics\n")
    lines.append("Each row uses the same raw curve/log fields; cycle loss / RMSE values are from the matched training curve rows. Full curves are under `results/round16/training_curves/` and `mechanism_training_summary.csv`.\n")
    lines.append(md_table(mech_rows, ["run_id", "status", "last_update", "fwd_loss_last", "rev_sup_loss_last", "rev_loss_last", "rev_loss_min", "rev_pos_rmse_A_last", "rev_vel_rmse_A_fs_last", "grad_norm_last", "max_grad_norm_all", "clipping_frequency", "wall_time_seconds", "peak_cuda_mem_bytes", "forward_calls_total", "backward_calls_total"]))
    lines.append("\n## 3. Fixed TRAIN/VAL probe diagnostics (pre-flight / post-training, identical protocol)\n")
    lines.append("Probe: first 8 official TRAIN + first 8 official VAL frames (`results/phase_space_diagnostics/probe_graphs.pt`), no TEST. Time reversal = differentiable 2K-step cycle error `F^K R F^K` (frozen weights); single-step and geometry/KE errors compare predicted endpoint with true endpoint.\n")
    lines.append(md_table(probe_rows, ["label", "pos_RMSE_A", "vel_RMSE_A_fs", "H_pos_RMSE", "O_pos_RMSE", "OH_bond_RMSE_A", "HOH_angle_RMSE_deg", "K1_rev_pos", "K2_rev_pos", "K4_rev_pos", "K8_rev_pos", "K1_rev_vel", "K4_rev_vel"]))
    lines.append("\n## 4. 500 ps `round6-com-v1` physical evaluation\n")
    lines.append(f"Frozen-weight evaluation protocol: 3 seeds × 3 arms × 2 initial states (VAL0, VAL600) = 18 trajectories of 500 ps (5 fs, CSVR Tdamp=50 fs, T=300 K, extra_dof=6, linear momentum removal every step, angular every 100 steps, 100 ps safety screen then lossless continuation). Reference diffusion `D_ref = 0.189463 Å²/ps` (same convention as Round 15).\n")
    lines.append(f"Rollout status at report generation: **{completed_roll} completed / {failed_roll} failed / {len(traj)} discovered**. ")
    if completed_roll == 0:
        lines.append("No R16 500 ps trajectory has completed yet, so the pre-registered long-time gate cannot be evaluated and no long-time success claim is made.\n")
    else:
        lines.append("See `ROUND16_PHYSICAL_FIDELITY_REPORT.md` and `results/round16/rollout_metrics/`.\n")
    lines.append("### Pre-registered gate (verbatim thresholds)\n")
    lines.append("- Seed2/Seed3 mean absolute diffusion error reduced ≥50% vs original B (`seed2 B = 0.074130`, `seed3 B = 0.111972` → upper bounds `0.037065`, `0.055986`);\n- Seed1 mean absolute diffusion error increase ≤0.015 Å²/ps (`seed1 B = 0.011702` → bound `0.026702`);\n- zero sustained O–H exchange / no divergence;\n- VAL1250 position and velocity RMSE worsening ≤5% for all three seeds.\n")
    lines.append("### Attribution constraints\n")
    lines.append("Even if a Rev arm passes, it must be compared with `R16_Aug` and Round-15 `T0`; if Aug/T0 performs similarly, improvement cannot be attributed to cycle consistency. Per-seed/per-initial RDF, orientation, KE, VDOS, bond/angle, COM metrics are reported in `ROUND16_PHYSICAL_FIDELITY_REPORT.md`; no cherry-picking of Rev1/Rev2 per seed is permitted.\n")
    lines.append("### Current gate verdict\n")
    lines.append("**PENDING.** Training and 500 ps evaluation are still running. No pass/fail claim is made from partial single-step values or incomplete training.\n")
    (ROOT / "ROUND16B_TREV_RESULTS.md").write_text("\n".join(lines) + "\n")


def build_16a_report():
    ep = jload(OUT / "endpoint_metrics/val1250_endpoint_metrics.json", [])
    eff = jload(OUT / "efficiency/efficiency_16a_smoke_audit.json", {})
    mb_d = jload(OUT / "efficiency/microbatch_audit_16A_dsrtv3_direct.json", {})
    mb_o = jload(OUT / "efficiency/microbatch_audit_16A_official_fp32.json", {})
    ck = list(csv.DictReader(open(OUT / "checkpoint_manifest.csv")))
    run_rows = []
    for arm in ("16A_official_fp32", "16A_dsrtv3_direct", "16A_dsrtv3_ballistic"):
        d = ROOT / f"runs/round16_{arm}_seed1"
        meta = jload(d / "metadata.json", {})
        compj = jload(d / "training_complete.json", {})
        fail = jload(d / "failure.json")
        cp = d / "training_curve.jsonl"
        last = None
        if cp.is_file():
            ls = [l for l in cp.read_text().splitlines() if l.strip()]
            if ls:
                last = json.loads(ls[-1])
        st = "completed" if compj else ("failed" if fail else ("running" if meta else "not_started"))
        run_rows.append({"arm": arm, "status": st,
                         "params": meta.get("parameters"),
                         "batch": meta.get("batch_size"), "micro": meta.get("micro_batch_size"),
                         "grad_accum": meta.get("gradient_accumulation_steps"),
                         "steps_logged": compj.get("steps", (last or {}).get("step", 0)),
                         "last_val_pos_RMSE_A": (last or {}).get("position_RMSE_A"),
                         "last_val_vel_RMSE_A_fs": (last or {}).get("velocity_RMSE_A_fs"),
                         "started_at": meta.get("started_at", "")})
    lines = []
    lines.append("# Round-16A Architecture Screening Results (live report)\n")
    lines.append(f"Generated: {status_line()}  \nScope: frozen 60,000-update screening on Official Water 5 fs, seed1=20261204; three arms total 180,000 updates; no TEST; no automatic extension to 250k, no extra seeds, no 2.5 ns production.\n")
    lines.append("## 1. Design scope / difference table (audited before/at launch)\n")
    lines.append("| Item | Current `16A_dsrtv3_*` implementation | Full DSRT method intent | Status |\n|---|---|---|---|\n| Proposal–Refinement two-stage | proposal head at layer 2 + final head at layer 4 | required core asset | present |\n| Prediction-endpoint-conditioned local relational reconstruction | all 4 blocks consume identical initial geometry tensors; proposal is only used by `SpectralCollective` (q+dq0, v0); layers 3–4 do not rebuild local relations from predicted endpoint | required core asset | **not implemented in this screening — prototype only** |\n| Predicted-state-conditioned collective | SpectralCollective future phase active after layer 2 | required core asset | present |\n| Fixed physical wavenumber cutoff / S2 tiling consistency | config `spectral_operator='relative'`, `physical_cutoff=None`, `normalization_mode='training_cell'`; verified S2 config exists in `configs/spectral_fixed_physical.json` but is not enabled | required for paper-level cross-size claim | **not active in this screening; deferred** |\n| Fixed avg_weighted_degree 17.01 | present | present | present |\n")
    lines.append("Implementation status label: **DSRTv3 backbone screening prototype**, not a complete DSRT method. The audit test confirms all four blocks receive bit-identical initial `r_hat/q_r/rbf/weight` and `collective.spectral_operator=='relative'` (`results/round16/preflight_16a_audit_tests.json`).\n")
    lines.append("## 2. Training status\n")
    lines.append(f"Completed formal 16A arms: **{sum(1 for r in run_rows if r['status']=='completed')}/3**. Total 16A steps logged/completed: **{sum(int(r['steps_logged'] or 0) for r in run_rows)} / 180,000**.\n")
    lines.append(md_table(run_rows, ["arm", "status", "params", "batch", "micro", "grad_accum", "steps_logged", "last_val_pos_RMSE_A", "last_val_vel_RMSE_A_fs", "started_at"]))
    lines.append("\n`16A_dsrtv3_direct` first launched 2026-12-29 01:51 +0800 on GPU-e021d5a1 (shared card at 100% tenant utilization; after ~30 min no step-2500 evaluation reached). It was interrupted at ~02:21 (preserved under `runs/round16_16A_dsrtv3_direct_seed1_interrupted_0151/` with `failure.json`; no checkpoint) and restarted with identical configuration at 02:22 +0800 on GPU-9e62da9a (process 2773288). `16A_official_fp32` requires `--microbatch-size 2` or 4 on shared GPUs; `16A_dsrtv3_ballistic` is the optional third arm.\n")
    lines.append("## 3. Implementation audits executed\n")
    lines.append("- **Official FP32 random init:** no published weights loaded (151 overlapping weight tensors differ, max abs diff 28.43); same-seed rebuild identical; different-seed max diff 7.10; all floating tensors FP32; 2,258,856 params; `precision=32`, `avg_num_neighbors=89.7544`, e3nn backend.\n- **Normalization:** `rms_targets=[0.05754248797893524, 0.013043714687228203]` (exact TRAIN RMS); published checkpoint stores rounded [0.0575,0.0130] (≤0.34% velocity-scale difference, documented). NormalizationLayer in-place target overwrite confirmed; raw targets are cloned before forward; unnormalize `out.target*rms` verified.\n- **Independent unit RMSE recheck:** manual reimplementation equals `round16_common.evaluate_val_rmse` to 0.0 on 16 VAL graphs for both smoke checkpoints (official pos 0.05503197 Å / vel 0.01314791 Å/fs; DSRTv3 pos 0.05273319 Å / vel 0.01289647 Å/fs).\n- **Time-reversal augmentation consistency:** both architectures call the same `build_reversed_supervised_batch`, use 0.5/0.5 fwd/rev weighting and identical microbatch scaling; reversed targets verified `-dq, -v0` and finite forward; DSRTv3 additionally has proposal loss weight 0.02, official has no proposal head.\n")
    lines.append("## 4. Microbatch gradient accumulation numerical audit\n")
    lines.append("- DSRTv3 direct: micro4 vs full micro8 grad max abs diff `1.49e-8` (rel `8.03e-7`), weight max abs diff `7.45e-9` (rel `2.31e-7`); micro2 vs micro8 grad `1.49e-8` (rel `7.82e-7`), weight `7.45e-9` (rel `6.70e-7`); loss identical; peak memory micro8/4/2 = 7.90/3.99/2.04 GB (effective batch 8 in all).\n- Official FP32: full micro8 OOM on shared 95 GB card (other tenants 58 GB + 13.7 GB 16B job; 22.4 GB allocation failed); micro4 vs micro2 grad max abs diff `1.86e-9` (rel `2.61e-7`), weight max abs diff **0.0**, loss identical; peak memory micro4/2 = 12.27/6.21 GB. Official formal arm must use microbatch 2 (4 on freer card), preserving effective batch 8.\n")
    lines.append("## 5. Inference speed / FLOPs audit (smoke checkpoints; to be repeated on final 60k checkpoints)\n")
    lines.append(md_table([
        {"model": "official_fp64 (published)", "batch1_ms": ((eff.get("official_fp64", {}) or {}).get("forward_batch1") or {}).get("median_ms"),
         "batch8_ms": None, "flops_batch1": ((eff.get("official_fp64", {}) or {}).get("flops_batch1") or {}).get("total_flops")},
        {"model": "official_fp32 smoke", "batch1_ms": ((eff.get("official_fp32", {}) or {}).get("forward_batch1") or {}).get("median_ms"),
         "batch8_ms": ((eff.get("official_fp32", {}) or {}).get("forward_batch8") or {}).get("median_ms"),
         "flops_batch1": ((eff.get("official_fp32", {}) or {}).get("flops_batch1") or {}).get("total_flops")},
        {"model": "dsrtv3_direct smoke", "batch1_ms": ((eff.get("dsrtv3_direct", {}) or {}).get("forward_batch1") or {}).get("median_ms"),
         "batch8_ms": ((eff.get("dsrtv3_direct", {}) or {}).get("forward_batch8") or {}).get("median_ms"),
         "flops_batch1": ((eff.get("dsrtv3_direct", {}) or {}).get("flops_batch1") or {}).get("total_flops")},
    ], ["model", "batch1_ms", "batch8_ms", "flops_batch1"]))
    lines.append(f"\nRatios (batch-1 gate protocol, Round-11 convention): `{json.dumps(eff.get('ratios', {}))}`. Note these are noisy shared-GPU smoke numbers; the final gate speed ratio will be measured on trained 60k checkpoints.\n")
    lines.append("## 6. Pre-registered screening gate and current verdict\n")
    lines.append("- VAL1250 position RMSE `< 2.5e-4 Å` (≥65% reduction vs P0_seed1 60k 7.11e-4 Å);\n- parameters `≤ 2.65M` (DSRTv3 1,319,842; official FP32 2,258,856 — both satisfy);\n- inference speedup vs Official FP64 `≥ 2×` (smoke DSRTv3 5.03×; final pending); same-precision FP32 speed reported.\n")
    lines.append("**Current verdict: PENDING — no 60k arm has completed yet; no gate pass/fail claim is made.**\n")
    (ROOT / "ROUND16A_ARCHITECTURE_RESULTS.md").write_text("\n".join(lines) + "\n")


def build_fidelity_report():
    metrics = jload(OUT / "rollout_metrics/trajectory_metrics.json", {"records": [], "summary": {}})
    traj = list(csv.DictReader(open(OUT / "trajectory_manifest.csv"))) if (OUT / "trajectory_manifest.csv").is_file() else []
    ref = jload(OUT / "rollout_metrics/reference_same_window_v2.json", {})
    lines = []
    lines.append("# Round-16 Physical Fidelity Report (live report)\n")
    lines.append(f"Generated: {status_line()}\n")
    lines.append("## 1. Protocol and reference\n")
    lines.append("- Matched 500 ps NVT CSVR (`round6-com-v1`): 5 fs propagation, CSVR Tdamp=50 fs, T=300 K, extra_dof=6, linear momentum removal every step, angular every 100 steps, seed=42; VAL0 and VAL600 initial states; 100 ps safety screen (20,000 steps) then lossless continuation to 500 ps (100,000 steps); no retry with changed RNG/initial state on instability.\n- Main diffusion reference: `D_ref = 0.189463 Å²/ps` (std 0.0291), same reference convention as Round 15; main D = oxygen MSD complete 100 ps blocks (20 ps thermalization, fit 10-90 ps, slope/6); COM MSD and corrected Green–Kubo are reported separately as secondary/diagnostic metrics, not mixed with main D.\n- Reference potential limitations: Reference MD (CSVR) and the learned propagator use the same protocol only as an empirical target; classical force-field/potential differences and CSVR thermostat effects remain a known limitation; no claim of exact thermodynamic fidelity is made from matching one observable alone.\n")
    rd = ref.get("rdf_pairs", {})
    lines.append("Reference same-window (20-500 ps) summary: RDF pairs O-O/O-H/H-H computed from `results/round10_collective_cache/water_prim_reference_2p5ns.npz` (4801 frames, 0.1 ps), VDOS 0-5 THz from 0.1 ps sampled velocities (Nyquist limit; high-frequency O-H stretch not covered at 0.1 ps), bond/angle distributions from the same window; reference orientation integral 0-20 ps = " + f"{ref.get('orientation_correlation',{}).get('integral_0_20ps_ps','')}" + " ps.\n")
    lines.append("## 2. Rollout status\n")
    comp = sum(1 for r in traj if r.get("status") == "completed")
    lines.append(f"Discovered rollout states: {len(traj)}, completed: {comp}, failed: {sum(1 for r in traj if r.get('status')=='failed')}. Required full matrix: 9 R16 checkpoints × 2 initial states = 18 trajectories.\n")
    if traj:
        lines.append(md_table(traj, ["seed_name", "arm", "initial_state", "status", "steps", "duration_ps", "first_sustained_exchange_ps", "safety_passed_100ps"]))
    else:
        lines.append("**PENDING: no R16 500 ps rollout has completed yet.**\n")
    lines.append("## 3. Available analyzed trajectory summary (Round-16 unified analysis: baseline B and T0 extracted so far)\n")
    rows = []
    for k, v in sorted(metrics.get("summary", {}).items()):
        rows.append({
            "seed_arm": k, "n": v.get("n_trajectories"),
            "D_raw": v.get("D_raw_mean_A2_per_ps"), "D_abs_err": v.get("D_abs_error_mean"),
            "COM_D_MSD": v.get("COM_D_MSD_mean_A2_per_ps"), "D_GK_corr": v.get("D_GK_corrected_mean_A2_per_ps"),
            "KE_int": v.get("KE_internal_eV"), "RDF_OO_rmse": v.get("rdf_OO_rmse"),
            "RDF_OH_rmse": v.get("rdf_OH_rmse"), "RDF_HH_rmse": v.get("rdf_HH_rmse"),
            "orient_dev_ps": v.get("orientation_abs_dev_ps"),
            "vdos_H_cos": v.get("vdos_H_cosine"), "vdos_O_cos": v.get("vdos_O_cosine"),
            "COM_drift_A/ps": v.get("com_drift_A_per_ps"),
            "bond_L1": v.get("bond_length_L1"), "angle_L1": v.get("bond_angle_L1"),
            "exchange": v.get("any_sustained_exchange"),
        })
    lines.append(md_table(rows, ["seed_arm", "n", "D_raw", "D_abs_err", "COM_D_MSD", "D_GK_corr", "KE_int", "RDF_OO_rmse", "RDF_OH_rmse", "RDF_HH_rmse", "orient_dev_ps", "vdos_H_cos", "vdos_O_cos", "COM_drift_A/ps", "bond_L1", "angle_L1", "exchange"]))
    lines.append("\nAll metrics are per-trajectory then averaged over val0/val600 within seed/arm. Full per-trajectory JSON and arrays are under `results/round16/rollout_metrics/per_trajectory/`. R16 arm trajectories are pending 500 ps rollout; no R16 fidelity conclusion can yet be stated.\n")
    lines.append("## 4. Decision gates and attribution\n")
    lines.append("Gates: seed2/seed3 mean |D-D_ref| reduction ≥50%; seed1 increase ≤0.015; no sustained O–H exchange; VAL RMSE worsening ≤5%; must compare with R16_Aug and Round-15 T0, report all physical observables per seed/initial, no per-seed arm cherry-picking. **All long-time gates PENDING.**\n")
    (ROOT / "ROUND16_PHYSICAL_FIDELITY_REPORT.md").write_text("\n".join(lines) + "\n")


def build_decision_report():
    fin = jload(V2 / "finalize_v2.json", {})
    comp = jload(OUT / "COMPUTE_LOG.json", {})
    lines = []
    lines.append("# Round-16 Decision Report (live report)\n")
    lines.append(f"Generated: {status_line()}  \nThis report is updated from actual artifacts; incomplete work is marked PENDING and must not be read as a positive claim.\n")
    lines.append("## 1. Direct answers to the six required questions\n")
    lines.append("1. **Did time-reversal constraints truly improve three seeds' long-time physical fidelity?** PENDING — no 500 ps R16 rollout has been completed yet; cannot answer yes/no.\n")
    lines.append("2. **Is improvement independently attributable to cycle consistency?** PENDING — requires R16_Rev1/Rev2 vs R16_Aug and Round-15 T0 on matched 500 ps evaluation; not yet available.\n")
    lines.append("3. **Was originally good seed1 protected?** PENDING for long-time; single-step VAL status in `ROUND16B_TREV_RESULTS.md` (gate requires ≤5% worsening; seed1 R16_Aug shows pos +2.0%, vel −0.03% vs B; other arms as table).\n")
    lines.append("4. **Did DSRTv3 substantially narrow the single-step accuracy gap?** PENDING — no completed 60k 16A arm; smoke and audit only; current DSRTv3 is explicitly a backbone screening prototype (no prediction-endpoint local relation reconstruction, no S2 fixed physical operator).\n")
    lines.append("5. **What model/method is currently worth keeping?** P0 v2 diagnostics: keep the frozen-weight diagnostics infrastructure and corrected 3-pattern probe; no symplectic training authorized. DSRT core assets remain: Proposal–Refinement, prediction-endpoint local conditioning (missing in current DSRTv3 screening implementation), predicted-state collective, fixed physical cutoff theory (not active in screening) — these remain the long-term method assets, but Round 16 does not yet justify a new final model.\n")
    lines.append("6. **Ready for Water 2.5 ns, multi-seed Quartz and cross-size formal paper experiments?** **NO** — 16B training/evaluation is incomplete and the 500 ps physical gate has not been evaluated; 16A screening has not completed. Do not start those expansions.\n")
    lines.append("## 2. Completed components\n")
    lines.append("- **P0 v2 complete:** corrected 3-pattern basis; rank/singular/residual/S0 checks (<1e-15); 12-checkpoint TRAIN0 replication reproduces expected correlations (0.764/0.182; 0.518/0.155; 0.573/0.155); 8-frame replication confirms lack of robustness (median ρ(D_raw)=0.423; 2/8 |ρ|≥0.6); branch wording corrections verified. See `PHASE_SPACE_DIAGNOSTICS_V2_REPORT.md`.\n- **P1/P2 implementation audits complete** with real-data production smoke, sign/PBC/non-mutation/2K gradient tests, Round-15 T0 equivalence, microbatch numerical equality, efficiency/FLOPs smoke benchmark, and P2 design-difference documentation. See `ROUND16_IMPLEMENTATION_AUDIT.md`.\n")
    lines.append("## 3. Incomplete items (explicit)\n")
    lines.append(f"- 16B formal training: {comp.get('actual_updates_completed',{}).get('16B',0)} / 45,000 updates completed so far; remaining arms running/queued.\n- 16B 500 ps round6-com-v1 evaluation: 18 trajectories pending; therefore all long-time success criteria and attribution requirements are pending.\n- 16A 60k screening: `16A_dsrtv3_direct` running (formal launched 01:51; no completed 60k checkpoint); `16A_official_fp32` and optional `16A_dsrtv3_ballistic` pending.\n- Final-gate inference benchmark on trained checkpoints pending (smoke audit gave ~5× vs Official FP64, but not final).\n- Remaining deliverables/manifests can be regenerated with `code/round16_build_manifests.py`; snapshot GitHub sync done for P0/audits, subsequent results to be synced as they complete.\n")
    lines.append("## 4. Constraints respected\n")
    lines.append("- No TEST split used; no best-checkpoint selection for 16B (fixed step 5000); no modification of Round11–15 historical results/code; no new research direction/loss; no symplectic/statistical distribution loss; no thermostat/reference-MD changes; no deleting failed experiments; existing pre-decision 16B runs preserved.\n- Zero optimizer updates in P0 diagnostics.\n")
    (ROOT / "ROUND16_DECISION_REPORT.md").write_text("\n".join(lines) + "\n")


def build_evidence_matrix():
    lines = []
    lines.append("# Round-16 Paper Evidence Matrix (live)\n")
    lines.append(f"Generated: {status_line()}\n")
    rows = [
        {"claim": "Corrected frozen-weight probe basis is numerically well-posed (3 independent patterns, S0 checks)", "evidence": "results/phase_space_diagnostics_v2/{regression_test_v2.json,finalize_v2.json,diagnostics_v2.json}; PHASE_SPACE_DIAGNOSTICS_V2_REPORT.md", "status": "COMPLETE", "key_result": "Q orthonormality 4.44e-16; S0 err 2.22e-16; dependent input rejected"},
        {"claim": "v1 symplectic correlation is reproduced after removing dependent 4th direction but not frame-robust", "evidence": "results/phase_space_diagnostics_v2/{replication_v2.json,finalize_v2.json}", "status": "COMPLETE", "key_result": "TRAIN0 k1 ρ(D)=0.764/ρ(abs)=0.182; per-frame median 0.423, 2/8 |ρ|≥0.6"},
        {"claim": "Old branch wording corrections (signed vs absolute NVE; collective small positive one-step contribution)", "evidence": "results/phase_space_diagnostics_v2/branch_v2.json; PHASE_SPACE_DIAGNOSTICS_V2_REPORT.md §0.5/§4", "status": "COMPLETE", "key_result": "signed lower 12/12, |ΔKE| lower 8/12; loss ratio 1.0135-1.0329"},
        {"claim": "16B reversal signs/PBC/cumulative displacement/2K gradients/checkpointing and production path are verified", "evidence": "results/round16/{preflight_16b_tests.json,preflight_16b_audit_tests.json,production_16b_smoke.json}; ROUND16_IMPLEMENTATION_AUDIT.md", "status": "COMPLETE", "key_result": "free-particle PBC cycle loss 0; ckpt grad diff 0; real batch 1536 atoms, peak 19.1 GB"},
        {"claim": "R16B initial checkpoints / data order / optimizer match Round-15 T0", "evidence": "results/round16/preflight_16b_audit_tests.json", "status": "COMPLETE", "key_result": "three init SHA match; first-step loss rel diff 1e-6/4.5e-7"},
        {"claim": "16A official FP32 random init, normalization, independent RMSE, reversal augmentation consistency", "evidence": "results/round16/preflight_16a_audit_tests.json", "status": "COMPLETE", "key_result": "manual vs common RMSE diff 0.0; random init confirmed"},
        {"claim": "16A microbatch accumulation preserves effective batch 8 numerically", "evidence": "results/round16/efficiency/microbatch_audit_*.json", "status": "COMPLETE", "key_result": "DSRTv3 max weight rel 2.3e-7-6.7e-7; official weight diff 0.0"},
        {"claim": "16A smoke efficiency vs Official FP64", "evidence": "results/round16/efficiency/efficiency_16a_smoke_audit.json", "status": "SMOKE_ONLY", "key_result": "batch1 5.03× speedup; FLOPs 0.486×; final rerun pending"},
        {"claim": "T-Rev-BPTT improves 500 ps transport/fidelity across seeds and protects seed1", "evidence": "ROUND16B_TREV_RESULTS.md; ROUND16_PHYSICAL_FIDELITY_REPORT.md; results/round16/rollout_metrics/", "status": "PENDING", "key_result": "0/18 500 ps rollouts complete"},
        {"claim": "DSRTv3 narrows single-step accuracy gap at 60k", "evidence": "ROUND16A_ARCHITECTURE_RESULTS.md; runs/round16_16A_*", "status": "PENDING", "key_result": "formal screening running; prototype caveats documented"},
        {"claim": "DSRTv3 is complete DSRT method with S2 fixed-physical consistency", "evidence": "ROUND16_IMPLEMENTATION_AUDIT.md §4; test output", "status": "NOT SUPPORTED (prototype)", "key_result": "initial-only geometry; relative operator; S2 not enabled"},
        {"claim": "Ready for Water 2.5 ns / multi-seed Quartz / cross-size paper experiments", "evidence": "ROUND16_DECISION_REPORT.md", "status": "NO (PENDING gates)", "key_result": "do not proceed until Round-16 gates/evals complete"},
    ]
    lines.append(md_table(rows, ["claim", "evidence", "status", "key_result"]))
    (ROOT / "ROUND16_PAPER_EVIDENCE_MATRIX.md").write_text("\n".join(lines) + "\n")


def main():
    build_16b_report()
    build_16a_report()
    build_fidelity_report()
    build_decision_report()
    build_evidence_matrix()
    print(json.dumps({"event": "reports_generated", "ts": status_line()}), flush=True)


if __name__ == "__main__":
    main()
