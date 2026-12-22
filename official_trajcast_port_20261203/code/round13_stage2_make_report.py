"""Generate ROUND13_STAGE2_REPORT.md from aggregated Stage-2 outputs."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S2 = ROOT / "results/round13_stage2"
S1 = ROOT / "results/round13"


def rows(name):
    p = S2 / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def jload(p):
    return json.loads(Path(p).read_text())


def f(x):
    return float(x)


def sci(x, n=4):
    return f"{float(x):.{n}e}"


def pct(x):
    return f"{float(x):+.2f}%"

def sf(x, fmt=".4f"):
    try:
        if x is None or x == "":
            return "—"
        return format(float(x), fmt)
    except Exception:
        return "—"


def main():
    ep = rows("node_endpoint_summary.csv")
    sig = rows("p3_vs_p0_significance_summary.csv")
    sigs = rows("p3_vs_p0_significance_by_seed.csv")
    tail = rows("tail_3point_summary.csv")
    coll = rows("node_collective_summary.csv")
    cgap = rows("node_collective_seed_gap.csv")
    short = rows("short_rollout_model_summary.csv")
    sgap = rows("short_rollout_seed_gap.csv")
    nvt = rows("nvt100ps_summary.csv")
    ngap = rows("nvt100ps_seed_gap.csv")
    curves = rows("full_training_curves_0_100k.csv")
    runs = rows("run_summary.csv")
    pre = jload(S2 / "preflight_resume_audit.json")
    audit = jload(S2 / "post_training_audit.json")
    official = jload(S1 / "official_reference.json")
    anomalies = rows("anomaly_register.csv")
    lines = ["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"]
    nodes = ["40k", "60k", "80k", "100k", "best"]

    L = []
    L.append("# ROUND13_STAGE2_REPORT")
    L.append("")
    L.append("Round 13 Stage 2 — P0 vs P3 lossless continuation 25k→100k and 100 ps matched dynamics validation. Execution date 2026-12-22/23 CST; branch `research/official-trajcast-port-20261203`; starting commit `c63f2fb940c968d66da32ab85e02632272d4f483`.")
    L.append("")
    L.append("## 0. Scope, preflight gate, and strict preservation")
    L.append("")
    L.append("- **Only P0 and P3 × seed1/seed2 continued.** P1/P2 lines were paused and untouched. No architecture, loss, parameterization, precision, optimizer, batch size or data changes; no angular/SH modules or new losses. Exactly 4 × 75,000 = **300,000 added optimizer steps** (25,000→100,000 each) under the original 100,000-step warmup-cosine schedule ending at LR `1e-5`.")
    L.append("- **Stage-1 protection:** Stage-1 `stage1_final.pt`, `epoch_0020.pt`, Stage-1 `best.pt`, reports/results/configs were read-only and verified unchanged by post-training audit (`protected_stage1_hashes`). Stage-2 checkpoints are isolated in `runs/round13_stage2_<line>/`; new outputs in `results/round13_stage2/`.")
    L.append("- **0-step preflight (`results/round13_stage2/preflight_resume_audit.json`):**")
    L.append("")
    L.append("| Line | Stage1_final SHA match LARGE_ARTIFACTS | α / β | optimizer_steps | scheduler.last_epoch | total scheduler | LR loaded | LR reported 12dp | PASS |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for ln in lines:
        x = pre["lines"][ln]
        L.append(f"| {ln} | {x['sha_matches_large_artifacts']} | {x['alpha']:.12g} / {x['beta']:.12g} | {x['optimizer_steps']} | {x['scheduler_last_epoch']} | {x['scheduler_total_steps']} | {x['lr_loaded']:.15f} | {x['lr_rounded_12dp']:.12f} | {x['sha_matches_large_artifacts'] and x['lr_matches_exact'] and x['lr_rounded_matches_reported'] and x['model_restore_strict']} |")
    L.append("")
    L.append(f"- Preflight overall PASS=`{pre['pass']}` errors={len(pre['errors'])}; exact LR at 25,000 = `{pre['expected']['lr_at_25000_exact']:.16f}` = reported `0.000263534058` (12 dp); P3 frozen α=`{pre['expected']['alpha_P3']:.15f}`, β=`{pre['expected']['beta_P3']:.15f}`; s_q=`{pre['expected']['s_q']}`, s_v=`{pre['expected']['s_v']}`, mass scales `{pre['expected']['mass_weighted_rms_targets']}` identical to Stage 1.")
    L.append("")
    L.append("## 1. Continuation training, full 0–100k curves, and snapshots")
    L.append("")
    L.append("| Line | Variant | Seed | Optimizer steps | Added steps | Best step | Best VAL selection loss | Final VAL pos (Å) | Final VAL vel (Å/fs) | Final LR | Stage2 elapsed (min) |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        L.append(f"| {r['run_id']} | {r['variant']} | {r['seed_name']} | {r['optimizer_steps']} | {r['stage2_added_steps']} | {r['best_step']} | {f(r['best_selection_loss']):.6e} | {sci(r['final_val_pos_RMSE_A'])} | {sci(r['final_val_vel_RMSE_A_fs'])} | {f(r['final_lr_after_stage2']):.1e} | {f(r['stage2_elapsed_seconds'])/60:.1f} |")
    L.append("")
    L.append("- Required fixed snapshots `40k, 60k, 80k, 90k, 95k, 100k` plus `stage2_best.pt` and `stage2_final.pt` exist with full model/optimizer/scheduler/RNG state; post-training audit PASS=`" + str(audit["pass"]) + "`, total added steps=`" + str(audit["total_stage2_added_steps"]) + "`/300000, errors=" + str(len(audit["errors"])) + ".")
    L.append("- Full 0–100k curve = Stage-1 0–25k + Stage-2 25k–100k evaluated every 2,500 steps on VAL1250 (80 rows per line total), with H/O RMSE and gradient stats; no NaN/Inf in any interval.")
    L.append("")
    steps_show = [25000, 40000, 60000, 80000, 90000, 95000, 100000]
    L.append("**Full curve at selected steps (seed mean in 10⁻³; Pos / Vel; H/O in CSV):**")
    L.append("")
    L.append("| Step | P0 pos | P0 vel | P3 pos | P3 vel | P3−P0 pos % | P3−P0 vel % |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|")
    for st in steps_show:
        vals = {}
        for v in ("P0", "P3"):
            xs = [f(r["validation.position_RMSE_A"]) for r in curves if r["variant"] == v and int(r["step"]) == st]
            ys = [f(r["validation.velocity_RMSE_A_fs"]) for r in curves if r["variant"] == v and int(r["step"]) == st]
            vals[v] = (sum(xs)/len(xs), sum(ys)/len(ys))
        p0p, p0v = vals["P0"]; p3p, p3v = vals["P3"]
        L.append(f"| {st} | {p0p*1e3:.3f} | {p0v*1e3:.3f} | {p3p*1e3:.3f} | {p3v*1e3:.3f} | {100*(p0p-p3p)/p0p:+.2f}% | {100*(p0v-p3v)/p0v:+.2f}% |")
    L.append("")

    # Node endpoint table seed-mean P0/P3 and improvement
    L.append("## 2. Node evolution diagnostics (40k, 60k, 80k, 100k, stage2_best)")
    L.append("")
    L.append("Primary RMSE = global sqrt(mean atom-component MSE). Node `stage2_best` uses each line's all-run VAL1250 best step (actual step listed in tables); `100k` uses exact step 100,000.")
    L.append("")
    L.append("**VAL1250 & TEST1000 endpoint metrics, seed mean P0 → P3 (and P3 relative improvement, positive better):**")
    L.append("")
    L.append("| Split | Node | P0 pos | P3 pos | Pos % | P0 vel | P3 vel | Vel % | P0 Hpos | P3 Hpos | Hpos % | P0 Opos | P3 Opos | Opos % |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split in ("val", "test"):
        for nd in nodes:
            vals = {}
            for v in ("P0", "P3"):
                rs = [r for r in ep if r["variant"] == v and r["node"] == nd and r["split"] == split]
                vals[v] = {k: sum(f(r[k]) for r in rs)/len(rs) for k in
                           ("position_RMSE_A", "velocity_RMSE_A_fs", "H_position_RMSE_A", "O_position_RMSE_A")}
            a = vals["P0"]; b = vals["P3"]
            def ip(k): return 100*(a[k]-b[k])/a[k]
            L.append(f"| {split} | {nd} | {sci(a['position_RMSE_A'])} | {sci(b['position_RMSE_A'])} | {ip('position_RMSE_A'):+.2f}% | {sci(a['velocity_RMSE_A_fs'])} | {sci(b['velocity_RMSE_A_fs'])} | {ip('velocity_RMSE_A_fs'):+.2f}% | {sci(a['H_position_RMSE_A'])} | {sci(b['H_position_RMSE_A'])} | {ip('H_position_RMSE_A'):+.2f}% | {sci(a['O_position_RMSE_A'])} | {sci(b['O_position_RMSE_A'])} | {ip('O_position_RMSE_A'):+.2f}% |")
    L.append("")
    L.append("**P3 vs P0 paired-frame bootstrap by seed (2000 resamples; seed-level relative improvement and 95% CI) — 100k and stage2_best:**")
    L.append("")
    L.append("| Node | Split | Metric | Seed1 rel % | Seed1 95% CI | Seed2 rel % | Seed2 95% CI | Both seeds pass ≥2%+CI |")
    L.append("|---|---|---|---:|---|---:|---|---|")
    for node in ("100k", "best"):
        for split in ("val", "test"):
            for m in ("position_RMSE_A", "velocity_RMSE_A_fs", "H_position_RMSE_A", "O_position_RMSE_A"):
                rs = [r for r in sigs if r["node"] == node and r["split"] == split and r["metric"] == m]
                if len(rs) != 2:
                    continue
                r1 = next(r for r in rs if r["seed_name"] == "seed1"); r2 = next(r for r in rs if r["seed_name"] == "seed2")
                ss = next((r for r in sig if r["node"] == node and r["split"] == split and r["metric"] == m), None)
                L.append(f"| {node} | {split} | {m} | {pct(r1['relative_improvement_pct'])} | [{pct(r1['bootstrap_relative_improvement_ci95_low_pct'])}, {pct(r1['bootstrap_relative_improvement_ci95_high_pct'])}] | {pct(r2['relative_improvement_pct'])} | [{pct(r2['bootstrap_relative_improvement_ci95_low_pct'])}, {pct(r2['bootstrap_relative_improvement_ci95_high_pct'])}] | {ss['both_seeds_pass_threshold'] if ss else ''} |")
    L.append("")
    L.append("Full per-node/per-metric bootstrap results are in `p3_vs_p0_significance_by_seed.csv` and `p3_vs_p0_significance_summary.csv`.")
    L.append("")
    L.append("**Annealing-tail robustness (90k/95k/100k VAL1250 three-point mean):**")
    L.append("")
    L.append("| Metric | Seed1 P3 improvement | Seed2 P3 improvement | Seed mean | Both positive |")
    L.append("|---|---:|---:|---:|---|")
    for r in tail:
        L.append(f"| {r['metric']} | {pct(r['seed1_improvement_pct'])} | {pct(r['seed2_improvement_pct'])} | {pct(r['seed_mean_improvement_pct'])} | {r['both_seeds_positive']} |")
    L.append("")

    # Molecular geometry and proposal table
    L.append("### 2.1 Molecular geometry / kinetics and Proposal–Refinement at 100k and stage2_best")
    L.append("")
    geom_keys = [("bond_length_RMSE_A", "O–H bond RMSE Å"), ("angle_RMSE_deg", "H–O–H angle RMSE °"),
                 ("com_displacement_RMSE_A", "COM displacement RMSE Å"),
                 ("orientation_error_deg_mean", "Orientation error °"),
                 ("disp_error_trans_RMS_A", "Disp trans RMS Å"),
                 ("disp_error_rot_RMS_A", "Disp rot RMS Å"),
                 ("disp_error_internal_RMS_A", "Disp internal RMS Å"),
                 ("vel_trans_RMS_A_fs", "Vel trans RMS Å/fs"),
                 ("vel_rot_tangential_RMS_A_fs", "Vel rot tangential RMS Å/fs"),
                 ("vel_internal_RMS_A_fs", "Vel internal RMS Å/fs"),
                 ("KE_internal_MAE_per_molecule_eV", "KE internal MAE/molecule eV"),
                 ("KE_total_MAE_per_molecule_eV", "KE total MAE/molecule eV")]
    L.append("| Node | Metric | P0 seed mean | P3 seed mean | P3 vs P0 |")
    L.append("|---|---|---:|---:|---:|")
    for node in ("100k", "best"):
        for k, lab in geom_keys:
            a = [f(r[k]) for r in ep if r["variant"] == "P0" and r["node"] == node and r["split"] == "val"]
            b = [f(r[k]) for r in ep if r["variant"] == "P3" and r["node"] == node and r["split"] == "val"]
            if not a or not b:
                continue
            am, bm = sum(a)/len(a), sum(b)/len(b)
            L.append(f"| {node} | {lab} | {am:.6g} | {bm:.6g} | {100*(am-bm)/am:+.2f}% |")
    L.append("")
    L.append("**Proposal/refinement (VAL and TEST seed mean, node 100k):**")
    L.append("")
    L.append("| Variant | Split | Prop pos (Å) | Prop vel (Å/fs) | Gain pos | Gain vel | Gain Hpos/Opos | Cos corr pos/vel | Corr/error ratio pos/vel |")
    L.append("|---|---|---:|---:|---:|---:|---|---|---|")
    for v in ("P0", "P3"):
        for split in ("val", "test"):
            rs = [r for r in ep if r["variant"] == v and r["node"] == "100k" and r["split"] == split]
            def m(k): return sum(f(r[k]) for r in rs)/len(rs)
            L.append(f"| {v} | {split} | {sci(m('proposal_position_RMSE_A'))} | {sci(m('proposal_velocity_RMSE_A_fs'))} | {m('refinement_gain_position_fraction'):.4f} | {m('refinement_gain_velocity_fraction'):.4f} | {m('refinement_gain_H_position_fraction'):.4f} / {m('refinement_gain_O_position_fraction'):.4f} | {m('cos_correction_target_minus_proposal_position_global'):.4f} / {m('cos_correction_target_minus_proposal_velocity_global'):.4f} | {m('correction_RMS_over_proposal_error_RMS_position'):.4f} / {m('correction_RMS_over_proposal_error_RMS_velocity'):.4f} |")
    L.append("")

    # Collective table
    L.append("### 2.2 Collective module across nodes (VAL1250; seed values and gap)")
    L.append("")
    L.append("| Variant | Node | Seed1 relS | Seed2 relS | Gap seed1−seed2 | Mean ΔPos with−without collective (Å) | Mean ΔVel with−without (Å/fs) |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    cidx = {(r["variant"], r["node"], r["seed_name"]): r for r in coll}
    for v in ("P0", "P3"):
        for nd in nodes:
            a = cidx.get((v, nd, "seed1")); b = cidx.get((v, nd, "seed2"))
            if not a or not b:
                continue
            L.append(f"| {v} | {nd} | {f(a['collective_scalar_relative_residual_RMS']):.5f} | {f(b['collective_scalar_relative_residual_RMS']):.5f} | {f(a['collective_scalar_relative_residual_RMS'])-f(b['collective_scalar_relative_residual_RMS']):+.5f} | {0.5*(f(a['delta_position_RMSE_with_minus_without_collective_A'])+f(b['delta_position_RMSE_with_minus_without_collective_A'])):+.3e} | {0.5*(f(a['delta_velocity_RMSE_with_minus_without_collective_A_fs'])+f(b['delta_velocity_RMSE_with_minus_without_collective_A_fs'])):+.3e} |")
    L.append("")

    # Short rollouts
    L.append("### 2.3 640 fs NVE short rollouts across nodes (16 fixed VAL configs)")
    L.append("")
    L.append("| Line | Node | Finite 16/16 | Max OH Å | OH>1.3 K events | Nearest-O events | Paired ΔKE_int vs Official mean±SD (eV) | 95% CI | Final T mean K |")
    L.append("|---|---|---|---:|---:|---:|---|---|---:|")
    for line in lines:
        for nd in nodes:
            r = next((x for x in short if x["run_id"] == line and x["node"] == nd), None)
            if not r:
                continue
            L.append(f"| {line} | {nd} | {r['all_finite_configs']} | {f(r['max_original_OH_A']):.4f} | {r['total_K_points_with_original_OH_gt1p3']} | {r['total_nearest_O_changed_events']} | {f(r['paired_internal_KE_drift_vs_official_mean_eV']):+.4f} ± {f(r['paired_internal_KE_drift_vs_official_std_eV']):.4f} | [{f(r['paired_internal_KE_drift_bootstrap95_low_eV']):+.4f}, {f(r['paired_internal_KE_drift_bootstrap95_high_eV']):+.4f}] | {f(r['final_T_K_mean']):.1f} |")
    L.append("")
    L.append("**Short-rollout seed gaps at 100k and stage2_best:**")
    L.append("")
    L.append("| Variant | Node | Seed1 mean ΔKE_int (eV) | Seed2 mean ΔKE_int (eV) | Seed1−Seed2 (eV) |")
    L.append("|---|---|---:|---:|---:|")
    for r in sgap:
        if r["node"] in ("100k", "best"):
            L.append(f"| {r['variant']} | {r['node']} | {f(r['seed1_paired_KE_drift_mean_eV']):+.4f} | {f(r['seed2_paired_KE_drift_mean_eV']):+.4f} | {f(r['seed1_minus_seed2_eV']):+.4f} |")
    L.append("")

    # NVT 100ps
    L.append("## 3. 100 ps matched NVT simulations (VAL0 / VAL600) at stage2_best")
    L.append("")
    L.append("Protocol identical to Round 11 matched Official: 5 fs step, 20,000 steps = 100 ps, NVT CSVR Tdamp 50 fs, target 300 K, seed 42, extra_dof 6, linear momentum every 1 step, angular every 100, write every step. Analyses use 20 ps thermalization (production 20–100 ps); COM MSD fit 10–60 ps on 0.1 ps sampled positions; D_REF=0.189463±0.029100 Å²/ps (formal 192-atom 2.5 ns Reference MD); Official 100 ps values are analyzed from first 100 ps of existing Round-11 matched 500 ps trajectories under the same protocol.")
    L.append("")
    L.append("**Dynamics/structure (all 8 Stage-2 runs + Official + Reference MD):**")
    L.append("")
    L.append("| Model/Line | State | Best step | D (Å²/ps) | D err vs ref | D diff vs Official same state | D rel vs ref % | RDF O–O/O–H vs RefMD | RDF O–O vs Official snap | Max OH Å | OH>1.3 frames | Nearest-O events | First sustained exchange ps | Rot corr 1 ps | Rot integral 0–20 ps |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for r in nvt:
        L.append(f"| {r['run_id']} | {r['state']} | {r.get('checkpoint_step','')} | {float(r['D_COM_A2_ps']):.4f} | {float(r['D_signed_error_vs_referenceMD_formal_A2_ps']):+.4f} | {r.get('D_signed_error_vs_official_same_state_A2_ps','')} | {sf(r['D_relative_error_vs_referenceMD_formal_pct'], "+.1f")}% | {sf(r['RDF_rmse_vs_referenceMD_O-O'])}/{sf(r['RDF_rmse_vs_referenceMD_O-H'])} | {sf(r['RDF_rmse_vs_official_snapshot_O-O'])} | {r['max_original_OH_A_traj_metrics']} | {r['n_frames_with_original_OH_gt1p3']} | {r['total_nearest_O_changed_events']} | {r['first_sustained_exchange_ps']} | {r['rot_corr_1ps']} | {r['rot_corr_integral_0_20ps_ps']} |")
    L.append("")
    L.append("**Energetics (mean production 20–100 ps):**")
    L.append("")
    L.append("| Model/Line | State | T prod mean±SD (K) | KE trans/rot/int/total (eV) | T_eff trans/rot/int/total (K) | ΔKE int vs source MD (eV) | ΔKE total vs source MD (eV) |")
    L.append("|---|---|---|---|---|---:|---:|")
    for r in nvt:
        L.append(f"| {r['run_id']} | {r['state']} | {sf(r['temperature_K_mean'], ".2f")} ± {sf(r['temperature_K_std'], ".2f")} | {f(r['KE_translation_eV']):.4f} / {f(r['KE_rotation_eV']):.4f} / {f(r['KE_internal_eV']):.4f} / {f(r['KE_total_eV']):.4f} | {f(r['T_eff_translation_K']):.1f} / {f(r['T_eff_rotation_K']):.1f} / {f(r['T_eff_internal_K']):.1f} / {f(r['T_eff_total_K']):.1f} | {f(r['KE_internal_minus_source_eV']):+.4f} | {f(r['KE_total_minus_source_eV']):+.4f} |")
    L.append("")
    L.append("**100 ps seed gaps (seed1 − seed2):**")
    L.append("")
    L.append("| Variant | State | Metric | Seed1 | Seed2 | Gap |")
    L.append("|---|---|---|---:|---:|---:|")
    for r in ngap:
        L.append(f"| {r['variant']} | {r['state']} | {r['metric']} | {f(r['seed1_value']):.5g} | {f(r['seed2_value']):.5g} | {f(r['seed1_minus_seed2']):+.5g} |")
    L.append("")

    # Answers (final Stage-2 results)
    L.append("## 4. Core answers")
    L.append("")
    L.append("### (a) At the annealing tail and stage2_best, does P3 retain a position/velocity advantage over P0?")
    L.append("")
    L.append("- **No — the early Stage-1/Stage-2-early endpoint advantage is not retained after the full 100k schedule.** Seed-mean VAL position/velocity P3 improvement vs P0 evolved from `+14.08% / +8.37%` at 25k to `-1.68% / +5.58%` at 40k, `-0.42% / +1.84%` at 60k, `-0.37% / +0.17%` at 80k, and `-0.98% / -0.14%` at 100k (all runs selected `stage2_best = 100000`).")
    L.append("- **Tail 3-point mean (90k/95k/100k, VAL1250):** position P3 change seed1 `-1.68%`, seed2 `-0.20%` (mean `-0.94%`; neither seed improves); velocity seed1 `-1.81%`, seed2 `+1.68%` (mean `-0.07%`; sign reversal, not robust). H pos `-1.67% / -0.26%`; O pos `-2.29% / +4.19%`; H vel `-1.89% / +1.64%`; **only O velocity is positive in both seeds at tail: `+3.72% / +4.34%` mean `+4.03%`**.")
    L.append("- **100k paired-frame bootstrap (VAL):** position seed1 `-1.66%` CI `[-1.99%, -1.34%]`, seed2 `-0.27%` CI `[-0.62%, +0.07%]`; velocity seed1 `-1.82%` CI `[-2.07%, -1.53%]`, seed2 `+1.58%` CI `[+1.22%, +1.95%]`. TEST shows the same pattern (position `-1.87% / -0.63%`; velocity `-2.58% / +1.01%`). Neither position nor velocity passes the pre-registered both-seed improvement criterion at 100k/best; seed1 is slightly worse in both, seed2 is mixed (position slightly worse, velocity better).")
    L.append("- **O velocity exception:** at 100k O velocity P3 improves seed1 `+3.79%` CI `[+3.43%, +4.15%]` and seed2 `+4.07%` CI `[+3.70%, +4.41%]` (TEST `+3.37% / +3.40%`), the only endpoint metric with a consistent both-seed gain. Overall endpoint conclusion: P3's Stage-1 advantage at high LR was transient and does not survive full annealing; output baseline alone is not a route to closing the gap.")
    L.append("")
    L.append("### (b) At 100k, are O-atom and COM-translation errors still dragged by scalar P3?")
    L.append("")
    L.append("- **Mixed by seed; P3 does not consistently improve O or COM, and in seed1 it makes both worse.** At 100k VAL:")
    L.append("  - **seed1:** H pos `7.9661e-04 → 8.0975e-04` (`-1.65%`), **O pos `1.3441e-04 → 1.3749e-04` (`-2.29%`)**, **COM displacement `1.8469e-04 → 1.9247e-04` (`-4.21%`)**; O velocity still improves (`+3.79%`).")
    L.append("  - **seed2:** H pos `7.7346e-04 → 7.7604e-04` (`-0.33%`), **O pos `1.3027e-04 → 1.2516e-04` (`+3.92%`)**, **COM displacement `1.9120e-04 → 1.7873e-04` (`+6.52%`)**; O velocity improves (`+4.07%`).")
    L.append("- Across both seeds, P3's seed-mean position is slightly worse (`-0.98%`), H position slightly worse (`-1.00%`), O position essentially unchanged (`+0.77%` mean but opposite signs, seed1 CI below zero and seed2 above zero), and COM displacement only `+1.25%` (seed1 worse, seed2 better). Geometry reinforces this: P3 improves O–H bond (`+2.15%`), H–H (`+1.4%`), COM/translation disp (`+1.25%`), trans velocity (`+5.81%`), internal velocity (`+1.18%`) and KE internal/total MAE slightly, but **worsens H–O–H angle (`-1.55%`), orientation error (`-3.85%`), rotational displacement (`-1.94%`), tangential rotational velocity (`-1.35%`) and rotational KE MAE (`-1.16%`)**. Thus the residual deficit is not specifically an O-only or COM-only scalar-P3 failure; it is mixed, with the clearest remaining weakness in angular/rotational geometry and long-time dynamics (section c).")
    L.append("")
    L.append("### (c) Does P3 stably improve internal heating, diffusion D, and seed consistency in 640 fs NVE and 100 ps NVT?")
    L.append("")
    L.append("- **640 fs NVE (16 configs, all finite, zero topology/O-H>1.3/nearest-O events):** at 100k/stage2_best P0 paired internal-KE drift is seed1 `+0.1929±0.3438 eV`, seed2 `+0.2825±0.3335 eV` (P0 mean `+0.2377 eV`); P3 is seed1 `+0.0008±0.3365 eV`, seed2 `+0.1327±0.3809 eV` (P3 mean `+0.0667 eV`). P3 lowers mean internal heating at 100k and best in both seeds, and the seed gap is `0.132 eV` (P3) vs `0.090 eV` (P0) — i.e. lower heating but not tighter seed agreement because seed1 moves near zero while seed2 retains +0.13. Earlier nodes are mixed (e.g., 40k P0 means `+0.115` vs P3 `+0.335`), so the 640fs heating benefit emerges late, not uniformly.")
    L.append("- **100 ps NVT (2 initial states × 4 lines; all 8 Stage-2 + 2 Official + Reference MD event-free on O–H topology; max original O–H 1.1336–1.2155 Å, zero nearest-O changes, zero sustained exchanges):**")
    L.append("  - **Seed1 is dramatically repaired by P3.** VAL0/VAL600: D `0.1346/0.1568` (P3) vs `0.0068/0.0266 Å²/ps` (P0; formal Reference MD `0.189463±0.0291`); internal KE `2.684/2.615` vs `3.517/3.417 eV` (source MD `2.398`); O–O RDF error vs Reference MD `0.0574/0.0357` vs `0.2560/0.1949`; rotational correlation integral 0–20 ps `6.15/5.56` vs `16.80/14.96 ps` (Reference MD `5.08`).")
    L.append("  - **Seed2 does not replicate the full P3 gain.** P3 vs P0: D `0.0670/0.0824` vs `0.0599/0.0948` (better at VAL0, worse at VAL600); internal KE `3.064/2.979` vs `2.872/2.803 eV` (worse); O–O RDF error `0.1210/0.0990` vs `0.1019/0.0807` (worse); rotational integral `9.68/8.60` vs `9.26/7.50` (slower, worse).")
    L.append("  - **Seed mean over the 4 cells:** P3 improves average D from `0.0470` to `0.1102 Å²/ps` (toward ref `0.1895`), average internal KE from `3.152` to `2.836 eV` (toward source `2.398`), average O–O RDF error from `0.1584` to `0.0783`, and rotational integral from `12.13` to `7.50 ps` (toward ref `5.08`). But seed-consistency is only partial: absolute D gap `|seed1−seed2|` is `0.053/0.068` for P0 and `0.068/0.074` for P3 (not reduced); internal-KE gap shrinks from `0.646/0.614` to `0.380/0.363 eV`; rotational-integral gap shrinks from `7.54/7.46` to `3.53/3.04 ps`. Official 100 ps values are D `0.1830/0.2177`, internal KE `2.379/2.391 eV`, O–O RDF error `0.0314/0.0333`, rotation integral `3.81/3.92 ps`; P3 seed1 remains farther from Official/Reference than Official itself, and P3 seed2 is worse than P0 seed2 on several long-time metrics.")
    L.append("- **Answer:** P3 gives a large average improvement in 100 ps dynamics (mainly by rescuing the collapsed seed1) and lowers 640fs heating in both seeds, but it is **not uniformly stable across seeds**: seed2 100ps KE/RDF/rotation degrade and seed D gap does not shrink. Only 2 initial states ×2 seeds ×100 ps; longer production and more seeds are required before claiming robust long-time superiority.")
    L.append("")
    L.append("### (d) Remaining gap to Official at 100k and data basis for next round (proposal only)")
    L.append("")
    L.append("- At 100k: P3 seed-mean VAL position `6.5182e-04` = `6.34×` Official `1.0276e-04`; velocity `2.2899e-04` = `4.49×` Official `5.1039e-05`. TEST: position `6.5146e-04` = `6.49×` Official `1.0033e-04`; velocity `2.3022e-04` = `4.56×` Official `5.0445e-05`. `stage2_best` equals 100k for all lines, so the same numbers apply. P0 is essentially the same (`6.28× / 4.48×` VAL vs Official); the 25k→100k training reduced the gap from ~10×/7× mainly by optimization progress, not by the P3 baseline.")
    L.append("- **Data basis for next round:** The scalar output-baseline intervention has now been tested through full annealing and does **not** retain an endpoint advantage, while the residual errors are concentrated in angular/rotational geometry (angle, orientation, rotational displacement/tangential velocity) and in inconsistent long-time/seed behavior (100 ps seed2 degradation; D/RDF gap to Official/Reference). Since inference FP64↔FP32 was already shown negligible (Round 12), the remaining untested factors are (i) training precision (Official FP64-trained vs DSRT FP32-trained) and (ii) explicit l=2/angular-equivariant local representation. Recommendation: next controlled single-variable experiment should be a matched **FP64-training control** (same architecture/data/seed/budget) to settle the precision-training factor, and, if budget permits a second arm, a **minimal l=2 angular-equivariant control** motivated by the persistent rotational/angular error gap. Do **not** run 250k or Round 14 now, and do not continue scalar α/β variants expecting endpoint closure; freeze and report this negative Stage-2 result.")
    L.append("")

    L.append("## 5. Anomalies and provenance")
    L.append("")
    for a in anomalies:
        L.append(f"- **{a['id']}** ({a['stage']}): {a['topic']} — {a['status']}. {a['early_record']} -> {a['corrected_record']}")
    L.append("")
    L.append("## 6. Deliverables")
    L.append("")
    L.append("- Main report: `ROUND13_STAGE2_REPORT.md`; structured tables/plots under `results/round13_stage2/`; config `configs/round13_stage2.json`; scripts `code/round13_stage2_*`.")
    L.append("- Preflight (`preflight_resume_audit.json`), post-training audit (`post_training_audit.json`), `SUMMARY.json`, `MANIFEST.json`, `COMPUTE_LOG.json`, `anomaly_register.csv`, `DATA_DICTIONARY.md`.")
    L.append("- Large Stage-2 weights/checkpoints, 100 ps trajectories and work caches remain outside Git and are listed in `LARGE_ARTIFACTS_EXTERNAL.json`; Stage-1 large-artifact registry remains unchanged in `results/round13/LARGE_ARTIFACTS_EXTERNAL.json`.")
    L.append("")
    (ROOT / "ROUND13_STAGE2_REPORT.md").write_text("\n".join(L) + "\n")
    print("wrote", ROOT / "ROUND13_STAGE2_REPORT.md", "lines", len(L))


if __name__ == "__main__":
    main()
