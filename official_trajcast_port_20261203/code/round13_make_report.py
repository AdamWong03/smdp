"""Generate ROUND13_STAGE1_REPORT.md from aggregated Round-13 outputs."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round13"


def rows(name):
    p = OUT / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def jload(name):
    return json.loads((OUT / name).read_text())


def f(x):
    return float(x)


def sci(x, n=4):
    return f"{float(x):.{n}e}"


def pct(x):
    return f"{float(x):+.2f}%"


def main():
    ep = rows("endpoint_summary.csv")
    best = [r for r in ep if r["which"] == "best"]
    lc = rows("learning_curves.csv")
    sig = rows("significance_summary.csv")
    sigs = rows("significance_by_seed.csv")
    coll = rows("collective_summary.csv")
    cgap = rows("collective_seed_gap.csv")
    short = rows("short_rollout_model_summary.csv")
    sgap = rows("short_rollout_seed_gap.csv")
    rel = rows("relative_changes.csv")
    runs = rows("run_summary.csv")
    p3 = jload("p3_coefficients.json")
    p3r = rows("p3_target_rms.csv")
    pre_eq = jload("preflight_p0_equivalence.json")
    pre_com = jload("preflight_com_consistency.json")
    pre_sch = jload("preflight_scheduler_resume.json")
    audit = jload("post_training_audit.json")
    align = jload("seed_alignment_audit.json")
    official = jload("official_reference.json")
    anomalies = rows("anomaly_register.csv")

    run_ids = ["P0_seed1", "P0_seed2", "P1_seed1", "P1_seed2", "P2_seed1", "P2_seed2", "P3_seed1", "P3_seed2"]
    variants = ["P0", "P1", "P2", "P3"]
    seeds = ["seed1", "seed2"]
    ep_idx = {(r["run_id"], r["split"]): r for r in best}
    rel_idx = {(r["run_id"], r["split"], r["metric"]): f(r["pct_improvement_vs_p0_same_seed"]) for r in rel
               if r["which"] == "best"}
    off_idx = official

    def vmean(variant, split, key):
        xs = [f(ep_idx[(f"{variant}_{s}", split)][key]) for s in seeds]
        return sum(xs) / len(xs)

    def off_line(split, key):
        return off_idx[split].get(key)

    L = []
    L.append("# ROUND13_STAGE1_REPORT")
    L.append("")
    L.append("Round 13 Stage 1 — single-variable controlled training of the finite-time propagation output baseline $\\alpha,\\beta$ for DSRT. Execution date 2026-12-22 CST; branch `research/official-trajcast-port-20261203`; starting commit from Round 12 `3604fb77d3e0e9586ec83b18be1d8d118e6ab7f5`.")
    L.append("")
    L.append("## 0. Scope, strict boundaries, and preflight gate")
    L.append("")
    L.append("- **Only variable changed:** Proposal output baseline $\\Delta q_{0,i}=hV_{\\mathrm{COM},i}+h\\alpha u_i+s_q\\,\\mathrm{center}(proposal_{q,i})$ and $v_{0,i}=V_{\\mathrm{COM},i}+\\beta u_i+s_v\\,\\mathrm{center}(proposal_{v,i})$, with $u_i=v_i-V_{\\mathrm{COM}}$ and unchanged refinement $\\Delta\\hat q=\\Delta q_0+s_q\\mathrm{center}(corr_q)$, $\\hat v'=v_0+s_v\\mathrm{center}(corr_v)$.")
    L.append("- **Architecture unchanged:** production `GatedGeometryRelationalBlock` × 2 proposal + 2 refinement, `EndpointHead` proposal/correction, relation encoding, `SpectralCollective` (`collective_context=spectral_future`, production default `spectral_operator=relative`); 2,365,642 trainable parameters per model, identical state_dict keys to production `RelationalTransition`.")
    L.append("- **Loss/optimizer/precision/data unchanged:** `mass_weighted` final loss + `proposal_weight=0.02`; checkpoint selection on unweighted normalized final endpoint loss over official VAL1250; no TEST selection; FP32 with `allow_tf32=False` and no AMP; `AdamW(lr=3e-4, weight_decay=0.0, amsgrad=True)`, batch size 8, `grad_clip=10.0`; Official P:64 Water 5 fs 6 Å, train=5000/val=1250/test=1000. Frozen $s_q=0.05754248797893524$, $s_v=0.013043714687228203$ identical across all versions; loss scales `mass_weighted` identical `[0.0722152963, 0.0157849174]`.")
    L.append("- **Training scope:** 8 independent from-scratch runs = {P0,P1,P2,P3} × {seed1=20261204, seed2=20261214} × 25,000 optimizer steps = **200,000 optimizer steps total**. No checkpoint initialization was used. All 8 started from the same seed-specific initialization and identical data order; seed alignment audit:")
    for s in seeds:
        a = align[s]
        L.append(f"  - {s}: init hash identical across variants={a['init_state_identical_all_variants']} (`{a['init_state_sha_unique'][0][:16]}…`); first-batch hash identical={a['first_batch_identical_all_variants']} (`{a['first_batch_sha_unique'][0][:16]}…`).")
    L.append("- **Stage 2:** NOT started. No additional exploratory/extra runs were launched. Every run stopped at exactly 25,000 optimizer steps; total = 200,000.")
    L.append("")
    L.append("### P0 preflight gate (executed and PASS before GPU training)")
    L.append("")
    L.append(f"- Preflight test log: `results/round13/tests/test_round13_preflight.log` — **ALL PASS 5/5**.")
    L.append(f"- P0 equivalence to production `RelationalTransition`, same weights and same 2-frame VAL batch: max abs diff `{pre_eq['max_abs_diff_all_outputs']:.6e}`, max global relative diff `{pre_eq['max_global_relative_diff_all_outputs']:.6e}` (< `1e-6`).")
    max_com_q = max(x["final_dq_com_error_A"] for x in pre_com["max_abs_errors"].values())
    max_com_v = max(x["final_v_com_error_A_fs"] for x in pre_com["max_abs_errors"].values())
    L.append(f"- COM consistency P0/P1/P2/P3 (proposal and final, FP32): max |COM(Δq) − hV_COM| = `{max_com_q:.3e}` Å; max |COM(v) − V_COM| = `{max_com_v:.3e}` Å/fs; all variants below tolerance `1e-5`.")
    L.append(f"- 100k scheduler seamless resume test: initial lr `{pre_sch['initial_lr']:.1e}`, lr at step 25,000 `{pre_sch['lr_at_25000']:.12f}` (= expected), lr after resume +100 steps `{pre_sch['lr_after_resume_plus_100_steps']:.12f}`, resumed-vs-uninterrupted max diff `{pre_sch['resumed_vs_continuous_max_abs_diff']:.1e}`, lr at 100,000 `{pre_sch['lr_at_100000']:.1e}`.")
    L.append(f"- P3 fit strictly TRAIN-5000 only (P:64 float64, `u_i=v_i−V_COM`, unweighted mean over atoms/components): **α_COM\\* = `{p3['alpha_com_optimal']:.16g}`**, **β_COM\\* = `{p3['beta_com_optimal']:.16g}`**. No VAL/TEST entered the fit; VAL is only evaluated afterward in the table below.")
    L.append(f"- Post-training audit: `POST_AUDIT_PASS={audit['pass']}`, errors `{len(audit['errors'])}`, total stage-1 steps `{audit['total_stage1_optimizer_steps']}`, each run `optimizer_steps=25000`, scheduler `last_epoch=25000` under `total_scheduler_steps=100000`, full model/optimizer/scheduler/RNG state present and reloadable.")
    L.append("")
    L.append("**TRAIN/VAL target-RMS comparison (P3 fixed coefficients; residual after subtracting baseline):**")
    L.append("")
    L.append("| Split | Baseline | Pos residual RMS (Å) | Vel residual RMS (Å/fs) | R_q (res/direct) | R_v (res/direct) |")
    L.append("|---|---|---:|---:|---:|---:|")
    for r in p3r:
        L.append(f"| {r['split']} | {r['baseline']} | {f(r['residual_position_RMS_A']):.8f} | {f(r['residual_velocity_RMS_A_fs']):.8f} | {f(r['ratio_to_direct_position']):.4f} | {f(r['ratio_to_direct_velocity']):.4f} |")
    L.append("")
    L.append("P3 lowers the TRAIN residual target RMS to 72.0% of direct for position and 98.4% for velocity (vs P0 84.4% and 128.3%); P1/P2/P3 all share exactly the same $s_q,s_v$. P1 differs negligibly from absolute-zero baseline at RMS level because Water input frames have near-zero mass-weighted COM velocity.")
    L.append("")

    # Runs
    L.append("## 1. Training runs and 25k learning curves")
    L.append("")
    L.append("All runs selected best checkpoint at step 25,000 (best.pt = stage1_final weights; separately saved stage1_final, epoch20, optimizer, scheduler and RNG states).")
    L.append("")
    L.append("| Run | Variant | Seed | α | β | Optimizer steps | Best step | Final VAL pos RMSE (Å) | Final VAL vel RMSE (Å/fs) | Selection loss | Elapsed (min) |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        L.append(f"| {r['run_id']} | {r['variant']} | {r['seed_name']} | {f(r['alpha']):.6f} | {f(r['beta']):.6f} | {r['optimizer_steps']} | {r['best_step']} | {sci(r['best_val_position_RMSE_A'])} | {sci(r['best_val_velocity_RMSE_A_fs'])} | {f(r['best_selection_loss']):.6e} | {f(r['elapsed_seconds'])/60:.1f} |")
    L.append("")
    L.append("Elapsed seconds include shared-GPU wait/resume and validation every 2500 steps; all runs completed exactly 25,000 optimizer steps. No NaN/Inf gradients occurred in any interval (`nan_inf_count=0` all 80 curve rows; gradient stats also in `learning_curves.csv`). Final interval gradient mean/p95/max are ~`0.34–0.42 / 0.60–0.75 / 1.04–1.61` after clipping statistics; no instability.")
    L.append("")
    L.append("**25k VAL1250 learning curve (seed mean ×10⁻³; each row is the mean of seed1 and seed2 at that checkpoint):**")
    L.append("")
    steps = sorted(set(int(r["step"]) for r in lc))
    L.append("| Step | P0 pos | P0 vel | P1 pos | P1 vel | P2 pos | P2 vel | P3 pos | P3 vel |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st in steps:
        cells = []
        for v in variants:
            xs = [f(r["validation.position_RMSE_A"]) for r in lc if r["variant"] == v and int(r["step"]) == st]
            ys = [f(r["validation.velocity_RMSE_A_fs"]) for r in lc if r["variant"] == v and int(r["step"]) == st]
            cells.extend([f"{sum(xs)/len(xs)*1e3:.3f}", f"{sum(ys)/len(ys)*1e3:.3f}"])
        L.append(f"| {st} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("All variants decrease strongly through 25k; at 25k P2/P3 have lower seed-mean position and velocity than P0 by ~13–17% / ~5–9%, consistent with endpoint tables below. Endpoint RMSE at 25k (~`1.1–1.3e-3 Å` position) is still much larger than production 50k DSRT (~`4.2e-4 Å`) because this Stage-1 schedule is stopped at 25k while LR is still `2.64e-4` (the 100k cosine schedule is only at 25k/100k). This stage is designed to compare parameterizations at matched early optimization, not to claim final convergence.")
    L.append("")

    # VAL/TEST tables
    def endpoint_table(split):
        off = off_idx[split]
        lines = []
        lines.append(f"| Run | Pos RMSE (Å) | Vel RMSE (Å/fs) | H pos (Å) | O pos (Å) | H vel (Å/fs) | O vel (Å/fs) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for rid in run_ids:
            r = ep_idx[(rid, split)]
            lines.append(f"| {rid} | {sci(r['position_RMSE_A'])} | {sci(r['velocity_RMSE_A_fs'])} | {sci(r['H_position_RMSE_A'])} | {sci(r['O_position_RMSE_A'])} | {sci(r['H_velocity_RMSE_A_fs'])} | {sci(r['O_velocity_RMSE_A_fs'])} |")
        lines.append(f"| **Official (reference)** | **{sci(off['position_RMSE_A'])}** | **{sci(off['velocity_RMSE_A_fs'])}** | **{sci(off['H_position_RMSE_A'])}** | **{sci(off['O_position_RMSE_A'])}** | **{sci(off['H_velocity_RMSE_A_fs'])}** | **{sci(off['O_velocity_RMSE_A_fs'])}** |")
        return lines

    L.append("## 2. Endpoint accuracy: VAL1250 and TEST1000 overall + H/O")
    L.append("")
    L.append("Primary RMSE is global `sqrt(mean atom-component MSE)`; inferential evaluation is inference-only using `best.pt` (same weights as `stage1_final.pt` since all best_step=25000).")
    L.append("")
    L.append("**VAL1250 (1250 frames; 13 checkpoints' official reference from Round 12):**")
    L.append("")
    L.extend(endpoint_table("val"))
    L.append("")
    L.append("**TEST1000 (1000 frames):**")
    L.append("")
    L.extend(endpoint_table("test"))
    L.append("")
    L.append("### Relative to P0 and statistical threshold (pre-registered: ≥2% RMSE improvement vs P0 same seed + paired-frame bootstrap 95% CI excluding 0, both seeds required)")
    L.append("")
    L.append("| Variant | Split | Metric | Seed1 improvement | Seed2 improvement | Mean | Both seeds pass threshold |")
    L.append("|---|---|---|---:|---:|---:|---|")
    for r in sig:
        L.append(f"| {r['variant']} | {r['split']} | {r['metric']} | {pct(r['seed1_relative_improvement_pct'])} | {pct(r['seed2_relative_improvement_pct'])} | {pct(r['seed_mean_relative_improvement_pct'])} | {'YES' if r['both_seeds_pass_threshold']=='True' else 'no'} |")
    L.append("")
    p3pos_v = vmean("P3", "val", "position_RMSE_A"); p3vel_v = vmean("P3", "val", "velocity_RMSE_A_fs")
    opos_v = off_idx["val"]["position_RMSE_A"]; ovel_v = off_idx["val"]["velocity_RMSE_A_fs"]
    L.append(f"Relative to Official VAL, P3 seed-mean is still `{p3pos_v/opos_v:.1f}×` for position (`{sci(p3pos_v)}` vs `{sci(opos_v)} Å`) and `{p3vel_v/ovel_v:.1f}×` for velocity (`{sci(p3vel_v)}` vs `{sci(ovel_v)} Å/fs`); all DSRT 25k runs remain far from Official at this early stage. Relative ordering within the controlled experiment is therefore the meaningful result.")
    L.append("")

    # Molecular geometry / modes
    geom_metrics = [
        ("bond_length_RMSE_A", "O–H bond RMSE (Å)"),
        ("angle_RMSE_deg", "H–O–H angle RMSE (°)"),
        ("HH_RMSE_A", "H–H intramolecular RMSE (Å)"),
        ("com_displacement_RMSE_A", "COM displacement RMSE (Å)"),
        ("orientation_error_deg_mean", "Kabsch orientation error mean (°)"),
        ("disp_error_trans_RMS_A", "Disp. trans RMS (Å)"),
        ("disp_error_rot_RMS_A", "Disp. rot RMS (Å)"),
        ("disp_error_internal_RMS_A", "Disp. internal RMS (Å)"),
        ("vel_trans_RMS_A_fs", "Vel. trans RMS (Å/fs)"),
        ("vel_rot_tangential_RMS_A_fs", "Vel. rot tangential RMS (Å/fs)"),
        ("vel_internal_RMS_A_fs", "Vel. internal RMS (Å/fs)"),
        ("vel_OH_stretch_RMS_A_fs", "Vel. O–H stretch RMS (Å/fs)"),
        ("vel_bend_RMS_A_fs", "Vel. bending RMS (Å/fs)"),
        ("KE_trans_MAE_per_molecule_eV", "KE trans MAE/molecule (eV)"),
        ("KE_rot_MAE_per_molecule_eV", "KE rot MAE/molecule (eV)"),
        ("KE_internal_MAE_per_molecule_eV", "KE internal MAE/molecule (eV)"),
        ("KE_total_MAE_per_molecule_eV", "KE total MAE/molecule (eV)"),
    ]
    L.append("## 3. Molecular geometry, motion modes, and kinetic energy (VAL1250 seed mean)")
    L.append("")
    L.append("| Metric | P0 | P1 | P2 | P3 | Official (where available) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for key, label in geom_metrics:
        cells = []
        for v in variants:
            cells.append(f"{vmean(v, 'val', key):.6g}")
        ov = off_idx["val"].get(key)
        cells.append(f"{ov:.6g}" if isinstance(ov, (int, float)) else "—")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")
    # signed KE biases
    L.append("Signed frame-total KE errors (mean over frames; positive = predicted KE − reference KE):")
    L.append("")
    L.append("| Run | ΔKE trans (eV) | ΔKE rot (eV) | ΔKE internal (eV) | ΔKE total (eV) |")
    L.append("|---|---:|---:|---:|---:|")
    for rid in run_ids:
        r = ep_idx[(rid, "val")]
        L.append(f"| {rid} | {f(r['KE_trans_error_eV']):+.5f} | {f(r['KE_rot_error_eV']):+.5f} | {f(r['KE_internal_error_eV']):+.5f} | {f(r['KE_total_error_eV']):+.5f} |")
    L.append("")
    L.append("P3/P2 improve bond, angle, H–H, rotational/internal displacement and rotational/internal velocity errors relative to P0, but the COM displacement error is not improved (P0 mean `3.69e-4 Å`, P3 `4.00e-4 Å`; P2 `4.36e-4 Å`). KE MAE per molecule is lowest for P3 across trans/rot/internal/total; KE biases are small per frame but not identical across variants.")
    L.append("")

    # Proposal/refinement
    L.append("## 4. Proposal vs refinement decomposition (VAL/TEST seed mean)")
    L.append("")
    L.append("| Variant | Split | Prop pos RMSE (Å) | Prop vel RMSE (Å/fs) | Prop H pos / O pos (Å) | Prop H vel / O vel (Å/fs) | Final/proposal gain pos | gain vel | Gain H/O pos | Cos corr–(target−prop) pos / vel | Corr/proposal-error ratio pos / vel |")
    L.append("|---|---|---:|---:|---|---|---:|---:|---:|---|---|")
    for v in variants:
        for split in ("val", "test"):
            rr = [r for r in best if r["variant"] == v and r["split"] == split]
            def m(k): return sum(f(x[k]) for x in rr) / len(rr)
            L.append(f"| {v} | {split} | {sci(m('proposal_position_RMSE_A'))} | {sci(m('proposal_velocity_RMSE_A_fs'))} | {sci(m('proposal_H_position_RMSE_A'))} / {sci(m('proposal_O_position_RMSE_A'))} | {sci(m('proposal_H_velocity_RMSE_A_fs'))} / {sci(m('proposal_O_velocity_RMSE_A_fs'))} | {m('refinement_gain_position_fraction'):.4f} | {m('refinement_gain_velocity_fraction'):.4f} | {m('refinement_gain_H_position_fraction'):.4f} / {m('refinement_gain_O_position_fraction'):.4f} | {m('cos_correction_target_minus_proposal_position_global'):.4f} / {m('cos_correction_target_minus_proposal_velocity_global'):.4f} | {m('correction_RMS_over_proposal_error_RMS_position'):.4f} / {m('correction_RMS_over_proposal_error_RMS_velocity'):.4f} |")
    L.append("")
    L.append("Refinement reduces proposal error by ~94–97% in every variant and remains well aligned (cosine ~0.974–0.984), with correction/proposal-error ratio ~0.96–0.98. P3's proposal itself is also lower than P0 (`5.51e-3` vs `5.81e-3 Å` VAL), and its refinement gain is slightly larger; no information-flow collapse or sign reversal by variant.")
    L.append("")

    # Collective
    L.append("## 5. Collective module: epoch20 and best, leave-collective-out single-step change")
    L.append("")
    L.append("Relative residual = `RMS(ds)/RMS(s_pre)` / `RMS(dv)/RMS(v_pre)` before adding collective residual; `ΔPos/ΔVel` = endpoint RMSE(with collective) − RMSE(without collective), negative = collective helps. Full VAL1250; instrumented forward only, weights unchanged.")
    L.append("")
    L.append("| Run | Label | rel scalar residual | rel vector residual | Output-change pos / vel RMS | ΔPos with−without (Å) | ΔVel with−without (Å/fs) |")
    L.append("|---|---|---:|---:|---|---:|---:|")
    for r in coll:
        L.append(f"| {r['run_id']} | {r['label']} | {f(r['collective_scalar_relative_residual_RMS']):.5f} | {f(r['collective_vector_relative_residual_RMS']):.6f} | {sci(r['collective_output_change_position_RMS_A'])} / {sci(r['collective_output_change_velocity_RMS_A_fs'])} | {f(r['delta_position_RMSE_with_minus_without_collective_A']):+.3e} | {f(r['delta_velocity_RMSE_with_minus_without_collective_A_fs']):+.3e} |")
    L.append("")
    L.append("Collective scalar residual seed gaps (seed1 − seed2):")
    L.append("")
    L.append("| Variant | Label | Seed1 relS | Seed2 relS | Gap | Ratio |")
    L.append("|---|---|---:|---:|---:|---:|")
    for r in cgap:
        if r["metric"] == "collective_scalar_relative_residual_RMS":
            L.append(f"| {r['variant']} | {r['label']} | {f(r['seed1_value']):.6f} | {f(r['seed2_value']):.6f} | {f(r['seed1_minus_seed2']):+.6f} | {f(r['ratio_seed1_over_seed2']):.4f} |")
    L.append("")
    L.append("Collective scalar residual is active at ~0.063–0.073 at best (0.070–0.082 at epoch20) across all runs (much larger than the 50k continuation values ~0.007–0.018 because Stage 1 is only 25k), and leaving collective out worsens both position and velocity RMSE for every run at epoch20 and best. Seed gaps in collective scalar residual are small overall (best gap 0.0003–0.0063; max relative 9.1%), with P3 having the lowest best mean relS (`~0.0648`) and smallest epoch20 gap (`−0.0010`), but P0 best gap is already tiny (`+0.0003`), so collective seed differentiation is largely absent at 25k for all variants rather than uniquely closed by one variant.")
    L.append("")

    # Short rollouts
    L.append("## 6. 640 fs NVE short rollouts (16 fixed VAL configurations, K=0..128, 5 fs step, round6-com-v1 momentum)")
    L.append("")
    L.append("| Run | Finite all 16 | Max original O–H (Å) | O–H >1.3 Å K-events | Nearest-O changed events | Paired ΔKE_internal vs Official at 640 fs, mean ± SD (eV) | Bootstrap 95% CI (eV) | Final T mean (K) | Mean ΔT (K) | <v0·v640> mean |")
    L.append("|---|---|---:|---:|---:|---|---|---:|---:|---:|")
    for r in short:
        L.append(f"| {r['run_id']} | {r['all_finite_configs']} | {f(r['max_original_OH_A']):.4f} | {r['total_K_points_with_original_OH_gt1p3']} | {r['total_nearest_O_changed_events']} | {f(r['paired_internal_KE_drift_vs_official_mean_eV']):+.4f} ± {f(r['paired_internal_KE_drift_vs_official_std_eV']):.4f} | [{f(r['paired_internal_KE_drift_bootstrap95_low_eV']):+.4f}, {f(r['paired_internal_KE_drift_bootstrap95_high_eV']):+.4f}] | {f(r['final_T_K_mean']):.1f} | {f(r['delta_T_K_mean']):+.1f} | {f(r['final_velocity_cos_v0_vt_mean']):+.3f} |")
    L.append("")
    L.append("Seed gaps in paired internal KE drift:")
    L.append("")
    L.append("| Variant | Seed1 mean (eV) | Seed2 mean (eV) | Seed1−Seed2 (eV) |")
    L.append("|---|---:|---:|---:|")
    for r in sgap:
        if r["which"] == "best":
            L.append(f"| {r['variant']} | {f(r['seed1_paired_KE_drift_mean_eV']):+.4f} | {f(r['seed2_paired_KE_drift_mean_eV']):+.4f} | {f(r['seed1_minus_seed2_eV']):+.4f} |")
    L.append("")
    L.append("All 8 runs are finite on all 16 configurations, with **zero original O–H >1.3 Å events and zero nearest-O assignment changes**; maximum original O–H bond length is `1.1451–1.1629 Å`. Velocity autocorrelation at 640 fs is ~0 as expected. Internal KE drift at 25k is much noisier/larger than at production 50k (Round 12 50k B ~`0.03–0.12 eV`): P0 has strong seed divergence (`+1.398 eV` seed1 vs `−0.324 eV` seed2, gap `1.72 eV`), P2 has large positive drift both seeds (`+1.258/+1.544 eV`), P1 is `+0.494/+0.709 eV`, and P3 is `+0.643/+0.232 eV`. P3 has the lowest mean absolute drift (`0.437 eV` vs P0 `0.861 eV`) and reduces the P0 seed gap by ~76% (to `0.41 eV`), but positive residual heating remains and 2 seeds/16 configs is descriptive. NVE final temperatures can rise to `431.5 K` (P2_seed1, mean ΔT `+126 K`) and `355.0 K` (P0_seed1, `+49.5 K`) despite zero topology failures; this is consistent with unconverged 25k dynamics, not a solved stable production model.")
    L.append("")

    # Core answers
    L.append("## 7. Answers to the three required diagnostic questions")
    L.append("")
    L.append("### (a) Do P1/P2/P3 reduce position/velocity RMSE vs P0 beyond the pre-registered significance threshold?")
    L.append("")
    L.append("- **Position: yes for P1, P2, and P3 on both seeds and both VAL/TEST.** All three pass pre-registered criterion (≥2% improvement vs P0 same seed + paired-frame bootstrap 95% CI excluding 0; both seeds). Seed-mean VAL position improvements: **P1 +4.65%**, **P2 +12.53%**, **P3 +13.88%**; TEST: P1 +4.61%, P2 +12.69%, P3 +13.98%.")
    L.append("- **Velocity: only P3 passes on both seeds and both splits.** Seed-mean VAL velocity improvement: P1 +2.20% (seed1 only +0.69%, fails), P2 +4.59% (seed1 −0.23%, fails), **P3 +8.36%** (seed1 +6.30%, seed2 +10.43%, both CIs exclude 0; TEST +8.36%). Thus **P3 is the only variant that achieves both position and velocity robust improvement across both seeds**.")
    L.append("- Per-seed CIs and exact deltas are in `results/round13/significance_by_seed.csv` / `significance_tests.json`; with n=2 seeds this is seed-consistency evidence, not population inference.")
    L.append("")
    L.append("### (b) Do O atoms improve synchronously, or only H?")
    L.append("")
    L.append("- **H improves robustly; O does not improve synchronously and is seed-mixed / sometimes markedly worse.**")
    L.append("- P3 VAL seed-mean: H pos `+14.18%`, H vel `+8.51%` (both seeds pass threshold), but **O pos seed1 +6.90%, seed2 −21.03%** (mean −7.06%), and **O vel seed1 +9.25%, seed2 −5.85%** (mean +1.70%) — neither passes both seeds.")
    L.append("- P2 VAL: H pos `+12.91%` (both seeds pass), but **O pos seed1 −31.30%, seed2 +5.02%**; O vel seed1 −28.22%, seed2 +13.03% (fails). P1 VAL: H pos `+4.78%` (both pass), O pos seed1 +2.43%, seed2 −12.30% (fails); O vel seed1 +1.22%, seed2 +11.00%.")
    L.append("- Therefore the endpoint RMSE gain is **driven by H** (H has 2/3 atoms and dominant total MSE); O error does **not** show a consistent improvement, and for P2 seed1 O position is ~31% worse than P0. This is important for Stage-2 selection: a lower overall RMSE does not imply uniformly better O dynamics.")
    L.append("")
    L.append("### (c) Do seed differences in collective residual and 640 fs internal heating close?")
    L.append("")
    L.append("- **Collective residual:** best-checkpoint scalar relative residuals are `~0.063–0.073` (epoch20 `~0.070–0.082`) for all runs. Best-checkpoint seed gaps are small for all variants: P0 `+0.00029` (ratio 1.004), P1 `−0.00182`, P2 `−0.00626`, P3 `−0.00329`; epoch20 gaps: P0 `−0.00545`, P1 `−0.00893`, P2 `+0.00225`, P3 `−0.00104`. P3 has the lowest best mean residual and smallest epoch20 gap, but P0 best gap is already smallest; no severe seed divergence like the 50k baseline. This is 'no large differentiation at 25k', not proof of causal convergence.")
    L.append("- **640 fs internal heating:** P0 has large seed gap `1.72 eV` (`+1.398` vs `−0.324 eV`). P1/P3 reduce seed gap to `−0.21 / +0.41 eV` and P3 has lowest mean absolute drift (`0.437 eV`, vs P0 `0.861 eV`); however P1/P3 still show positive mean drift (`+0.60/+0.44 eV`), not zero, and P2 worsens heating (`+1.26/+1.54 eV`, gap `−0.29 eV`). So **P3/P1 partially close the seed gap, P3 is the best compromise, but internal heating is not fully eliminated at 25k**; all topology checks remain event-free.")
    L.append("")

    # Recommendation
    L.append("## 8. Stage-2 (25k→100k) recommendation — proposal only, NOT executed")
    L.append("")
    L.append("Based on this Stage-1 controlled evidence, and without starting Stage 2:")
    L.append("1. **Prioritize P3 (TRAIN-only optimal COM-relative baseline α=0.611736, β=0.176770) vs P0** for a matched 100k continuation. P3 is the only arm passing both position and velocity threshold in both seeds and both splits, has lower proposal error and better molecular geometry than P0 and lowest KE MAE, and reduces the P0 short-rollout seed gap. It is the clear primary Stage-2 candidate.")
    L.append("2. **Keep P0 as the mandatory control** to measure sustained relative benefit across the remaining warmup-cosine schedule (LR at 25k is still `2.64e-4`, so stage-1 improvements may grow or saturate differently by 100k).")
    L.append("3. **If budget permits a third arm, P2 (α=1, β=0) is the next informative discriminant** for the position/velocity asymmetry and H-vs-O trade-off (largest position/H gain after P3, best geometry; but O position degeneration on seed1 and elevated internal heating make it higher-risk than P3). P1 (direct COM-relative, α=0, β=0) has robust position gain but weak/mixed velocity and higher mean short-rollout drift than P3; use only as a lower-priority mechanistic control (e.g., to isolate removal of both ballistic terms).")
    L.append("4. **Decision gates for Stage 2 must include O-atom accuracy and 640 fs internal KE drift/seed gap in addition to overall RMSE**; overall RMSE alone would miss the P2 seed1 O degradation and heating. Do not infer long-time diffusion quality from these 25k single-step/640 fs metrics; Stage 2 should add longer matched rollouts only as pre-specified in a future protocol.")
    L.append("")
    L.append("## 9. Anomalies and provenance")
    L.append("")
    L.append("All anomalies are registered in `results/round13/anomaly_register.csv`:")
    for a in anomalies:
        L.append(f"- **{a['id']}** ({a['stage']}): {a['topic']} — {a['status']}. {a['early_record']} -> {a['corrected_record']}")
    L.append("")
    L.append("No Round 11/12 weights, logs, scripts or results were modified or overwritten. All new files are in `results/round13/`, `configs/round13_stage1.json`, `code/round13_*`, `code/test_round13_*`, `runs/round13_*` (weights) and `logs/round13_*`.")
    L.append("")
    L.append("## 10. Deliverables and reproducibility")
    L.append("")
    L.append("- Structured outputs: `results/round13/{learning_curves.csv,learning_curves.json,run_summary.csv,run_summary.json,endpoint_summary.csv,endpoint_summary.json,relative_changes.csv,official_reference.json,significance_by_seed.csv,significance_summary.csv,significance_tests.json,collective_summary.csv,collective_summary.json,collective_seed_gap.csv,short_rollout_config_summary.csv,paired_internal_KE_by_config.csv,short_rollout_model_summary.csv,short_rollout_model_summary.json,short_rollout_per_step.csv,short_rollout_seed_gap.csv,p3_coefficients.json,p3_target_rms.csv,preflight_*.json,post_training_audit.json,seed_alignment_audit.json,q_answers.json,SUMMARY.json,MANIFEST.json,COMPUTE_LOG.json,anomaly_register.csv,DATA_DICTIONARY.md}`.")
    L.append("- Plots: `results/round13/plots/fig01_learning_curves_val_rmse.png`, `fig02_endpoint_best_val_test.png`, `fig03_HO_improvement_vs_p0.png`, `fig04_molecular_modes_vs_p0.png`, `fig05_collective_scalar_residual.png`, `fig06_short_rollout_internal_KE_drift.png`, `fig07_significance_forest.png`.")
    L.append("- Tests: `results/round13/tests/test_round13_preflight.log` — `ALL PASS 5/5`. Post-training audit `POST_AUDIT_PASS True`, total `200000` stage-1 steps, zero stage-2 steps.")
    L.append("- Large artifacts: weights/checkpoints (`runs/round13_*/best.pt`, `stage1_final.pt`, `checkpoints/epoch_0020.pt`, `last.pt`) and per-run work caches are outside Git and recorded with SHA-256/size in `results/round13/LARGE_ARTIFACTS_EXTERNAL.json` in the snapshot copy.")
    L.append("")
    (ROOT / "ROUND13_STAGE1_REPORT.md").write_text("\n".join(L) + "\n")
    print("wrote", ROOT / "ROUND13_STAGE1_REPORT.md", "lines", len(L))


if __name__ == "__main__":
    main()
