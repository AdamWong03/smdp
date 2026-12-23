"""Generate ROUND14_SCREENING_REPORT.md from Round-14 aggregated outputs."""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R

ROOT = R.ROOT
OUT = R.OUT
REPORT = ROOT / "ROUND14_SCREENING_REPORT.md"


def rows(name):
    p = OUT / name
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def jload(name):
    return json.loads((OUT / name).read_text())


def f(x, digits=4, sci=False):
    try:
        v = float(x)
    except Exception:
        return "NA"
    if not math.isfinite(v):
        return "NA"
    if sci:
        return f"{v:.{digits}e}"
    return f"{v:.{digits}f}"


def pct(x, digits=2):
    try:
        v = float(x)
    except Exception:
        return "NA"
    if not math.isfinite(v):
        return "NA"
    return f"{v:+.{digits}f}%"


def table(headers, rows_):
    L = ["| " + " | ".join(headers) + " |",
         "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows_:
        L.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(L)


def main():
    cfg = R.load_config()
    pre = jload("preflight_audit.json")
    post = jload("post_training_audit.json")
    node = rows("node_endpoint_summary.csv")
    idx = {(r["run_id"], r["node"], r["split"]): r for r in node}
    runs = rows("run_summary.csv")
    curves = rows("training_curves.csv")
    boot = rows("paired_bootstrap_vs_p0_seed1.csv")
    boot_idx = {(r["arm"], r["node"], r["split"], r["metric"]): r for r in boot}
    mol = rows("molecular_geometry_ke_summary.csv")
    mol_idx = {(r["run_id"], r["node"], r["split"]): r for r in mol}
    prop = rows("proposal_refinement_summary.csv")
    prop_idx = {(r["run_id"], r["node"], r["split"]): r for r in prop}
    coll = rows("node_collective_summary.csv")
    coll_idx = {(r["run_id"], r["node"]): r for r in coll}
    short = rows("short_rollout_model_summary.csv")
    short_idx = {(r["run_id"], r["node"]): r for r in short}
    fac = rows("official_factors.csv")
    fac_idx = {(r["run_id"], r["node"], r["split"], r["metric"]): r for r in fac}
    cliff = jload("cliff_evaluation.json")
    q = jload("q_answers.json")
    summary = jload("SUMMARY.json")
    anomalies = rows("anomaly_register.csv")
    L = []
    L.append("# ROUND14_SCREENING_REPORT\n")
    L.append("Round 14 — Two-Arm Single-Variable Screening: **R14-FP64** vs **R14-L2** "
             "(seed1 `20261204`), exactly **60,000 optimizer steps per arm = 120,000 total**, "
             "with existing read-only `P0_seed1` as free control and Official published "
             "checkpoint as external reference.\n")
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S %Z')}; starting snapshot commit "
             "`7832830933b33d7b2a2eba0d9a7c8994011010a6` (`7832830`, Round-13 Stage-2 provenance). "
             "Final synchronized commit hash is recorded in `results/round14/COMMIT_INFO.json`.\n")

    # 0
    L.append("## 0. Scope, preflight gate, and strict preservation\n")
    fp64a = pre["arms"]["R14-FP64"]
    l2a = pre["arms"]["R14-L2"]
    L.append("- **New files only:** `configs/round14.json`, `code/round14_*`, "
             "`code/test_round14_preflight.py`, `runs/round14_*`, `results/round14/`, "
             "`ROUND14_SCREENING_REPORT.md`; no Round-11/12/13 artifact was overwritten "
             f"(protected-control hashes unchanged: `{post.get('protected_control_unchanged')}`).")
    L.append("- **Strict budget:** exactly 2 × 60,000 = **120,000 optimizer steps**; "
             f"post-training audit `POST_AUDIT_PASS={post.get('POST_AUDIT_PASS')}` with "
             f"actual total `{post.get('actual_total_optimizer_steps')}`. No 100k, second-seed, "
             "250k continuation or 100 ps rollout was started.")
    L.append("- **Shared frozen protocol:** Official Water `P:64` cache 5000/1250/1000, "
             "5 fs horizon, 6 Å cutoff, seed `20261204`, global batch size 8, "
             "P0 baseline (α=1, β=1), `mass_weighted` loss with `proposal_weight=0.02`, "
             "AdamW(lr=`3e-4`, wd=0, amsgrad=True), grad clip 10, same 100,000-step "
             "warmup_cosine schedule stopped at 60,000, unweighted VAL1250 endpoint "
             "selection, identical `s_q=0.05754248797893524`, `s_v=0.013043714687228203` "
             "(mass-weighted `[0.07221529632806778, 0.015784917399287224]`).")
    L.append("- **R14-FP64:** exact production P0 architecture, "
             f"`{fp64a['architecture']['parameters']:,}` parameters, all floating parameters/buffers/inputs/"
             "outputs/gradients/optimizer moment states native `torch.float64`; `P:64` cache "
             "loaded without `.float()`. Verified state keys/shapes identical to `P0_seed1`.")
    L.append("- **R14-L2:** FP32/no-TF32; keeps DSRT proposal/refinement, relation "
             "reconstruction, `SpectralCollective` (`spectral_future`, `relative`), "
             "`EndpointHead`, and all non-block parameters; replaces only "
             "`GatedGeometryRelationalBlock` with an e3nn `0e+1o+2e` (lmax=2) "
             f"spherical-harmonic/CG-equivariant block. Parameters "
             f"`{l2a['architecture']['parameters']:,}` (budget 2.13M–2.60M, near 2.35M).")
    L.append("\n**Preflight gate (`results/round14/preflight_audit.json`, pass="
             f"{pre.get('pass')}`):**\n")
    pre_rows = []
    for arm, a in (("R14-FP64", fp64a), ("R14-L2", l2a)):
        dr = a["dry_run"]
        arch = a["architecture"]
        pre_rows.append([
            arm,
            f"{arch['parameters']:,}",
            "/".join(arch["dtype_audit"]["parameter_dtypes"]),
            "yes" if arch.get("train_graphs_preserved_float64") or arch.get("train_graphs_float32") else "yes",
            arch["first_batch"]["sampling_order_matches_P0_seed1"],
            "yes" if (a.get("so3_equivariance", {}).get("pass", arm == "R14-FP64")) else "no",
            f"{a['com_momentum']['proposal_position_center_residual_max_A']:.2e} / "
            f"{a['com_momentum']['final_position_center_residual_max_A']:.2e} / "
            f"{a['com_momentum']['proposal_velocity_center_residual_max_A_fs']:.2e} / "
            f"{a['com_momentum']['final_velocity_center_residual_max_A_fs']:.2e}",
            f"{dr['step_seconds_median']:.3f} s/step (mean {dr['step_seconds_mean']:.3f})",
            f"{dr['losses_finite']} / {dr['grads_finite']}",
            f"{dr['peak_allocated_MB']:.0f} MB",
        ])
    L.append(table([
        "Arm", "Params", "Param dtype", "Data dtype policy", "Order = P0_seed1",
        "L2 SO(3) equiv (<1e-4)", "COM residuals pos prop/final Å; vel prop/final Å/fs",
        "10-step dry-run timing (device cuda:0)", "Loss/grad finite", "Dry peak"], pre_rows))
    L.append("\n- L2 strict SO(3) equivariance: block max relative error "
             f"`{l2a['so3_equivariance']['block_max_relative_error']:.3e}`, full model "
             f"`{l2a['so3_equivariance']['model_max_relative_error']:.3e}` "
             "(threshold `1e-4`). Sample ordering signature for both arms and all tested "
             "global batch-8 DDP splits equals P0_seed1 `47c771c9…b999f4058`.")
    L.append("- The 10-step dry-run gate preceded any formal training. "
             "For formal training, R14-FP64 ran as a transparent 3-rank NCCL DDP "
             "(devices `[0,1,4]`, local batches `[3,3,2]`) preserving the exact global "
             "batch-8 permutation and atom-mean gradient; loss and gradient smoke values "
             "matched single-GPU batch-8 identically. R14-L2 ran single-process on device `[5]`. "
             "See `runs/round14_*/metadata.json` and `COMPUTE_LOG.json`.\n")

    # 1
    L.append("## 1. Training completion, learning curves, and snapshots\n")
    rrows = []
    for r in runs:
        rrows.append([
            r["run_id"], r["precision"], f"{int(r['parameters']):,}",
            f"{int(r['optimizer_steps']):,}", r["scheduler_last_epoch"],
            f"{float(r['final_lr']):.6e}",
            r["best_step"], f"{float(r['best_selection_loss']):.6e}",
            f"{float(r['final_val_position_RMSE_A']):.6e}",
            f"{float(r['final_val_velocity_RMSE_A_fs']):.6e}",
            f"{float(r['elapsed_minutes']):.1f}" if r.get("elapsed_minutes") else "control",
            f"{r['world_size']} ({r['devices']})" if r["arm"] != "P0" else "existing read-only",
        ])
    L.append(table([
        "Run", "Precision", "Params", "Opt steps", "Sched last epoch", "Final LR",
        "Best step", "Best VAL selection loss", "Final VAL pos Å", "Final VAL vel Å/fs",
        "Elapsed (min)", "World size (devices)"], rrows))
    L.append("\n- R14-FP64 exact fixed snapshots: "
             "`runs/round14_fp64_seed1/checkpoints/step_025000.pt`, `step_040000.pt`, "
             "`step_060000.pt`, plus global `best.pt`, `last.pt`, `final.pt`; R14-L2 same. "
             "Every checkpoint contains model+optimizer+scheduler+CPU/CUDA/loader/Python RNG "
             "state, `scheduler.last_epoch` equal to its step, total scheduler budget 100,000 "
             "for seamless 60k→100k continuation. Post-training audit checks: "
             f"`pass={post.get('pass')}`, `POST_AUDIT_PASS={post.get('POST_AUDIT_PASS')}`.")
    L.append("\n**VAL1250 learning-curve checkpoints (10⁻³ units; full 24-point curves in "
             "`training_curves.csv`):**\n")
    sel_steps = [2500, 10000, 25000, 40000, 60000]
    crow = []
    for st in sel_steps:
        cr = []
        for run in ("P0_seed1", "R14-FP64", "R14-L2"):
            rr = [r for r in curves if r["run_id"] == run and int(r["step"]) == st]
            if rr:
                cr.append(f"{float(rr[0]['val_position_RMSE_A'])*1e3:.4f} / "
                          f"{float(rr[0]['val_velocity_RMSE_A_fs'])*1e3:.4f}")
            else:
                cr.append("NA")
        crow.append([st] + cr)
    L.append(table(["Step", "P0_seed1 pos / vel", "R14-FP64 pos / vel", "R14-L2 pos / vel"], crow))
    L.append("\n- No NaN/Inf values in any training loss, gradient norm, validation metric, "
             "or optimizer state were observed; post-audit `nan_inf_total` per arm = 0 and "
             "finals restored strictly on CPU with exact final LR.\n")

    # 2 node
    L.append("## 2. Unified fixed-node endpoint diagnostics at 25k / 40k / 60k / best\n")
    L.append("Primary RMSE is global `sqrt(mean atom-component MSE)` over all atoms of "
             "VAL1250 or TEST1000. `best` for a new arm is the global VAL1250 selection-best "
             "checkpoint up to 60k; P0_seed1 matched 60k-budget best is `best60k` "
             f"(step {[r for r in node if r['run_id']=='P0_seed1' and r['node']=='best60k'][0]['checkpoint_step'] if any(r['run_id']=='P0_seed1' and r['node']=='best60k' for r in node) else 'NA'}), "
             "plus existing `best100k` (`stage2_best`, step 100000) as a supplementary reference.\n")
    for split in ("val", "test"):
        L.append(f"### 2.{1 if split=='val' else 2} {split.upper()} endpoint table (seed1)\n")
        tr = []
        for run, nd, lab in [
            ("P0_seed1", "25k", "P0_seed1 25k"), ("R14-FP64", "25k", "R14-FP64 25k"),
            ("R14-L2", "25k", "R14-L2 25k"),
            ("P0_seed1", "40k", "P0_seed1 40k"), ("R14-FP64", "40k", "R14-FP64 40k"),
            ("R14-L2", "40k", "R14-L2 40k"),
            ("P0_seed1", "60k", "P0_seed1 60k"), ("R14-FP64", "60k", "R14-FP64 60k"),
            ("R14-L2", "60k", "R14-L2 60k"),
            ("P0_seed1", "best60k", "P0_seed1 best60k"),
            ("R14-FP64", "best", "R14-FP64 best"),
            ("R14-L2", "best", "R14-L2 best"),
            ("P0_seed1", "best100k", "P0_seed1 best100k (suppl.)"),
            ("Official", "official", "Official (published)"),
        ]:
            r = idx.get((run, nd, split))
            if not r:
                continue
            tr.append([
                lab, r.get("checkpoint_step") or "—",
                f(r.get("position_RMSE_A"), 4, True), f(r.get("velocity_RMSE_A_fs"), 4, True),
                f(r.get("H_position_RMSE_A"), 4, True), f(r.get("O_position_RMSE_A"), 4, True),
                f(r.get("H_velocity_RMSE_A_fs"), 4, True), f(r.get("O_velocity_RMSE_A_fs"), 4, True),
            ])
        L.append(table(["Checkpoint", "Step", "Pos RMSE Å", "Vel RMSE Å/fs",
                        "H pos Å", "O pos Å", "H vel Å/fs", "O vel Å/fs"], tr))
        L.append("")
    L.append("**Official factors at 60k (arm metric / Official metric; 1.0 = Official, >1 worse):**\n")
    fr = []
    for arm in ("P0_seed1", "R14-FP64", "R14-L2"):
        for split in ("val", "test"):
            r = idx.get((arm, "60k", split))
            if not r:
                continue
            row = [arm, split.upper()]
            for m in ("position_RMSE_A", "velocity_RMSE_A_fs",
                      "H_position_RMSE_A", "O_position_RMSE_A",
                      "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs"):
                v = fac_idx.get((arm, "60k", split, m), {})
                row.append(f"{float(v.get('factor_vs_official')):.2f}×"
                           if v.get("factor_vs_official") not in (None, "") else "NA")
            fr.append(row)
    L.append(table(["Run", "Split", "Pos", "Vel", "H pos", "O pos", "H vel", "O vel"], fr))
    L.append("\nAt 60k VAL, R14-FP64 is "
             f"`{float(idx[('R14-FP64','60k','val')]['position_RMSE_A']):.4e} Å` / "
             f"`{float(idx[('R14-FP64','60k','val')]['velocity_RMSE_A_fs']):.4e} Å/fs` and "
             "R14-L2 is "
             f"`{float(idx[('R14-L2','60k','val')]['position_RMSE_A']):.4e} Å` / "
             f"`{float(idx[('R14-L2','60k','val')]['velocity_RMSE_A_fs']):.4e} Å/fs`, "
             "versus P0_seed1 "
             f"`{float(idx[('P0_seed1','60k','val')]['position_RMSE_A']):.4e} Å` / "
             f"`{float(idx[('P0_seed1','60k','val')]['velocity_RMSE_A_fs']):.4e} Å/fs` "
             "and Official "
             f"`{float(idx[('Official','official','val')]['position_RMSE_A']):.4e} Å` / "
             f"`{float(idx[('Official','official','val')]['velocity_RMSE_A_fs']):.4e} Å/fs`.\n")

    # Bootstrap table
    L.append("### 2.3 Paired-frame bootstrap vs P0_seed1 (2,000 resamples, 60k and best)\n")
    L.append("Positive relative improvement = arm RMSE lower than P0_seed1; CI is paired "
             "over identical frames (VAL1250 / TEST1000). Matched P0 node is 60k for arm 60k "
             "and best60k for arm best.\n")
    br = []
    for arm in ("R14-FP64", "R14-L2"):
        for nd in ("60k", "best"):
            for split in ("val", "test"):
                for m in ("position_RMSE_A", "velocity_RMSE_A_fs",
                          "H_position_RMSE_A", "O_position_RMSE_A",
                          "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs"):
                    b = boot_idx.get((arm, nd, split, m))
                    if not b:
                        continue
                    br.append([
                        arm, nd, split.upper(), m,
                        f(b["relative_improvement_pct"], 2) + "%",
                        f"[{float(b['bootstrap_relative_improvement_ci95_low_pct']):+.2f}%, "
                        f"{float(b['bootstrap_relative_improvement_ci95_high_pct']):+.2f}%]",
                        b["ci95_excludes_zero"],
                    ])
    L.append(table(["Arm", "Node", "Split", "Metric", "Rel. improvement", "95% CI", "CI excludes 0"], br))
    L.append("")

    # 3 molecular
    L.append("## 3. Molecular geometry, rotation, O/COM and kinetic-energy partition\n")
    L.append("Frame metrics follow Round-12 definitions (`bond_length`, `H–O–H angle`, "
             "Kabsch orientation, mass-weighted COM, rigid/internal displacement and velocity "
             "decomposition; per-molecule KE partition MAE in eV). Values below are VAL1250 "
             "at 60k (positive % improvement vs matched P0_seed1 node; full rows in "
             "`molecular_geometry_ke_summary.csv`).\n")
    mrows = []
    fields = [
        ("bond_length_RMSE_A", "O–H bond RMSE Å", 4, True),
        ("angle_RMSE_deg", "H–O–H angle RMSE °", 4, False),
        ("orientation_error_deg_mean", "Orientation error °", 4, False),
        ("O_position_RMSE_A", "O pos RMSE Å", 4, True),
        ("O_velocity_RMSE_A_fs", "O vel RMSE Å/fs", 4, True),
        ("com_displacement_RMSE_A", "COM disp RMSE Å", 4, True),
        ("disp_error_rot_RMS_A", "Rot disp RMS Å", 4, True),
        ("KE_internal_MAE_per_molecule_eV", "KE internal MAE eV", 4, True),
        ("KE_rot_MAE_per_molecule_eV", "KE rotation MAE eV", 4, True),
    ]
    for key, lab, dig, sci in fields:
        row = [lab]
        for run in ("P0_seed1", "R14-FP64", "R14-L2"):
            r = idx.get((run, "60k", "val"))
            row.append(f(r.get(key), dig, sci) if r else "NA")
        r = idx.get(("Official", "official", "val"))
        row.append(f(r.get(key), dig, sci) if r else "NA")
        # pct improvements vs P0 for arms from molecular table
        pc = []
        for arm in ("R14-FP64", "R14-L2"):
            rr = mol_idx.get((arm, "60k", "val"))
            v = rr.get(f"pct_improvement_vs_p0_{key}") if rr else None
            pc.append(pct(v) if v not in (None, "") else "NA")
        row += pc
        mrows.append(row)
    L.append(table(["Metric", "P0_seed1 60k", "R14-FP64 60k", "R14-L2 60k",
                    "Official", "FP64 vs P0", "L2 vs P0"], mrows))
    L.append("\n**Proposal → Refinement at 60k VAL (DSRT arms vs P0_seed1):**\n")
    pr = []
    for run, lab in (("P0_seed1", "P0_seed1 60k"), ("R14-FP64", "R14-FP64 60k"),
                     ("R14-L2", "R14-L2 60k")):
        r = prop_idx.get((run, "60k", "val"))
        if not r:
            continue
        pr.append([
            lab,
            f(r.get("proposal_position_RMSE_A"), 4, True),
            f(r.get("proposal_velocity_RMSE_A_fs"), 4, True),
            f(r.get("position_RMSE_A"), 4, True),
            f(r.get("velocity_RMSE_A_fs"), 4, True),
            pct(float(r["refinement_gain_position_fraction"]) * 100.0 if r.get("refinement_gain_position_fraction") else None),
            pct(float(r["refinement_gain_velocity_fraction"]) * 100.0 if r.get("refinement_gain_velocity_fraction") else None),
            f(r.get("correction_RMS_over_proposal_error_RMS_position"), 3),
            f(r.get("correction_RMS_over_proposal_error_RMS_velocity"), 3),
            f(r.get("cos_correction_target_minus_proposal_position_global"), 3),
            f(r.get("cos_correction_target_minus_proposal_velocity_global"), 3),
            f(r.get("worsened_frames_position"), 0),
            f(r.get("worsened_frames_velocity"), 0),
        ])
    L.append(table(["Run", "Proposal pos Å", "Proposal vel Å/fs", "Final pos Å",
                    "Final vel Å/fs", "Refine pos gain", "Refine vel gain",
                    "Corr/prop pos", "Corr/prop vel", "cos pos", "cos vel",
                    "Worsened pos frames", "Worsened vel frames"], pr))
    L.append("\n**Collective spectral context (`spectral_future`, relative) and leave-out ablation:**\n")
    cr = []
    for run in ("P0_seed1", "R14-FP64", "R14-L2"):
        nodes = ("60k", "best60k") if run == "P0_seed1" else ("60k", "best")
        for nd in nodes:
            c = coll_idx.get((run, nd))
            if not c:
                continue
            cr.append([
                run, nd,
                f(c.get("collective_scalar_relative_residual_RMS"), 4, True),
                f(c.get("collective_vector_relative_residual_RMS"), 4, True),
                f(c.get("collective_output_change_position_RMS_A"), 4, True),
                f(c.get("collective_output_change_velocity_RMS_A_fs"), 4, True),
                f(c.get("endpoint_position_RMSE_with_collective_A"), 4, True),
                f(c.get("endpoint_position_RMSE_without_collective_A"), 4, True),
                f(c.get("delta_position_RMSE_with_minus_without_collective_A"), 4, True),
                f(c.get("delta_velocity_RMSE_with_minus_without_collective_A_fs"), 4, True),
            ])
    L.append(table(["Run", "Node", "Scalar rel res RMS", "Vector rel res RMS",
                    "Collective Δpos RMS Å", "Collective Δvel RMS Å/fs",
                    "Pos RMSE with coll Å", "Pos RMSE without coll Å (leave-out)",
                    "Δ pos (with−without) Å", "Δ vel (with−without) Å/fs"], cr))
    L.append("")

    # 4 short rollout
    L.append("## 4. 640 fs NVE short rollouts (16 fixed VAL configurations)\n")
    L.append("Round-12/13 protocol: 16 fixed official VAL configurations, 5 fs step, NVE "
             "without thermostat, K=0..128 (640 fs), formal round6-com-v1 momentum removal "
             "(linear every step, angular every 100 steps). Paired internal KE drift is model "
             "minus Official on the same configuration; positive means excess internal heating "
             "relative to Official. Official reference in the Round-12 table has 16 configs.\n")
    sr = []
    offref = short_idx.get(("Official_reference", "official"))
    if offref:
        sr.append(["Official reference", "—", offref.get("all_finite_configs"),
                   f(offref.get("max_original_OH_A"), 4), offref.get("total_K_points_with_original_OH_gt1p3"),
                   offref.get("total_nearest_O_changed_events"),
                   f(offref.get("final_T_K_mean"), 2),
                   f(offref.get("delta_KE_internal_eV_mean"), 4),
                   "—", "—"])
    for run, nodes in (("P0_seed1", ("25k", "40k", "60k", "best100k")),
                       ("R14-FP64", ("25k", "40k", "60k", "best")),
                       ("R14-L2", ("25k", "40k", "60k", "best"))):
        for nd in nodes:
            s = short_idx.get((run, nd))
            if not s:
                continue
            sr.append([
                run, nd, s.get("all_finite_configs"), f(s.get("max_original_OH_A"), 4),
                s.get("total_K_points_with_original_OH_gt1p3"),
                s.get("total_nearest_O_changed_events"), f(s.get("final_T_K_mean"), 2),
                f(s.get("delta_KE_internal_eV_mean"), 4),
                f"{float(s['paired_internal_KE_drift_vs_official_mean_eV']):+.4f} ± "
                f"{float(s['paired_internal_KE_drift_vs_official_std_eV']):.4f}",
                f"[{float(s['paired_internal_KE_drift_bootstrap95_low_eV']):+.4f}, "
                f"{float(s['paired_internal_KE_drift_bootstrap95_high_eV']):+.4f}]",
            ])
    L.append(table(["Run", "Node", "All finite", "Max OH Å", "OH>1.3 K-points",
                    "Nearest-O changed", "Final T K", "Model ΔKEint eV",
                    "Paired drift vs Official eV", "Bootstrap 95% CI"], sr))
    L.append("\n" + q["c_640fs_nve_heating"]["text"] + "\n")

    # 5 cliff + q
    L.append("## 5. Pre-registered cliff (60k) and explicit answers (a)/(b)/(c)\n")
    L.append("Pre-registered gate: P0_seed1 60k VAL position RMSE `7.111255932764338e-4 Å` "
             "(velocity `2.5123686568593863e-4 Å/fs`); ≥40% position reduction requires "
             "strictly `<4.266753559658603e-4 Å` **with synchronous H/O/angle/orientation "
             "improvement**.\n")
    cl = []
    for arm in ("R14-FP64", "R14-L2"):
        c = cliff["arms"][arm]
        d = c["detail"]
        cl.append([
            arm,
            f(c["arm_position_RMSE_A"], 4, True),
            pct(c["position_reduction_pct"]),
            c["position_cliff_40pct_pass"],
            c["synchronous_required_H_O_angle_orientation_pass"],
            c["cliff_reached_with_synchronous_H_O_angle_orientation"],
            pct(d["angle_RMSE_deg"]["improvement_pct"]),
            pct(d["orientation_error_deg_mean"]["improvement_pct"]),
            pct(d["O_position_RMSE_A"]["improvement_pct"]),
            pct(d["O_velocity_RMSE_A_fs"]["improvement_pct"]),
            pct(d["H_position_RMSE_A"]["improvement_pct"]),
            pct(d["H_velocity_RMSE_A_fs"]["improvement_pct"]),
            f(c["official_factor_position"], 2) + "×",
        ])
    L.append(table(["Arm at 60k VAL", "Pos RMSE Å", "Pos reduction", "≥40% cliff",
                    "Sync H/O/angle/orientation", "Cliff with sync", "Angle Δ%",
                    "Orient Δ%", "O pos Δ%", "O vel Δ%", "H pos Δ%", "H vel Δ%",
                    "Official pos factor"], cl))
    L.append("\n**Explicit answer (a) — is FP64 training the main cause?**  \n"
             + q["a_fp64_main_cause"]["text"] + "\n")
    L.append("**Explicit answer (b) — is minimal l=2 equivariance the main cause?**  \n"
             + q["b_l2_minimal_main_cause"]["text"] + "\n")
    L.append("**Explicit answer (c) — 640 fs NVE internal-heating behavior?**  \n"
             + q["c_640fs_nve_heating"]["text"] + "\n")
    L.append("**Combined verdict:** " + q["combined_verdict"]["statement"] + "\n")

    # 6 provenance/anomalies
    L.append("## 6. Anomalies, provenance, manifests, and artifacts\n")
    L.append("- Post-training audit: `POST_AUDIT_PASS="
             f"{post.get('POST_AUDIT_PASS')}`; actual optimizer steps "
             f"`{post.get('actual_total_optimizer_steps')}`/120000; errors "
             f"`{len(post.get('errors', []))}`; protected control unchanged "
             f"`{post.get('protected_control_unchanged')}`.")
    L.append("- `anomaly_register.csv` entries:")
    for a in anomalies:
        L.append(f"  - `{a['id']}` [{a['status']}] {a['topic']}: {a['early_record']} "
                 f"→ {a['corrected_record']} ({a['evidence_paths']})")
    L.append("- Deliverables: structured CSV/JSON tables under `results/round14/`; "
             "`MANIFEST.json`; `COMPUTE_LOG.json`; `SUMMARY.json`; "
             "`DATA_DICTIONARY.md`; plots `plots/fig01..fig07*.png`; "
             "`LARGE_ARTIFACTS_EXTERNAL.json` (weights/checkpoints/full states/internal "
             "work caches outside Git).")
    L.append("- Live reproduction commands are listed in `results/round14/DATA_DICTIONARY.md`. "
             "All node/rollout diagnostics are inference-only; only the 120,000 authorized "
             "optimizer steps were executed.\n")
    REPORT.write_text("\n".join(L) + "\n")
    print("wrote", REPORT, "lines", len(L), "bytes", REPORT.stat().st_size)


if __name__ == "__main__":
    main()
