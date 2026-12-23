"""Build Round-14 plots, compute log, anomaly register, data dictionary,
large-artifact external registry, manifest and summary.

Run after round14_aggregate.py and after the report exists (report is hashed
in MANIFEST.json).  Writes only under results/round14/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R

ROOT = R.ROOT
OUT = R.OUT
PLOTS = OUT / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def sha(p: Path):
    return R.sha256_file(p)


def rows(name):
    p = OUT / name
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except Exception:
        return np.nan


def load_json(p):
    return json.loads(Path(p).read_text())


def build_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    colors = {"R14-FP64": "#1f77b4", "R14-L2": "#d62728",
              "P0_seed1": "#7f7f7f", "P0": "#7f7f7f"}
    curves = rows("training_curves.csv")
    if curves:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
        specs = [
            ("val_position_RMSE_A", "VAL position RMSE (Å)"),
            ("val_velocity_RMSE_A_fs", "VAL velocity RMSE (Å/fs)"),
            ("val_H_position_RMSE_A", "VAL H position RMSE (Å)"),
            ("val_O_position_RMSE_A", "VAL O position RMSE (Å)"),
        ]
        for ax, (key, ylab) in zip(axes.flatten(), specs):
            for run in ("P0_seed1", "R14-FP64", "R14-L2"):
                rs = [r for r in curves if r["run_id"] == run]
                rs.sort(key=lambda r: int(r["step"]))
                if not rs:
                    continue
                ax.plot([int(r["step"]) for r in rs],
                        [fnum(r[key]) for r in rs],
                        color=colors.get(run, "#000000"), marker="o", ms=2.2,
                        lw=1.4, label=run)
            ax.set_yscale("log")
            ax.set_xlabel("optimizer step")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("Round 14 screening: VAL1250 training curves to 60k")
        fig.tight_layout()
        p = PLOTS / "fig01_training_curves_60k.png"
        fig.savefig(p, dpi=170); plt.close(fig)
        made.append(p)

    node = rows("node_endpoint_summary.csv")
    if node:
        def node_row(run, nd, split="val"):
            for r in node:
                if r["run_id"] == run and r["node"] == nd and r["split"] == split:
                    return r
            return None
        entries = [
            ("P0_seed1", "60k", "P0_seed1 60k"),
            ("R14-FP64", "60k", "R14-FP64 60k"),
            ("R14-L2", "60k", "R14-L2 60k"),
            ("Official", "official", "Official"),
        ]
        metrics = [
            ("position_RMSE_A", "pos RMSE Å"),
            ("velocity_RMSE_A_fs", "vel RMSE Å/fs"),
            ("H_position_RMSE_A", "H pos Å"),
            ("O_position_RMSE_A", "O pos Å"),
            ("H_velocity_RMSE_A_fs", "H vel Å/fs"),
            ("O_velocity_RMSE_A_fs", "O vel Å/fs"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        x = np.arange(len(entries)); w = 0.38
        for ax, (m, title) in zip(axes.flatten(), metrics):
            vals = []
            for run, nd, lab in entries:
                r = node_row(run, nd)
                vals.append(fnum(r[m]) if r else np.nan)
            ax.bar(x, vals, color=[colors.get(e[0], "#2ca02c") for e in entries])
            ax.set_xticks(x)
            ax.set_xticklabels([e[2] for e in entries], rotation=20, ha="right", fontsize=7)
            ax.set_title(title)
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Round 14: 60k VAL1250 endpoint metrics vs P0_seed1 and Official")
        fig.tight_layout()
        p = PLOTS / "fig02_node_endpoint_60k_val.png"
        fig.savefig(p, dpi=170); plt.close(fig)
        made.append(p)

        cliff = load_json(OUT / "cliff_evaluation.json")
        fig, ax = plt.subplots(figsize=(8, 4.4))
        labels = ["P0_seed1 60k", "R14-FP64 60k", "R14-L2 60k", "Official"]
        vals = []
        for run, nd, lab in entries:
            r = node_row(run, nd)
            vals.append(fnum(r["position_RMSE_A"]) if r else np.nan)
        ax.bar(labels, vals, color=[colors.get(e[0], "#2ca02c") for e in entries], alpha=0.85)
        ax.axhline(float(cliff["pre_registered"]["target_val_position_RMSE_A_strictly_below"]),
                   color="red", ls="--", lw=1.2,
                   label=f"40% cliff threshold ({cliff['pre_registered']['target_val_position_RMSE_A_strictly_below']:.3e} Å)")
        ax.set_ylabel("VAL1250 position RMSE (Å)")
        ax.set_title("Pre-registered 60k position cliff gate")
        ax.legend(fontsize=7.5)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p = PLOTS / "fig03_pre_registered_cliff_60k.png"
        fig.savefig(p, dpi=170); plt.close(fig)
        made.append(p)

    mol = rows("molecular_geometry_ke_summary.csv")
    if mol:
        mfields = [
            ("angle_RMSE_deg", "HOH angle"),
            ("orientation_error_deg_mean", "orientation"),
            ("O_position_RMSE_A", "O position"),
            ("O_velocity_RMSE_A_fs", "O velocity"),
            ("com_displacement_RMSE_A", "COM disp"),
            ("disp_error_rot_RMS_A", "rot disp"),
            ("KE_internal_MAE_per_molecule_eV", "KE int MAE"),
            ("KE_rot_MAE_per_molecule_eV", "KE rot MAE"),
        ]
        fig, ax = plt.subplots(figsize=(12, 4.8))
        xs = np.arange(len(mfields)); w = 0.36
        for i, arm in enumerate(["R14-FP64", "R14-L2"]):
            r = [x for x in mol if x["run_id"] == arm and x["node"] == "60k" and x["split"] == "val"]
            if not r:
                continue
            r = r[0]
            vals = [fnum(r.get(f"pct_improvement_vs_p0_{k}")) for k, _ in mfields]
            ax.bar(xs + (i - 0.5) * w, vals, w, label=arm, color=colors[arm], alpha=0.85)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xs); ax.set_xticklabels([x[1] for x in mfields], rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("improvement vs P0_seed1 matched node (%)")
        ax.set_title("60k VAL1250 molecular geometry / rotation / KE focus (positive = better)")
        ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p = PLOTS / "fig04_molecular_focus_60k.png"
        fig.savefig(p, dpi=170); plt.close(fig)
        made.append(p)

    boot = rows("paired_bootstrap_vs_p0_seed1.csv")
    if boot:
        metrics = [("position_RMSE_A", "pos"), ("velocity_RMSE_A_fs", "vel"),
                   ("H_position_RMSE_A", "H pos"), ("O_position_RMSE_A", "O pos"),
                   ("H_velocity_RMSE_A_fs", "H vel"), ("O_velocity_RMSE_A_fs", "O vel")]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        for ax, split in zip(axes, ["val", "test"]):
            xs = np.arange(len(metrics)); w = 0.35
            for i, arm in enumerate(["R14-FP64", "R14-L2"]):
                vals = []; lo = []; hi = []
                for mk, _ in metrics:
                    rs = [r for r in boot if r["arm"] == arm and r["node"] == "60k"
                          and r["split"] == split and r["metric"] == mk]
                    if not rs:
                        vals.append(np.nan); lo.append(0); hi.append(0); continue
                    r = rs[0]
                    v = fnum(r["relative_improvement_pct"])
                    vals.append(v)
                    lo.append(max(0.0, v - fnum(r["bootstrap_relative_improvement_ci95_low_pct"])))
                    hi.append(max(0.0, fnum(r["bootstrap_relative_improvement_ci95_high_pct"]) - v))
                ax.bar(xs + (i - 0.5) * w, vals, w, yerr=[lo, hi], capsize=2,
                       label=arm, color=colors[arm], alpha=0.85)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(xs); ax.set_xticklabels([m[1] for m in metrics], fontsize=7)
            ax.set_ylabel("paired-frame improvement vs P0_seed1 (%)")
            ax.set_title(f"60k {split.upper()} (2000-rep paired bootstrap)")
            ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p = PLOTS / "fig05_bootstrap_60k_vs_p0.png"
        fig.savefig(p, dpi=170); plt.close(fig)
        made.append(p)

    coll = rows("node_collective_summary.csv")
    if coll:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        for ax, key, title in [
            (axes[0], "collective_scalar_relative_residual_RMS", "Collective scalar relative residual RMS"),
            (axes[1], "delta_position_RMSE_with_minus_without_collective_A",
             "Leave-out collective Δ position RMSE (Å)")]:
            labels = []
            for arm in ["P0_seed1", "R14-FP64", "R14-L2"]:
                nodes = (["25k", "40k", "60k", "best"] if arm != "P0_seed1"
                         else ["25k", "40k", "60k", "best60k"])
                for nd in nodes:
                    rs = [r for r in coll if r["run_id"] == arm and r["node"] == nd]
                    if not rs:
                        continue
                    r = rs[0]
                    labels.append(f"{arm.replace('P0_seed1','P0')} {nd}")
                    val = fnum(r.get(key))
                    ax.bar(len(labels) - 1, val, color=colors.get(arm, "#2ca02c"), alpha=0.8)
            ax.set_xticks(np.arange(len(labels)))
            ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=6)
            ax.axhline(0, color="k", lw=0.7)
            ax.set_title(title); ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p = PLOTS / "fig06_collective_residual_leave_out.png"
        fig.savefig(p, dpi=170); plt.close(fig)
        made.append(p)

    short = rows("short_rollout_model_summary.csv")
    if short:
        fig, ax = plt.subplots(figsize=(11, 4.6))
        runs = [("P0_seed1", "60k", "P0_seed1 60k"),
                ("R14-FP64", "60k", "R14-FP64 60k"),
                ("R14-L2", "60k", "R14-L2 60k"),
                ("R14-FP64", "best", "R14-FP64 best"),
                ("R14-L2", "best", "R14-L2 best")]
        vals = []; errs = []; labs = []
        for run, nd, lab in runs:
            rs = [r for r in short if r["run_id"] == run and r["node"] == nd]
            if not rs:
                continue
            r = rs[0]
            vals.append(fnum(r["paired_internal_KE_drift_vs_official_mean_eV"]))
            errs.append(fnum(r["paired_internal_KE_drift_vs_official_std_eV"]))
            labs.append(lab)
        ax.bar(np.arange(len(labs)), vals, yerr=errs, capsize=3,
               color=[colors.get(x, "#2ca02c") for x in
                      ["P0_seed1", "R14-FP64", "R14-L2", "R14-FP64", "R14-L2"]][:len(labs)],
               alpha=0.85)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(len(labs)))
        ax.set_xticklabels(labs, rotation=20, ha="right", fontsize=7)
        ax.set_ylabel("paired final internal KE drift vs Official (eV)")
        ax.set_title("640 fs NVE (16 fixed VAL configs): paired internal KE drift")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p = PLOTS / "fig07_short_rollout_640fs_ke.png"
        fig.savefig(p, dpi=170); plt.close(fig)
        made.append(p)
    return [str(p.relative_to(ROOT)) for p in made]


def build_compute_log(plot_files):
    cfg = R.load_config()
    runs = {}
    for arm in R.ARM_ORDER:
        paths = R.arm_paths(arm, cfg)
        comp = load_json(paths["complete"])
        meta = load_json(paths["metadata"])
        pre = load_json(OUT / "preflight_audit.json")
        runs[arm] = {
            "optimizer_steps": comp["optimizer_steps"],
            "expected_optimizer_steps": R.STOP_STEP,
            "scheduler_total_steps": comp["scheduler_total_steps"],
            "final_lr": comp["final_lr"],
            "elapsed_seconds": comp["elapsed_seconds"],
            "elapsed_minutes": comp["elapsed_minutes"],
            "world_size": meta["ddp"]["world_size"],
            "devices": meta["ddp"]["devices"],
            "local_batch_sizes": meta["ddp"]["local_batch_sizes"],
            "gpu_name": meta["gpu_name"],
            "precision": meta["precision"],
            "dry_run_step_seconds_median": pre["arms"][arm]["dry_run"]["step_seconds_median"],
            "dry_run_step_seconds_mean": pre["arms"][arm]["dry_run"]["step_seconds_mean"],
            "dry_run_peak_allocated_MB": pre["arms"][arm]["dry_run"]["peak_allocated_MB"],
        }
    node = rows("node_endpoint_summary.csv")
    eval_seconds_by_run = {}
    for r in node:
        key = f"{r['run_id']}::{r['node']}::{r['split']}"
        eval_seconds_by_run[key] = fnum(r.get("eval_seconds"))
    short_done = []
    for p in sorted((OUT / "_short_work").glob("*__short_done.json")):
        d = load_json(p)
        short_done.append({"file": p.name, "elapsed_seconds": d.get("elapsed_seconds"),
                           "checkpoint_step": d.get("checkpoint_step")})
    gpu_now = []
    try:
        gpu_now = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader"], text=True).strip().splitlines()
    except Exception as ex:
        gpu_now = [str(ex)]
    compute = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "round": 14,
        "kind": "two-arm_single-variable_screening_seed1",
        "total_optimizer_steps": 120000,
        "budget_breakdown": {arm: 60000 for arm in R.ARM_ORDER},
        "arms": runs,
        "new_files_only": True,
        "protected_control": "P0_seed1 existing Round-13 checkpoints read-only",
        "training_protocol": {
            "seed": R.SEED, "batch_size_global": R.BATCH_SIZE,
            "precision": {"R14-FP64": "native float64 end-to-end",
                          "R14-L2": "native float32, no TF32/AMP"},
            "loss": "mass_weighted, proposal_weight=0.02",
            "optimizer": "AdamW(lr=3e-4, wd=0, amsgrad=True), clip=10",
            "scheduler": "warmup_cosine total=100000, stop=60000",
            "eval_every": R.EVAL_EVERY, "snapshots": R.SNAPSHOT_STEPS,
        },
        "node_evaluations": {
            "new_arms": {"nodes": ["25k", "40k", "60k", "best"],
                         "splits": ["val1250", "test1000"]},
            "control_P0_seed1": {"nodes": ["25k", "40k", "60k", "best60k", "best100k"]},
            "reference": ["Official"],
            "eval_seconds_by_run_node_split": eval_seconds_by_run,
            "bootstrap_reps": 2000,
        },
        "short_rollouts": {
            "protocol": "16 fixed VAL configs, NVE, 5 fs, K=0..128 (640 fs), formal round6-com-v1 momentum removal",
            "new_arm_nodes": 8, "configs_per_node": 16,
            "completed_short_work": short_done,
        },
        "plots": plot_files,
        "gpu_state_now": gpu_now,
        "notes": [
            "R14-FP64 training used transparent 3-rank NCCL data parallelism with identical global batch size 8 and exact global block-8 permutation; per-step loss/gradient matched single-GPU exactly in smoke verification.",
            "All endpoint/molecular/rollout evaluations are inference-only.",
            "No optimizer steps beyond 120,000; no 100k/second-seed/100ps rollouts were started.",
        ],
    }
    R.write_json(OUT / "COMPUTE_LOG.json", compute)
    return compute


def build_anomaly_register():
    entries = []
    cfg = R.load_config()
    for arm in R.ARM_ORDER:
        paths = R.arm_paths(arm, cfg)
        if not paths["curve"].exists():
            continue
        lines = [json.loads(x) for x in paths["curve"].read_text().splitlines() if x.strip()]
        nan_inf = int(sum(int(r["grad_stats"]["nan_inf_count"]) for r in lines))
        skipped = int(sum(int(r["grad_stats"]["skipped_steps"]) for r in lines))
        if nan_inf or skipped:
            entries.append({
                "id": f"R14-{arm}-NaN",
                "stage": "training", "topic": "Non-finite gradient/skipped step",
                "early_record": f"nan_inf_count={nan_inf}, skipped_steps={skipped}",
                "corrected_record": "Retained in logs; audit requires exact optimizer steps.",
                "evidence_paths": str(paths["curve"]),
                "status": "OBSERVED", "excluded_assets": "none"})
        log = paths["run_dir"].parent / f"{paths['run_dir'].name}.stdout.log"
        if log.exists():
            txt = log.read_text(errors="ignore")
            summary_bug = ("Unknown format code 'd' for object of type 'str'" in txt) and (
                paths["complete"].exists() and load_json(paths["complete"]).get("finalized_recovery"))
            if summary_bug:
                entries.append({
                    "id": "R14-A1-completion-summary",
                    "stage": "post_completion_summary",
                    "topic": f"{arm} completion summary hash line formatting bug after all 60,000 steps/artifacts",
                    "early_record": "Formal training finished 60,000 steps and wrote last.pt/final.pt/best.pt/25k/40k/60k snapshots, then raised ValueError formatting a string snapshot key while assembling the final JSON summary (before training_complete.json/status update).",
                    "corrected_record": "round14_train.py fixed; read-only round14_finalize_completed.py verified exact final payload state/LR/curve/snapshots and wrote training_complete.json/status.json with zero additional optimizer/backward steps. All hashes/artifacts intact.",
                    "evidence_paths": f"{log}; runs/{paths['run_dir'].name}/training_complete.json; code/round14_finalize_completed.py",
                    "status": "CORRECTED_POST_COMPLETION", "excluded_assets": "none"})
            for marker, mstatus in (("OutOfMemory", "OOM"), ("nonfinite_gradient", "NONFINITE")):
                if marker in txt:
                    entries.append({
                        "id": f"R14-{arm}-{marker}",
                        "stage": "training", "topic": f"Log marker {marker}",
                        "early_record": "Present in training stdout log.",
                        "corrected_record": "Check training_complete/post-training audit; verify exact steps and finite state.",
                        "evidence_paths": str(log),
                        "status": mstatus, "excluded_assets": "none"})
            if "Traceback" in txt and not summary_bug:
                entries.append({
                    "id": f"R14-{arm}-Traceback",
                    "stage": "training", "topic": "Log marker Traceback",
                    "early_record": "Present in training stdout log.",
                    "corrected_record": "Check training_complete/post-training audit; verify exact steps and finite state.",
                    "evidence_paths": str(log),
                    "status": "ERROR", "excluded_assets": "none"})
    # Shared-GPU contention / DDP note if FP64 world_size>1
    meta64 = load_json(R.ROOT / "runs/round14_fp64_seed1/metadata.json")
    if int(meta64["ddp"]["world_size"]) > 1:
        entries.append({
            "id": "R14-01",
            "stage": "training_environment",
            "topic": "FP64 arm executed as transparent multi-GPU DDP (global batch 8 preserved)",
            "early_record": "Single-process FP64 on shared GPUs measured ~2.4 s/step (~40 h for 60k); formal run used 3 ranks with contiguous global batch-8 slices on devices [0,1,4].",
            "corrected_record": "Sampling signature of global batch-8 matched P0_seed1 exactly; DDP gradient averaging with rank loss weights equals exact global batch-8 gradient; strict 60,000 optimizer steps logged; no protocol variable changed.",
            "evidence_paths": "results/round14/preflight_audit.json; runs/round14_fp64_seed1/metadata.json; results/round14/post_training_audit.json",
            "status": "TRANSPARENT_IMPLEMENTATION_NOTE",
            "excluded_assets": "none",
        })
    eval_off = OUT / "_work/eval/Official__official__test_summary.json"
    if eval_off.exists():
        entries.append({
            "id": "R14-A2-official-eval-retry",
            "stage": "inference_eval",
            "topic": "Official FP64 evaluation first attempt OOM on densely occupied shared GPU",
            "early_record": "Official VAL output written but TEST forward hit CUDA OOM on device 5 (26.9 GiB process, 6.5 GiB free while other jobs held GPU memory); eval chain stopped after L2/P0 evaluations completed.",
            "corrected_record": "Reran Official-only evaluation with PYTORCH_CUDA_ALLOC_CONF=expandable_segments on free device cuda:4; completed VAL+TEST natively in FP64 with 0 errors and metrics reproduced (VAL pos 1.0333e-4 Å / vel 5.0445e-5 Å/fs; TEST pos 1.0033e-4 Å / vel 5.0445e-5 Å/fs). No model/checkpoint change.",
            "evidence_paths": "runs/round14_eval_official.log; results/round14/_work/eval/Official__official__val_summary.json; results/round14/_work/eval/Official__official__test_summary.json",
            "status": "RETRIED_SUCCESSFULLY",
            "excluded_assets": "none",
        })
    cfg_short = load_json(OUT / "short_rollout_model_summary.json") if (OUT / "short_rollout_model_summary.json").exists() else []
    bad_short = [r for r in cfg_short if not r.get("all_finite_configs", True) or int(r.get("n_failed_configs", 0)) > 0]
    if bad_short:
        entries.append({
            "id": "R14-SHORT-01", "stage": "640fs_nve", "topic": "Non-finite/failed rollout config",
            "early_record": f"{len(bad_short)} model-node summaries contain failed configs.",
            "corrected_record": "Reported explicitly in short_rollout_model_summary.csv.",
            "evidence_paths": "results/round14/short_rollout_model_summary.csv",
            "status": "OBSERVED", "excluded_assets": "none"})
    if not entries:
        entries.append({
            "id": "R14-00", "stage": "all", "topic": "No numerical/training anomalies",
            "early_record": "No NaN/Inf, skipped optimizer steps, OOM, missing snapshot, or failed rollout config in formal audits.",
            "corrected_record": "Exact 120,000 optimizer steps completed; post-training audit pass.",
            "evidence_paths": "results/round14/post_training_audit.json",
            "status": "CLEAN", "excluded_assets": "none"})
    fields = ["id", "stage", "topic", "early_record", "corrected_record",
              "evidence_paths", "status", "excluded_assets"]
    with open(OUT / "anomaly_register.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(entries)
    R.write_json(OUT / "anomaly_register.json", entries)
    return entries


def build_large_and_manifest(plot_files):
    large = []
    for root in [R.ROOT / "runs"]:
        for p in sorted(root.glob("round14_*")):
            if p.is_file():
                large.append({"path": str(p.relative_to(ROOT)), "size_bytes": p.stat().st_size,
                              "sha256": sha(p), "reason": "Round-14 training stdout log (outside Git)"})
            elif p.is_dir():
                for q in sorted(p.rglob("*")):
                    if q.is_file():
                        large.append({"path": str(q.relative_to(ROOT)), "size_bytes": q.stat().st_size,
                                      "sha256": sha(q), "reason": "Round-14 weight/checkpoint/full-state (outside Git)"})
    for sub, reason in [("_work", "internal per-frame/work cache"),
                        ("_short_work", "internal short-rollout work cache")]:
        for q in sorted((OUT / sub).rglob("*")):
            if q.is_file():
                large.append({"path": str(q.relative_to(ROOT)), "size_bytes": q.stat().st_size,
                              "sha256": sha(q), "reason": reason})
    # any result file >50MB treated external too
    for q in sorted(OUT.rglob("*")):
        if q.is_file() and q.stat().st_size > 50 * 1024 * 1024 and not str(q.relative_to(OUT)).startswith(("_work/", "_short_work/")):
            large.append({"path": str(q.relative_to(ROOT)), "size_bytes": q.stat().st_size,
                          "sha256": sha(q), "reason": "size>50MB external artifact"})
    large_obj = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "round": 14,
        "note": "Round-14 weights/checkpoints/full training states, internal work caches and stdout logs remain outside Git. Prior Round-11/12/13 large-artifact registries are unchanged.",
        "experiment_root": str(ROOT),
        "excluded_from_git": large,
        "excluded_count": len(large),
        "excluded_total_bytes": sum(x["size_bytes"] for x in large),
        "excluded_total_GiB": sum(x["size_bytes"] for x in large) / 1024 ** 3,
        "weight_checkpoint_count": sum(1 for x in large if x["path"].startswith("runs/")),
        "weight_checkpoint_total_GiB": sum(x["size_bytes"] for x in large if x["path"].startswith("runs/")) / 1024 ** 3,
    }
    R.write_json(OUT / "LARGE_ARTIFACTS_EXTERNAL.json", large_obj)

    files = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(OUT))
        if rel.startswith(("_work/", "_short_work/")) or rel in ("MANIFEST.json", "LARGE_ARTIFACTS_EXTERNAL.json"):
            continue
        if p.stat().st_size > 50 * 1024 * 1024:
            continue
        files.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha(p)})
    reports = {}
    for p in sorted(ROOT.glob("ROUND14*.md")):
        reports[p.name] = {"size_bytes": p.stat().st_size, "sha256": sha(p)}
    code_files = {}
    for pat in ("code/round14_*.py", "code/test_round14_preflight.py", "configs/round14.json"):
        for p in sorted(ROOT.glob(pat)):
            code_files[str(p.relative_to(ROOT))] = {
                "size_bytes": p.stat().st_size, "sha256": sha(p)}
    manifest = {
        "round": 14,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": "R14-FP64 vs R14-L2 single-variable screening at seed1, 60,000 steps each; P0_seed1 read-only control",
        "preflight_gate": {"path": "results/round14/preflight_audit.json",
                           "sha256": sha(OUT / "preflight_audit.json")},
        "post_training_audit": {"path": "results/round14/post_training_audit.json",
                                "sha256": sha(OUT / "post_training_audit.json")},
        "training_protocol": {
            "seed": R.SEED, "steps_per_arm": R.STOP_STEP,
            "total_optimizer_steps": 120000, "batch_size": R.BATCH_SIZE,
            "scheduler_total_steps": R.TOTAL_SCHEDULER_STEPS,
        },
        "reports": reports, "code_and_config": code_files,
        "results_files": files,
        "large_excluded": ["runs/round14_* weights/checkpoints/logs", "results/round14/_work", "results/round14/_short_work"],
        "large_artifacts_registry": "results/round14/LARGE_ARTIFACTS_EXTERNAL.json",
    }
    R.write_json(OUT / "MANIFEST.json", manifest)
    return manifest, large_obj


def build_data_dictionary():
    text = """# ROUND-14 DATA DICTIONARY

All new Round-14 files live under `configs/round14.json`,
`code/round14_*`, `code/test_round14_preflight.py`, `runs/round14_*`,
`results/round14/`, and `ROUND14_SCREENING_REPORT.md`.  Round-11/12/13 files
are read-only.  Primary endpoint RMSE is global `sqrt(mean atom-component MSE)`.

## Core result tables
- `training_curves.csv/.json`: R14-FP64, R14-L2 (24 VAL1250 points each, 2.5k–60k) and read-only P0_seed1 control up to 60k; total/H/O Pos+Vel RMSE, loss, grad norm mean/p95/max, NaN/Inf, LR.
- `run_summary.csv/.json`: per-arm protocol/dtype/parameter/step/best/final metrics/timing/DDP provenance.
- `node_endpoint_summary.csv/.json`: all evaluated checkpoints × VAL1250/TEST1000: total/H/O Position+Velocity RMSE, molecular geometry, Proposal/Refinement, KE MAE.
- `official_factors.csv/.json`: every core metric value divided by Official (and % change).
- `molecular_geometry_ke_summary.csv/.json`: focused bond/angle/orientation/COM/rotation/O/COM/KE-partition fields and % improvement vs matched P0_seed1 node.
- `proposal_refinement_summary.csv/.json`: proposal endpoint, refinement gain, correction RMS/cosine and worsened frames.
- `node_collective_summary.csv/.json`: collective scalar/vector residual RMS, output changes, and leave-collective-out endpoint RMSE change.
- `paired_bootstrap_vs_p0_seed1.csv/.json`, `paired_bootstrap_summary.csv`: 2000-rep paired-frame bootstrap CIs for each new arm/node/split/metric vs P0_seed1 same-budget node (`best` vs P0 `best60k`).
- `paired_bootstrap_vs_official.csv/.json`: supplemental paired-frame bootstrap vs Official.
- `cliff_evaluation.json/.csv`: pre-registered 60k VAL cliff (`P0_seed1` 7.111e-4 Å pos / 2.512e-4 Å/fs vel; ≥40% position reduction requires <4.2668e-4 Å) and synchronous H/O/angle/orientation checks.
- `q_answers.json`: explicit answers to (a) FP64 main cause, (b) minimal l=2 main cause, (c) 640 fs NVE internal heating behavior.
- `short_rollout_config_summary.csv`, `paired_internal_KE_by_config.csv`, `short_rollout_model_summary.csv/.json`: 640 fs NVE 16 fixed VAL configurations (K=0..128, 5 fs), finite/topology/max OH/final T and paired internal KE drift/delta vs Official.
- `plots/fig01..fig07*.png`: training curves, 60k endpoint comparison, cliff threshold, molecular focus, bootstrap CIs, collective leave-out, 640 fs internal KE drift.

## Provenance / gates
- `preflight_audit.json`: zero-training gate (FP64 params/dtypes/order; L2 budget/equivariance/COM/momentum; 10-step dry runs).
- `post_training_audit.json`: read-only strict 120,000 steps, full resumable state, dtype and protected-control audit; contains `POST_AUDIT_PASS`.
- `MANIFEST.json`, `COMPUTE_LOG.json`, `SUMMARY.json`, `anomaly_register.csv/.json`, `DATA_DICTIONARY.md`.
- `LARGE_ARTIFACTS_EXTERNAL.json`: Round-14 weights/checkpoints/internal work caches/logs kept outside Git with size/SHA-256.
- `_work/eval/` per-frame gz CSVs and `_short_work/` rollout caches are internal work caches (outside Git).

## Reproduction commands
```
python code/test_round14_preflight.py --device cuda:0 --steps 10
python code/round14_train.py --arm R14-FP64 --devices 0,1,4
python code/round14_train.py --arm R14-L2 --devices 5
python code/round14_eval.py --arm all --device cuda:0
python code/round14_short_rollouts.py --arm R14-FP64 --device cuda:0
python code/round14_short_rollouts.py --arm R14-L2 --device cuda:0
python code/round14_aggregate.py
python code/round14_post_audit.py
python code/round14_build_outputs.py
```
"""
    (OUT / "DATA_DICTIONARY.md").write_text(text)


def build_summary(plot_files, anomalies, compute, manifest):
    q = load_json(OUT / "q_answers.json")
    runs = rows("run_summary.csv")
    node = rows("node_endpoint_summary.csv")
    cliff = load_json(OUT / "cliff_evaluation.json")
    summary = {
        "round": 14,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "completed",
        "total_optimizer_steps": int(compute["total_optimizer_steps"]),
        "arms_completed": {r["run_id"]: {"optimizer_steps": r["optimizer_steps"],
                                         "best_step": r["best_step"],
                                         "best_selection_loss": r["best_selection_loss"],
                                         "final_val_position_RMSE_A": r["final_val_position_RMSE_A"],
                                         "final_val_velocity_RMSE_A_fs": r["final_val_velocity_RMSE_A_fs"]}
                            for r in runs},
        "preflight_pass": load_json(OUT / "preflight_audit.json").get("pass"),
        "post_training_audit_pass": load_json(OUT / "post_training_audit.json").get("POST_AUDIT_PASS"),
        "cliff_any_arm": cliff["any_arm_reaches_cliff"],
        "cliff_by_arm": {arm: {
            "position_reduction_pct": d.get("position_reduction_pct"),
            "cliff_reached": d.get("cliff_reached_with_synchronous_H_O_angle_orientation"),
            "synchronous_required_pass": d.get("synchronous_required_H_O_angle_orientation_pass"),
            "official_factor_position": d.get("official_factor_position"),
            "official_factor_velocity": d.get("official_factor_velocity"),
        } for arm, d in cliff["arms"].items()},
        "answers": {
            "a_fp64_main_cause": q["a_fp64_main_cause"]["answer_code"],
            "b_l2_minimal_main_cause": q["b_l2_minimal_main_cause"]["answer_code"],
            "c_heating_text": q["c_640fs_nve_heating"]["text"],
        },
        "plots": plot_files,
        "anomalies_count": len(anomalies),
        "manifest_files": len(manifest["results_files"]),
    }
    R.write_json(OUT / "SUMMARY.json", summary)
    return summary


def main():
    plots = build_plots()
    compute = build_compute_log(plots)
    anomalies = build_anomaly_register()
    build_data_dictionary()
    # report hashes must exist before manifest; if report missing, warn and continue
    report = ROOT / "ROUND14_SCREENING_REPORT.md"
    if not report.exists():
        print("[build] WARNING missing ROUND14_SCREENING_REPORT.md before MANIFEST")
    manifest, large = build_large_and_manifest(plots)
    summary = build_summary(plots, anomalies, compute, manifest)
    # SUMMARY.json is written after summary construction; regenerate manifest
    # so its hash covers the final SUMMARY.json bytes.
    manifest, large = build_large_and_manifest(plots)
    print(json.dumps({
        "plots": len(plots), "anomalies": len(anomalies),
        "large_excluded": large["excluded_count"],
        "large_GiB": large["excluded_total_GiB"],
        "manifest_files": len(manifest["results_files"]),
        "summary": summary["status"],
        "post_audit_pass": summary["post_training_audit_pass"],
    }, indent=2))


if __name__ == "__main__":
    main()
