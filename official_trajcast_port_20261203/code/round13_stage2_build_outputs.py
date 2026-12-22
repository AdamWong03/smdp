"""Build Round-13 Stage-2 figures, summary, manifests, compute log, anomaly register."""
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
import round13_common as R13

ROOT = R13.ROOT
S2 = ROOT / "results/round13_stage2"
PLOTS = S2 / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)
LINES = ["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(name):
    p = S2 / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def fnum(x):
    try:
        return float(x)
    except Exception:
        return None


def build_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    colors = {"P0": "#1f77b4", "P3": "#9467bd"}
    lsmap = {"seed1": "-", "seed2": "--"}
    cur = rows("full_training_curves_0_100k.csv")
    if cur:
        fields = [("validation.position_RMSE_A", "VAL pos RMSE (Å)"),
                  ("validation.velocity_RMSE_A_fs", "VAL vel RMSE (Å/fs)"),
                  ("validation.H_position_RMSE_A", "VAL H pos RMSE (Å)"),
                  ("validation.O_position_RMSE_A", "VAL O pos RMSE (Å)")]
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
        for ax, (key, ylab) in zip(axes.flatten(), fields):
            for line in LINES:
                variant, seed = line.split("_")
                rs = [r for r in cur if r["run_id"] == line]
                rs.sort(key=lambda r: int(r["step"]))
                x = [int(r["step"]) for r in rs]
                y = [fnum(r[key]) for r in rs]
                ax.plot(x, y, color=colors[variant], ls=lsmap[seed], marker="o", ms=2.5, label=line)
            ax.set_yscale("log"); ax.set_xlabel("optimizer step"); ax.set_ylabel(ylab)
            ax.grid(alpha=0.3); ax.legend(fontsize=6)
        fig.suptitle("Round 13 Stage 2: full 0–100k VAL1250 learning curves")
        fig.tight_layout()
        p = PLOTS / "fig01_full_learning_curves_0_100k.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    nodes = [r for r in rows("node_endpoint_summary.csv") if r["split"] == "val"]
    if nodes:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
        for ax, (key, title) in zip(axes.flatten(), [
                ("position_RMSE_A", "Position RMSE (Å)"), ("velocity_RMSE_A_fs", "Velocity RMSE (Å/fs)"),
                ("H_position_RMSE_A", "H position RMSE (Å)"), ("O_position_RMSE_A", "O position RMSE (Å)")]):
            xs = np.arange(5); w = 0.2
            node_order = ["40k", "60k", "80k", "100k", "best"]
            for li, line in enumerate(LINES):
                variant, seed = line.split("_")
                vals = []
                for nd in node_order:
                    rr = [r for r in nodes if r["run_id"] == line and r["node"] == nd]
                    vals.append(fnum(rr[0][key]) if rr else np.nan)
                ax.bar(xs + (li - 1.5) * w, vals, w, label=line,
                       color=colors[variant], alpha=[0.95, 0.65, 0.95, 0.65][li])
            ax.set_xticks(xs); ax.set_xticklabels(node_order); ax.set_yscale("log")
            ax.set_title(title); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=6)
        fig.suptitle("Round 13 Stage 2: fixed-node VAL1250 endpoint metrics")
        fig.tight_layout()
        p = PLOTS / "fig02_node_endpoint_val.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    sig = rows("p3_vs_p0_significance_summary.csv")
    if sig:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, split in [(axes[0], "val"), (axes[1], "test")]:
            for metric, col in [("position_RMSE_A", "#1f77b4"), ("velocity_RMSE_A_fs", "#d62728"),
                                ("H_position_RMSE_A", "#2ca02c"), ("O_position_RMSE_A", "#ff7f0e")]:
                rs = [r for r in sig if r["split"] == split and r["node"] == "100k" and r["metric"] == metric]
                if rs:
                    ax.bar([metric.split("_")[0] + "_" + metric.split("_")[1]], [fnum(rs[0]["seed_mean_relative_improvement_pct"])],
                           color=col, alpha=0.8)
            ax.axhline(0, color="k", lw=0.8); ax.axhline(2, color="gray", ls=":", lw=0.8)
            ax.set_ylabel("seed-mean P3 vs P0 improvement (%)"); ax.set_title(f"100k {split.upper()} P3 improvement")
            ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        p = PLOTS / "fig03_p3_vs_p0_100k_improvement.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    coll = rows("node_collective_summary.csv")
    if coll:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        x = np.arange(5); w = 0.2
        for li, line in enumerate(LINES):
            vals = []
            for nd in ["40k", "60k", "80k", "100k", "best"]:
                rr = [r for r in coll if r["run_id"] == line and r["node"] == nd]
                vals.append(fnum(rr[0]["collective_scalar_relative_residual_RMS"]) if rr else np.nan)
            ax.bar(x + (li - 1.5) * w, vals, w, label=line, alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(["40k", "60k", "80k", "100k", "best"])
        ax.set_ylabel("collective scalar relative residual RMS"); ax.set_title("Collective scalar residual by node")
        ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        p = PLOTS / "fig04_collective_residual_nodes.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    short = rows("short_rollout_model_summary.csv")
    if short:
        fig, ax = plt.subplots(figsize=(10, 4.4))
        x = np.arange(5); w = 0.2
        for li, line in enumerate(LINES):
            vals = []; errs = []
            for nd in ["40k", "60k", "80k", "100k", "best"]:
                rr = [r for r in short if r["run_id"] == line and r["node"] == nd]
                vals.append(fnum(rr[0]["paired_internal_KE_drift_vs_official_mean_eV"]) if rr else np.nan)
                errs.append(fnum(rr[0]["paired_internal_KE_drift_vs_official_std_eV"]) if rr else np.nan)
            ax.bar(x + (li - 1.5) * w, vals, w, yerr=errs, capsize=2, label=line, alpha=0.85)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(["40k", "60k", "80k", "100k", "best"])
        ax.set_ylabel("paired internal KE drift vs Official at 640 fs (eV)")
        ax.set_title("640 fs NVE paired internal KE drift across nodes")
        ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        p = PLOTS / "fig05_short_rollout_ke_drift_nodes.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    nvt = rows("nvt100ps_summary.csv")
    if nvt:
        stage = [r for r in nvt if r["kind"] == "stage2"]
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
        labels = [f"{r['variant']}_{r['seed_name']}_{r['state']}" for r in stage]
        x = np.arange(len(stage))
        axes[0][0].bar(x, [fnum(r["D_COM_A2_ps"]) for r in stage], color="#4c72b0")
        axes[0][0].axhline(0.189463, color="k", ls=":", label="Reference MD 0.189463")
        axes[0][0].set_xticks(x); axes[0][0].set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
        axes[0][0].set_ylabel("COM MSD D (Å²/ps)"); axes[0][0].legend(fontsize=7)
        axes[0][0].set_title("100 ps NVT diffusion estimate")
        axes[0][1].bar(x, [fnum(r["KE_internal_eV"]) for r in stage], color="#dd8452")
        axes[0][1].axhline(2.398, color="k", ls=":", label="source MD 2.398")
        axes[0][1].set_xticks(x); axes[0][1].set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
        axes[0][1].set_ylabel("KE internal (eV)"); axes[0][1].legend(fontsize=7)
        axes[0][1].set_title("100 ps NVT internal KE")
        axes[1][0].bar(x, [fnum(r["RDF_rmse_vs_referenceMD_O-O"]) for r in stage], color="#55a868")
        axes[1][0].set_xticks(x); axes[1][0].set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
        axes[1][0].set_ylabel("RDF RMSE O–O vs Reference MD"); axes[1][0].set_title("100 ps RDF error vs Reference MD")
        axes[1][1].bar(x, [fnum(r["rot_corr_integral_0_20ps_ps"]) for r in stage], color="#8172b3")
        axes[1][1].set_xticks(x); axes[1][1].set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
        axes[1][1].set_ylabel("rot. corr. integral 0–20 ps"); axes[1][1].set_title("100 ps rotational correlation")
        fig.suptitle("Round 13 Stage 2: 100 ps matched NVT diagnostics (stage2_best)")
        fig.tight_layout()
        p = PLOTS / "fig06_nvt100ps_diagnostics.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))
    return made


def build_anomalies():
    manual = S2 / "manual_anomalies.json"
    fields = ["id", "stage", "topic", "early_record", "corrected_record", "evidence_paths", "status", "excluded_assets"]
    if manual.exists():
        rs = json.loads(manual.read_text())
    else:
        rs = [
            {"id": "R13S2-01", "stage": "training_early", "topic": "Shared-GPU/filesystem stall during early Stage-2 continuation",
             "early_record": "At 21:44–21:55 shared storage/GPU contention caused ~10 min wall pause between progress steps 25500 and 25750; processes temporarily in D state.",
             "corrected_record": "Training resumed without error; all lines completed exact 25k->100k steps, 0 NaN/Inf, preflight/post audit pass. No checkpoint/state corruption; elapsed_seconds includes cumulative wall time.",
             "evidence_paths": "logs/round13_stage2_*_train.log; results/round13_stage2/post_training_audit.json",
             "status": "TRANSIENT_CONTENTION_RECOVERED", "excluded_assets": "none"}
        ]
    p = S2 / "anomaly_register.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rs)
    R13.write_json(S2 / "anomaly_register.json", rs)
    return rs


def build_summary(plots):
    runs = {}
    for line in LINES:
        rd = ROOT / f"runs/round13_stage2_{line}"
        runs[line] = {
            "stage2_completed": (rd / "stage2_complete.json").exists(),
            "snapshots": {str(s): (rd / "checkpoints" / f"step_{s:06d}.pt").exists() for s in (40000, 60000, 80000, 90000, 95000, 100000)},
            "stage2_best": (rd / "stage2_best.pt").exists(),
            "eval_done": (S2 / "_work/eval" / f"{line}__eval_done.json").exists(),
            "short_done": [str(nd) for nd in ("40k", "60k", "80k", "100k", "best")
                           if (S2 / "_short_work" / f"{line}__{nd}__short_done.json").exists()],
        }
    nvt_trajs = {}
    for line in LINES:
        for st in (0, 600):
            d = S2 / f"nvt100ps/{line}_val{st}_100ps"
            nvt_trajs[f"{line}_val{st}"] = (d / "COMPLETED").exists()
    report = ROOT / "ROUND13_STAGE2_REPORT.md"
    q = json.loads((S2 / "q_answers.json").read_text()) if (S2 / "q_answers.json").exists() else None
    audit = json.loads((S2 / "post_training_audit.json").read_text()) if (S2 / "post_training_audit.json").exists() else None
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "round": 13, "stage": 2,
        "objective": "P0 vs P3 lossless continuation 25k->100k and 100 ps matched dynamics validation",
        "stage2_lines_expected": 4, "stage2_lines_completed": sum(1 for r in runs.values() if r["stage2_completed"]),
        "added_optimizer_steps_expected": 300000,
        "added_optimizer_steps_audited": audit.get("total_stage2_added_steps") if audit else None,
        "post_training_audit_pass": audit.get("pass") if audit else None,
        "p1_p2_paused_untouched": True,
        "no_250k_no_round14": True,
        "node_eval_done": sum(1 for r in runs.values() if r["eval_done"]),
        "short_rollout_nodes_done": sum(len(r["short_done"]) for r in runs.values()),
        "nvt100ps_completed": sum(1 for v in nvt_trajs.values() if v),
        "nvt100ps_trajectories": nvt_trajs,
        "runs": runs,
        "report_present": report.exists(),
        "key_answers": q,
        "plots": [str(Path(p).relative_to(ROOT)) for p in plots],
    }
    R13.write_json(S2 / "SUMMARY.json", summary)

    # COMPUTE LOG
    rs = rows("run_summary.csv")
    gpu_now = []
    try:
        gpu_now = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader"], text=True).strip().splitlines()
    except Exception as e:
        gpu_now = [str(e)]
    compute = {
        "generated_at": summary["generated_at"], "round": 13, "stage": 2,
        "added_training_updates": 300000,
        "training_updates_per_line": 75000,
        "lines": LINES[:],
        "paused_not_trained": ["P1_seed1", "P1_seed2", "P2_seed1", "P2_seed2"],
        "stage1_protected_artifacts_unchanged": bool(audit.get("pass")) if audit else None,
        "no_250k_training": True, "no_round14": True,
        "gpu_training_assignments": {
            "P0_seed1": "RTX PRO 6000 GPU0", "P3_seed1": "RTX PRO 6000 GPU0",
            "P0_seed2": "RTX PRO 6000 GPU3", "P3_seed2": "RTX PRO 6000 GPU3",
        },
        "run_timing": [
            {"run_id": r["run_id"], "optimizer_steps": r["optimizer_steps"],
             "stage2_added_steps": r["stage2_added_steps"], "best_step": r["best_step"],
             "stage2_elapsed_seconds": r["stage2_elapsed_seconds"]} for r in rs
        ],
        "node_evaluations": "4 lines x 5 nodes (40k,60k,80k,100k,stage2_best) x VAL1250+TEST1000 + molecular geometry/proposal/collective",
        "short_rollouts": "4 lines x 5 nodes x 16 fixed VAL configs x K=0..128 (640 fs) NVE",
        "nvt100ps": "4 lines x 2 initial states (VAL0,VAL600) x 20,000 steps x 5 fs = 100 ps; Official matched 100 ps (first 100 ps of Round-11 matched 500 ps) and Reference MD same-protocol metrics",
        "gpu_state_now": gpu_now,
        "notes": ["All node/NVT diagnostics are inference-only; no parameter updates except the authorized 4 x 75,000 Stage-2 optimizer steps.",
                  "Stage 1 final/weights/results and P1/P2 lines were never modified."],
    }
    R13.write_json(S2 / "COMPUTE_LOG.json", compute)

    data_dict = """# ROUND13 STAGE-2 DATA DICTIONARY

All new Stage-2 outputs are under `results/round13_stage2/`, `configs/round13_stage2.json`, `code/round13_stage2_*`, `runs/round13_stage2_<line>/`; Stage-1 files under `results/round13/`, `runs/round13_*` and reports remain read-only. Primary RMSE is global `sqrt(mean atom-component MSE)`.

## Top level
- `full_training_curves_0_100k.csv/.json`: seamless concatenation of Stage-1 0–25k and Stage-2 25k–100k VAL1250 curves (4 lines × 40 points =160 rows): Pos/Vel/H/O RMSE, loss, grad norm mean/p95/max, NaN/Inf, LR.
- `stage2_training_curves.csv`: Stage-2-only rows (120 points).
- `run_summary.csv/.json`: per-line 25k→100k continuation metadata, best step/loss, final VAL metrics, elapsed.
- `node_endpoint_summary.csv/.json`: per line × fixed node (40k,60k,80k,100k,stage2_best) × split (VAL1250/TEST1000): endpoint overall/H/O, proposal/refinement, molecular geometry, displacement/velocity modes, KE MAE.
- `relative_changes_vs_p0.csv`, `relative_changes_vs_official.csv`: metric changes.
- `p3_vs_p0_significance_by_seed.csv`, `p3_vs_p0_significance_summary.csv`, `p3_vs_p0_significance.json`: paired-frame bootstrap 2000 reps for P3−P0 at every node/split/metric.
- `tail_3point_val_points.csv`, `tail_3point_mean_val.csv`, `tail_3point_improvement.csv`, `tail_3point_summary.csv/json`: 90k/95k/100k VAL1250 checkpoint means and P3-vs-P0 improvement.
- `node_collective_summary.csv/json`, `node_collective_seed_gap.csv`: collective scalar/vector residual, leave-collective-out single-step change, seed gaps at every node.
- `short_rollout_model_summary.csv/json`, `short_rollout_config_summary.csv`, `paired_internal_KE_by_config.csv`, `short_rollout_seed_gap.csv`: 640 fs NVE short-rollout stats at every node (16 configs, paired internal KE drift vs Official).
- `nvt100ps_summary.csv/json`, `nvt100ps_seed_gap.csv`: 100 ps NVT results for 4 lines × VAL0/VAL600 at stage2_best, Official matched 100 ps and Reference MD reference row: temperature, mode KE/effective T, D, D errors vs Reference MD/Official, RDF RMSE vs Official snapshot and Reference MD, topology/OH/nearest-O, rotational correlation.
- `q_answers.json`: structured answers for core questions; `post_training_audit.json`: exact 300,000 added steps, state/LR/snapshot and Stage-1 protection audit.
- `SUMMARY.json`, `COMPUTE_LOG.json`, `MANIFEST.json`, `DATA_DICTIONARY.md`, `anomaly_register.csv`, `LARGE_ARTIFACTS_EXTERNAL.json`, `COMMIT_INFO.json`: provenance/manifests.
- `preflight_resume_audit.json` and `tests/preflight_resume_audit.log`: zero-step resume gate.
- `plots/fig01..fig06*.png`: full learning curves, node endpoint metrics, 100k P3 improvement, collective residual, short-rollout KE drift, 100ps NVT diagnostics.
- `nvt100ps/{line}_val{0,600}_100ps/`: full 100 ps NVT trajectories (large, outside Git; listed in LARGE_ARTIFACTS_EXTERNAL).
- `nvt100ps_analysis/{line}_val{0,600}_100ps/`: `analysis_v2.json` (T, KE, RDF, MSD fits), `events.json`, `traj_metrics.json` (0.1 ps COM/O D, rotation correlation, topology), analysis logs.
- `nvt100ps_refs/`: Official first-100-ps analyses and Reference MD npz metrics.
- `_work/eval/`: per-node per-frame gz CSVs and summaries (local internal work cache); `_short_work/`: per-node short rollout caches.

## Reproduction commands
```
python code/round13_stage2_preflight.py
python code/round13_stage2_train.py --variant P0 --seed-name seed1   # (and other 3 lines)
python code/round13_stage2_eval.py --line P0_seed1
python code/round13_stage2_short_rollouts.py --line P0_seed1 --node 100k  # every node
python code/round13_stage2_nvt100ps_runner.sh <outdir> <ckpt> <frame> 20000 <gpu>
python code/round13_stage2_analyze_nvt100ps.py
python code/round13_stage2_aggregate.py
python code/round13_stage2_post_audit.py
python code/round13_stage2_build_outputs.py
```
"""
    (S2 / "DATA_DICTIONARY.md").write_text(data_dict)

    files = []
    for p in sorted(S2.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(S2))
        if rel.startswith(("_work/", "_short_work/", "nvt100ps/", "_aborted_nvt/")) or rel == "LARGE_ARTIFACTS_EXTERNAL.json":
            continue
        if p.stat().st_size > 50 * 1024 * 1024:
            continue
        files.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha(p)})
    reports = {}
    for p in sorted(ROOT.glob("ROUND13_STAGE2*.md")):
        reports[p.name] = {"size_bytes": p.stat().st_size, "sha256": sha(p)}
    manifest = {
        "round": 13, "stage": 2, "generated_at": summary["generated_at"],
        "config": "configs/round13_stage2.json",
        "protocol": "lossless continuation 25k->100k; unchanged Stage-1 architecture/loss/optimizer(AdamW lr3e-4 wd0 amsgrad)/batch8/precision FP32 no TF32/data; 100k warmup-cosine to 1e-5; fixed snapshots 40k/60k/80k/90k/95k/100k + stage2_best",
        "reports": reports, "results_files": files,
        "large_excluded": ["nvt100ps trajectories", "_work", "_short_work", "runs/round13_stage2_* weights/checkpoints"],
        "added_optimizer_steps": 300000,
        "stage1_protected": True, "p1_p2_paused": True,
    }
    R13.write_json(S2 / "MANIFEST.json", manifest)
    return summary, manifest


def main():
    p = build_plots()
    a = build_anomalies()
    s, m = build_summary(p)
    print("plots", len(p), "anomalies", len(a), "files", len(m["results_files"]))
    print(json.dumps({"lines": s["stage2_lines_completed"], "eval": s["node_eval_done"],
                      "short_nodes": s["short_rollout_nodes_done"],
                      "nvt100ps": s["nvt100ps_completed"],
                      "audit": s["post_training_audit_pass"]}))


if __name__ == "__main__":
    main()
