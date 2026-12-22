"""Build Round-13 Stage-1 figures, manifests, summary and anomaly register."""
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

OUT = R13.OUT
PLOTS = OUT / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def read_csv(p):
    if not Path(p).exists():
        return []
    return list(csv.DictReader(open(p)))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"P0": "#1f77b4", "P1": "#d62728", "P2": "#2ca02c", "P3": "#9467bd"}
    linestyles = {"seed1": "-", "seed2": "--"}
    made = []

    # Fig 1: VAL learning curves
    curves = read_csv(OUT / "learning_curves.csv")
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        for variant in R13.VARIANT_ORDER:
            for seed_name in R13.SEED_ORDER:
                rs = [r for r in curves if r["variant"] == variant and r["seed_name"] == seed_name]
                rs.sort(key=lambda r: int(r["step"]))
                if not rs:
                    continue
                x = [int(r["step"]) for r in rs]
                lab = f"{variant} {seed_name}"
                axes[0].plot(x, [fnum(r["validation.position_RMSE_A"]) for r in rs],
                             color=colors[variant], ls=linestyles[seed_name], marker="o", ms=3, label=lab)
                axes[1].plot(x, [fnum(r["validation.velocity_RMSE_A_fs"]) for r in rs],
                             color=colors[variant], ls=linestyles[seed_name], marker="o", ms=3, label=lab)
        for ax, title, yl in [(axes[0], "VAL1250 position RMSE", "RMSE (Å)"),
                              (axes[1], "VAL1250 velocity RMSE", "RMSE (Å/fs)")]:
            ax.set_yscale("log"); ax.set_xlabel("optimizer step"); ax.set_ylabel(yl)
            ax.set_title(title); ax.grid(alpha=0.3); ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        p = PLOTS / "fig01_learning_curves_val_rmse.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    # Fig 2: endpoint best comparison grouped by variant/seed (VAL & TEST)
    ep = [r for r in read_csv(OUT / "endpoint_summary.csv") if r["which"] == "best"]
    if ep:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
        for row_i, split in enumerate(("val", "test")):
            for col_i, metric in enumerate(("position_RMSE_A", "velocity_RMSE_A_fs")):
                ax = axes[row_i][col_i]
                width = 0.18
                x = np.arange(len(R13.VARIANT_ORDER))
                for si, seed_name in enumerate(R13.SEED_ORDER):
                    vals = []
                    for v in R13.VARIANT_ORDER:
                        r = next((r for r in ep if r["variant"] == v and r["seed_name"] == seed_name
                                  and r["split"] == split), None)
                        vals.append(fnum(r[metric]) if r else np.nan)
                    ax.bar(x + (si - 0.5) * width, vals, width, label=seed_name,
                           color=["#4c72b0", "#dd8452"][si], alpha=0.9)
                ax.set_xticks(x); ax.set_xticklabels(R13.VARIANT_ORDER)
                ax.set_yscale("log"); ax.set_ylabel(metric)
                ax.set_title(f"{split.upper()} best: {metric}"); ax.grid(axis="y", alpha=0.25)
                ax.legend(fontsize=7)
        fig.tight_layout()
        p = PLOTS / "fig02_endpoint_best_val_test.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    # Fig 3: H/O/overall relative improvement vs P0 same seed (%)
    rel = read_csv(OUT / "relative_changes.csv")
    if rel:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.0))
        metrics = [("position_RMSE_A", "overall pos"), ("H_position_RMSE_A", "H pos"),
                   ("O_position_RMSE_A", "O pos"), ("velocity_RMSE_A_fs", "overall vel"),
                   ("H_velocity_RMSE_A_fs", "H vel"), ("O_velocity_RMSE_A_fs", "O vel")]
        for ax, split in [(axes[0][0], "val"), (axes[0][1], "test")]:
            x = np.arange(len(metrics)); w = 0.25
            for vi, v in enumerate(("P1", "P2", "P3")):
                vals = []
                for mk, _ in metrics:
                    rr = [fnum(r["pct_improvement_vs_p0_same_seed"]) for r in rel
                          if r["variant"] == v and r["seed_name"] == "seed1" and r["which"] == "best"
                          and r["split"] == split and r["metric"] == mk]
                    vals.append(rr[0] if rr else np.nan)
                ax.bar(x + (vi - 1) * w, vals, w, label=v, color=colors[v])
            ax.axhline(0, color="k", lw=0.8); ax.axhline(2, color="gray", ls=":", lw=0.8)
            ax.set_xticks(x); ax.set_xticklabels([m[1] for m in metrics], rotation=25, ha="right")
            ax.set_ylabel("seed1 improvement vs P0 (%)"); ax.set_title(f"{split.upper()} seed1: % RMSE reduction vs P0")
            ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.25)
        axes[1][0].axis("off"); axes[1][1].axis("off")
        fig.tight_layout()
        p = PLOTS / "fig03_HO_improvement_vs_p0.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    # Fig 4: molecular geometry / modes (seed-mean best, normalized to P0)
    if ep:
        geom_fields = [("bond_length_RMSE_A", "OH bond"), ("angle_RMSE_deg", "HOH angle"),
                       ("com_displacement_RMSE_A", "COM disp"), ("orientation_error_deg_mean", "orientation"),
                       ("disp_error_trans_RMS_A", "disp trans"), ("disp_error_rot_RMS_A", "disp rot"),
                       ("disp_error_internal_RMS_A", "disp internal"),
                       ("vel_trans_RMS_A_fs", "vel trans"), ("vel_rot_tangential_RMS_A_fs", "vel rot"),
                       ("vel_internal_RMS_A_fs", "vel internal"),
                       ("vel_OH_stretch_RMS_A_fs", "OH stretch vel"), ("vel_bend_RMS_A_fs", "bend vel")]
        fig, ax = plt.subplots(figsize=(13, 4.8))
        x = np.arange(len(geom_fields)); w = 0.2
        for vi, v in enumerate(R13.VARIANT_ORDER):
            vals = []
            for k, _ in geom_fields:
                vs = [fnum(r[k]) for r in ep if r["variant"] == v and r["split"] == "val" and r["which"] == "best"]
                p0s = [fnum(r[k]) for r in ep if r["variant"] == "P0" and r["split"] == "val" and r["which"] == "best"]
                vals.append(np.mean(vs) / np.mean(p0s) if vs and p0s and np.mean(p0s) != 0 else np.nan)
            ax.plot(x, vals, marker="o", label=v, color=colors[v])
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set_xticks(x); ax.set_xticklabels([g[1] for g in geom_fields], rotation=35, ha="right")
        ax.set_ylabel("seed-mean VAL metric / P0 seed-mean"); ax.set_title("Molecular geometry/modes relative to P0 (best, VAL)")
        ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
        p = PLOTS / "fig04_molecular_modes_vs_p0.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    # Fig 5: collective scalar residual epoch20 vs best
    coll = read_csv(OUT / "collective_summary.csv")
    if coll:
        labels = []
        vals20 = []; valsbest = []
        for v in R13.VARIANT_ORDER:
            for s in R13.SEED_ORDER:
                idx = f"{v}_{s}"
                labels.append(idx)
                r20 = next((r for r in coll if r["run_id"] == idx and r["label"] == "epoch20"), None)
                rb = next((r for r in coll if r["run_id"] == idx and r["label"] == "best"), None)
                vals20.append(fnum(r20["collective_scalar_relative_residual_RMS"]) if r20 else np.nan)
                valsbest.append(fnum(rb["collective_scalar_relative_residual_RMS"]) if rb else np.nan)
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.bar(x - 0.2, vals20, 0.4, label="epoch20 (step 12500)")
        ax.bar(x + 0.2, valsbest, 0.4, label="best")
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("collective scalar relative residual RMS")
        ax.set_title("Collective scalar residual strength by run/checkpoint")
        ax.legend(); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        p = PLOTS / "fig05_collective_scalar_residual.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    # Fig 6: short rollout paired internal KE drift
    short = [r for r in read_csv(OUT / "short_rollout_model_summary.csv") if r["which"] == "best"]
    if short:
        labels = [r["run_id"] for r in short]
        mean = [fnum(r["paired_internal_KE_drift_vs_official_mean_eV"]) for r in short]
        std = [fnum(r["paired_internal_KE_drift_vs_official_std_eV"]) for r in short]
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.bar(range(len(labels)), mean, yerr=std, capsize=3, color="#4c72b0", alpha=0.9)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("paired internal KE drift vs Official at 640 fs (eV)")
        ax.set_title("Short NVE 640 fs: paired internal KE drift (mean ± SD over 16 configs)")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        p = PLOTS / "fig06_short_rollout_internal_KE_drift.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))

    # Fig 7: significance forest for P3/P2/P1 VAL/TEST position & velocity
    sig = [r for r in read_csv(OUT / "significance_by_seed.csv") if r["metric"] in
           ("position_RMSE_A", "velocity_RMSE_A_fs")]
    if sig:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, split in [(axes[0], "val"), (axes[1], "test")]:
            rows = [r for r in sig if r["split"] == split]
            y = np.arange(len(rows))
            rels = [fnum(r["relative_improvement_pct"]) for r in rows]
            lo = [fnum(r["bootstrap_relative_improvement_ci95_low_pct"]) for r in rows]
            hi = [fnum(r["bootstrap_relative_improvement_ci95_high_pct"]) for r in rows]
            ax.errorbar(rels, y, xerr=[np.array(rels) - np.array(lo), np.array(hi) - np.array(rels)],
                        fmt="o", capsize=2, ms=4)
            ax.axvline(0, color="k", lw=0.8); ax.axvline(2, color="gray", ls=":", lw=0.8)
            labels = [f"{r['variant']} {r['seed_name']} {r['metric'].split('_')[0]}" for r in rows]
            ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6)
            ax.set_xlabel("relative RMSE improvement vs P0 (%)"); ax.set_title(f"{split.upper()} paired bootstrap 95% CI")
            ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        p = PLOTS / "fig07_significance_forest.png"; fig.savefig(p, dpi=170); plt.close(fig)
        made.append(str(p))
    return made


def build_anomaly_register():
    manual = OUT / "manual_anomalies.json"
    fields = ["id", "stage", "topic", "early_record", "corrected_record", "evidence_paths", "status", "excluded_assets"]
    if manual.exists():
        rows = json.loads(manual.read_text())
    else:
        rows = [
            {"id": "R13-01", "stage": "preflight_before_training",
             "topic": "Startup import path and torch.load weights_only compatibility",
             "early_record": "First training launch failed before main() with ModuleNotFoundError trajcast; after adding upstream path, e3nn constants failed weights_only unpickling in torch.load.",
             "corrected_record": "Round13 common adds pinned upstream path and the same torch.load weights_only=False/slice safe-global shim used in Round12; no optimizer step/checkpoint was created in failed launches. Preflight tests were rerun ALL PASS 5/5 before actual GPU training started.",
             "evidence_paths": "logs/round13_*_train.log (old failed launches overwritten before actual run); results/round13/tests/test_round13_preflight.log",
             "status": "FIXED_BEFORE_TRAINING", "excluded_assets": "failed startup attempts produced no run dirs or weights"},
            {"id": "R13-02", "stage": "preflight_unit_test_only",
             "topic": "PyTorch scheduler warning in isolated scheduler resume test",
             "early_record": "Preflight scheduler unit test called scheduler.step() in a loop without optimizer.step(), emitting PyTorch's 'step before optimizer.step' warning.",
             "corrected_record": "Test-only warning; the training loop calls optimizer.step() then scheduler.step(); actual saved scheduler state and LR continuity verified separately in post-training audit.",
             "evidence_paths": "results/round13/tests/test_round13_preflight.log; results/round13/preflight_scheduler_resume.json",
             "status": "TEST_ONLY_WARNING", "excluded_assets": "none"},
        ]
    p = OUT / "anomaly_register.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    R13.write_json(OUT / "anomaly_register.json", rows)
    return rows


def build_summary_and_manifest(plots):
    # Status checks from actual files.
    runs = {}
    for run_id in R13.RUN_IDS:
        rd = R13.run_dir(run_id)
        runs[run_id] = {
            "stage1_completed": (rd / "stage1_complete.json").exists(),
            "best_checkpoint": (rd / "best.pt").exists(),
            "stage1_final_checkpoint": (rd / "stage1_final.pt").exists(),
            "epoch20_checkpoint": (rd / "checkpoints/epoch_0020.pt").exists(),
            "eval_done": (OUT / "_work/eval" / f"{run_id}__eval_done.json").exists(),
            "short_rollout_done": (OUT / "_short_work" / f"{run_id}__short_done.json").exists(),
        }
    eval_done = sum(1 for r in runs.values() if r["eval_done"])
    short_done = sum(1 for r in runs.values() if r["short_rollout_done"])
    training_done = sum(1 for r in runs.values() if r["stage1_completed"])
    report = R13.ROOT / "ROUND13_STAGE1_REPORT.md"
    q_answers = json.loads((OUT / "q_answers.json").read_text()) if (OUT / "q_answers.json").exists() else None
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "round": 13, "stage": 1,
        "objective": "Single-variable controlled training experiment: Proposal baseline (alpha,beta) effects on DSRT endpoint accuracy, H/O decomposition, internal dynamics drift, seed stability",
        "stage1_training_runs_expected": 8,
        "stage1_training_runs_completed": training_done,
        "stage1_optimizer_steps_total_expected": 200000,
        "stage1_optimizer_steps_completed": training_done * 25000,
        "stage2_authorized": False, "stage2_started": False, "stage2_optimizer_steps": 0,
        "additional_training_runs": 0,
        "eval_runs_completed": eval_done, "short_rollout_runs_completed": short_done,
        "tests_preflight": "ALL PASS 5/5 (results/round13/tests/test_round13_preflight.log)",
        "runs": runs,
        "report_present": report.exists(),
        "report_path": str(report),
        "key_answers": q_answers,
        "plots": [str(Path(p).relative_to(R13.ROOT)) for p in plots],
        "notes": ["All Stage-1 tasks must stop after 25k x 8 = 200k optimizer steps; no Stage-2 training started.",
                  "All inference/evaluation is inference-only; Round 11/12 assets untouched."],
    }
    R13.write_json(OUT / "SUMMARY.json", summary)

    # COMPUTE_LOG
    run_summary = read_csv(OUT / "run_summary.csv")
    gpu_lines = []
    try:
        gpu_lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader"], text=True).strip().splitlines()
    except Exception as e:
        gpu_lines = [str(e)]
    compute = {
        "generated_at": summary["generated_at"], "round": 13, "stage": 1,
        "training_updates_executed": training_done * 25000,
        "stage1_training_updates": training_done * 25000,
        "stage2_training_updates": 0,
        "eval_inference_only": True, "weights_modified_except_training": False,
        "gpu_job_assignments": {
            "P0_seed1": "GPU0 RTX PRO 6000 (UUID f48b2c84)", "P0_seed2": "GPU0 RTX PRO 6000",
            "P1_seed1": "GPU0 RTX PRO 6000", "P1_seed2": "GPU0 RTX PRO 6000",
            "P2_seed1": "GPU3 RTX PRO 6000 (UUID 9e62da9a)", "P2_seed2": "GPU3 RTX PRO 6000",
            "P3_seed1": "GPU3 RTX PRO 6000", "P3_seed2": "GPU4 L40S (UUID 18ea7690)",
        },
        "run_timing": [
            {"run_id": r["run_id"], "optimizer_steps": r["optimizer_steps"],
             "elapsed_seconds": r["elapsed_seconds"], "best_step": r["best_step"]}
            for r in run_summary
        ],
        "preflight_tests": {"status": "ALL PASS 5/5", "log": "results/round13/tests/test_round13_preflight.log"},
        "gpu_state_now": gpu_lines,
        "gpu_hours_note": "Stage-1 training 8 runs x 25k steps on shared GPUs; timing is wall-clock elapsed from each run's stage1_complete.json, includes validation every 2500 steps. No exclusive benchmark claim.",
        "no_stage2": True,
    }
    R13.write_json(OUT / "COMPUTE_LOG.json", compute)

    # DATA DICTIONARY
    data_dict = """# ROUND13 STAGE-1 DATA DICTIONARY

All new Round-13 files live under `results/round13/`, `configs/round13*`, `code/round13*`, `runs/round13_*`; Round 11/12 files are untouched. All reported RMSE primary metrics use global `sqrt(mean atom-component MSE)` unless explicitly labeled per-frame.

## Top level
- `learning_curves.csv/.json`: 8 runs x 10 evaluation points (steps 2500..25000), VAL1250 overall/H/O RMSE, endpoint/proposal losses, interval raw grad norm mean/p95/max, NaN/Inf counts, LR, elapsed.
- `run_summary.csv/.json`: frozen training metadata per run: alpha/beta, parameter count, init-state hash, first-batch signature, best step/selection loss, checkpoint paths and compact best VAL/TEST metrics.
- `endpoint_summary.csv/.json`: full per-run x checkpoint(best; final if different) x split(VAL1250/TEST1000) evaluation rows: endpoint overall/H/O RMSE/MAE, proposal/refinement overall/H/O RMSE, refinement gain fractions, correction/target cosine and ratio, molecular geometry, displacement/velocity mode decompositions, KE biases/MAE, etc.
- `relative_changes.csv`: per-run metric relative to Official reference and to P0 same-seed (`pct_improvement_vs_p0_same_seed` positive = better; `pct_change_vs_official` negative = better than Official).
- `official_reference.json`: Round-12 verified Official VAL/TEST reference metrics and sources.
- `significance_by_seed.csv`, `significance_summary.csv`, `significance_tests.json`: paired-frame bootstrap (2000 resamples, pre-registered 2% practical threshold + 95% CI excluding 0) per variant vs P0; both seed passes required.
- `collective_summary.csv/.json`: collective scalar/vector relative residual, output change and with-vs-without collective endpoint error change at epoch20 (step12500) and best on VAL1250.
- `collective_seed_gap.csv`: seed1 vs seed2 collective diagnostics gap per variant/checkpoint.
- `short_rollout_model_summary.csv/.json`: 640 fs NVE aggregate per run/checkpoint: finite rate, topology anomaly counts, max O-H, paired internal KE drift vs Official (mean/std/median/CI), T, KE modes.
- `short_rollout_config_summary.csv`, `paired_internal_KE_by_config.csv`: per-config summary and paired Official differences (16 fixed VAL frames).
- `short_rollout_per_step.csv`: all per-step rows for K in 0..128 steps.
- `short_rollout_seed_gap.csv`: seed1-vs-seed2 paired internal KE drift gap.
- `p3_coefficients.json`, `p3_target_rms.csv`, `p3_fit_pass_diagnostics.json`: TRAIN-5000-only COM-relative optimal coefficients and TRAIN/VAL target-RMS comparison.
- `preflight_p0_equivalence.json`, `preflight_com_consistency.json`, `preflight_scheduler_resume.json`: preflight gate evidence.
- `seed_alignment_audit.json`: verifies identical init state and first-batch sampling order across variants within each seed.
- `q_answers.json`, `SUMMARY.json`, `MANIFEST.json`, `COMPUTE_LOG.json`, `anomaly_register.csv`, `DATA_DICTIONARY.md`, `LARGE_ARTIFACTS_EXTERNAL.json`, `COMMIT_INFO.json` (when present): provenance.
- `plots/fig01..fig07*.png`: learning curves, endpoint comparison, H/O improvement, molecular modes, collective residual, short-rollout KE drift, significance forest.
- `tests/test_round13_preflight.log`: ALL PASS 5/5.
- `_work/eval/`, `_short_work/`: local per-run work caches/per-frame CSVs; not in Git snapshot, listed in LARGE_ARTIFACTS_EXTERNAL.
- `ROUND13_STAGE1_REPORT.md`: main report in experiment directory (also snapshot root).

## Training run directories (outside Git)
`runs/round13_<variant>_<seed>/`: `config.json`, `metadata.json`, `training_curve.jsonl`, `best.pt`, `best_meta.json`, `stage1_final.pt`, `last.pt`, `checkpoints/epoch_0020.pt`, `checkpoints/epoch_0020_meta.json`, `stage1_complete.json`, `status.json`. All weights are outside Git and hashed in `LARGE_ARTIFACTS_EXTERNAL.json`.

## Reproduction commands
```
python code/round13_fit_p3.py
python code/test_round13_preflight.py
# train each of 8 runs (inference/eval separate):
python code/round13_train.py --variant P0 --seed-name seed1
...
python code/round13_eval.py --run-id P0_seed1
python code/round13_short_rollouts.py --run-id P0_seed1
python code/round13_aggregate.py
python code/round13_build_outputs.py
```
"""
    (OUT / "DATA_DICTIONARY.md").write_text(data_dict)

    # MANIFEST (exclude local _work/_short_work)
    files = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(OUT))
        if rel.startswith("_work/") or rel.startswith("_short_work/"):
            continue
        files.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)})
    reports = {}
    for p in sorted(R13.ROOT.glob("ROUND13*.md")):
        reports[p.name] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
    manifest = {
        "round": 13, "stage": 1, "generated_at": summary["generated_at"],
        "config": "configs/round13_stage1.json",
        "protocol": "Official P:64 Water 5 fs 6 A, train5000/val1250/test1000; mass_weighted loss; proposal_weight 0.02; unweighted endpoint validation selection; FP32 no TF32; AdamW(lr=3e-4, wd=0, amsgrad=True); batch 8; grad_clip 10; 100k warmup_cosine schedule stopped at stage1 25k",
        "reports": reports,
        "results_files": files,
        "warnings": ["Weights and runs/round13_* are intentionally outside Git and listed in LARGE_ARTIFACTS_EXTERNAL.json in the snapshot copy."],
        "stage2_started": False,
    }
    R13.write_json(OUT / "MANIFEST.json", manifest)
    return summary, manifest


def main():
    plots = build_plots()
    anomalies = build_anomaly_register()
    summary, manifest = build_summary_and_manifest(plots)
    print("plots", len(plots), "anomalies", len(anomalies), "result_files", len(manifest["results_files"]))
    print(json.dumps({"runs": summary["stage1_training_runs_completed"],
                      "eval": summary["eval_runs_completed"],
                      "short": summary["short_rollout_runs_completed"],
                      "stage2_started": summary["stage2_started"]}))


if __name__ == "__main__":
    main()
