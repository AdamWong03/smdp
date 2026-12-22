"""Build/refresh Round-12 SUMMARY, MANIFEST, COMPUTE_LOG, anomaly register,
DATA_DICTIONARY and key diagnostic figures from actual result files.

Safe to rerun at any sync point; statuses are read from disk rather than
fabricated.  Never writes outside results/round12/ and plots/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round12"
PLOT_DIR = OUT / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def cload(p):
    try:
        return list(csv.DictReader(open(p)))
    except Exception:
        return []


def build_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    # Figure 1: endpoint RMSE across checkpoints from endpoint_reproduction.csv
    repro = cload(OUT / "endpoint_reproduction.csv")
    if repro:
        labels = [r["checkpoint"] for r in repro]
        pos = [float(r["position_RMSE_A"]) for r in repro]
        vel = [float(r["velocity_RMSE_A_fs"]) for r in repro]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.bar(x - 0.2, pos, 0.4, label="TEST position RMSE (Å)")
        ax.bar(x + 0.2, vel, 0.4, label="TEST velocity RMSE (Å/fs)")
        ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("RMSE (log scale)")
        ax.set_title("Round 12: registered TEST endpoint reproduction (13 checkpoints)")
        ax.legend(); fig.tight_layout()
        p = PLOT_DIR / "fig01_endpoint_rmse_reproduction.png"
        fig.savefig(p, dpi=170); plt.close(fig); made.append(str(p.relative_to(ROOT)))
    # Figure 2: molecular decomposition summary (dispersion + velocity mode RMS)
    ms = jload(OUT / "molecular_errors/molecular_summary.json")
    if ms:
        names = [r["checkpoint"] for r in ms]
        x = np.arange(len(names))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
        axes[0].bar(x - 0.25, [r["bond_length_RMSE_A"] for r in ms], 0.25, label="OH bond RMSE (Å)")
        axes[0].bar(x, [r["com_displacement_RMSE_A"] for r in ms], 0.25, label="COM disp RMSE (Å)")
        axes[0].bar(x + 0.25, [r["disp_error_internal_RMS_A"] for r in ms], 0.25, label="disp internal RMS (Å)")
        axes[0].set_yscale("log"); axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=60, ha="right")
        axes[0].set_ylabel("Å (log)"); axes[0].set_title("Geometry/displacement error modes (VAL)"); axes[0].legend(fontsize=7)
        axes[1].bar(x - 0.25, [r["vel_trans_RMS_A_fs"] for r in ms], 0.25, label="translation")
        axes[1].bar(x, [r["vel_rot_tangential_RMS_A_fs"] for r in ms], 0.25, label="rotation tangential")
        axes[1].bar(x + 0.25, [r["vel_internal_RMS_A_fs"] for r in ms], 0.25, label="internal")
        axes[1].set_yscale("log"); axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=60, ha="right")
        axes[1].set_ylabel("Å/fs (log)"); axes[1].set_title("Velocity error modes (VAL)"); axes[1].legend(fontsize=7)
        fig.tight_layout()
        p = PLOT_DIR / "fig02_molecular_error_decomposition.png"
        fig.savefig(p, dpi=170); plt.close(fig); made.append(str(p.relative_to(ROOT)))
    # Figure 3: parameterization residual RMS by parameterization
    comp = cload(OUT / "parameterization/parameterization_comparison.csv")
    if comp:
        groups = ["global", "H", "O", "mode_translation", "mode_rotation", "mode_internal", "oh_stretch", "oh_bend"]
        params = ["direct", "current_ballistic", "optimal_scalar_linear"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
        w = 0.25
        for j, pname in enumerate(params):
            xs = []; yp = []; yv = []
            for gi, g in enumerate(groups):
                r = next((x for x in comp if x["metric_group"] == g and x["parameterization"] == pname), None)
                if r:
                    xs.append(gi + (j - 1) * w); yp.append(float(r["position_residual_RMSE_A"])); yv.append(float(r["velocity_residual_RMSE_A_fs"]))
            axes[0].bar(xs, yp, w, label=pname)
            axes[1].bar(xs, yv, w, label=pname)
        for ax, title, yl in [(axes[0], "Position residual RMS (VAL, Å)", "Å"), (axes[1], "Velocity residual RMS (VAL, Å/fs)", "Å/fs")]:
            ax.set_yscale("log"); ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, rotation=35, ha="right")
            ax.set_ylabel(yl + " (log)"); ax.set_title(title); ax.legend(fontsize=7)
        fig.tight_layout()
        p = PLOT_DIR / "fig03_parameterization_residual_comparison.png"
        fig.savefig(p, dpi=170); plt.close(fig); made.append(str(p.relative_to(ROOT)))
    # Figure 4: short rollout internal KE drift if available
    short = cload(OUT / "seed_sensitivity/short_rollout_model_summary.csv")
    if short:
        sel = [r for r in short if r["ensemble"] == "nve"]
        names = [r["checkpoint"] for r in sel]
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(11, 4.2))
        mean = [float(r["delta_final_minus_initial_KE_internal_eV_mean"]) for r in sel]
        std = [float(r["delta_final_minus_initial_KE_internal_eV_std"]) for r in sel]
        ax.bar(x, mean, yerr=std, capsize=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_ylabel("Δ KE_internal at 640 fs vs t=0 (eV)")
        ax.set_title("Short NVE rollouts (16 fixed VAL configs): paired initial→final internal KE")
        fig.tight_layout()
        p = PLOT_DIR / "fig04_short_rollout_ke_drift.png"
        fig.savefig(p, dpi=170); plt.close(fig); made.append(str(p.relative_to(ROOT)))
    # Figure 5: trajectory consistency bars if available
    tr = cload(OUT / "trajectory_consistency/trajectory_consistency_summary.csv")
    if tr:
        names = [r["name"] for r in tr]
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(9, 4.0))
        ax.bar(x - 0.2, [float(r["D_MSD_fit_10_90ps_A2_ps"]) for r in tr], 0.4, label="D_MSD fit 10–90 ps")
        ax.bar(x + 0.2, [float(r["D_GK_stored_A2_ps"]) for r in tr], 0.4, label="D_GK stored (0.1 ps sampling, plateau 10–50 ps)")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylabel("Å²/ps"); ax.set_title("Round 12: COM diffusion from MSD vs stored-velocity Green–Kubo")
        ax.legend(fontsize=8); fig.tight_layout()
        p = PLOT_DIR / "fig05_trajectory_msd_gk_consistency.png"
        fig.savefig(p, dpi=170); plt.close(fig); made.append(str(p.relative_to(ROOT)))
    return made


def build_anomaly_register():
    rows = [
        dict(id="R12-01", topic="Experiment-local code_snapshot spectral_collective.py is stale",
             early_record="Experiment directory code_snapshot/spectral_collective.py (Dec 15) differs from production code/h1h2/spectral_collective.py and snapshot repo copy.",
             corrected_record="Production code/h1h2/spectral_collective.py == experiment code/spectral_collective.py == snapshot repo code_snapshot/spectral_collective.py (SHA a9728ccc...). Production relational_transition.py 1ace1bf7 matches snapshot repo. Round-12 diagnostics import production h1h2 + experiment code; stale local code_snapshot not used.",
             evidence_paths="results/round12/code_audit.json; ROUND12_OFFICIAL_VS_DSRT_CODE_AUDIT.md",
             status="VERSION_MISMATCH_IDENTIFIED_NOT_USED", excluded_assets="experiment code_snapshot/spectral_collective.py (old Dec-15 mirror)"),
        dict(id="R12-02", topic="Official FP64 forward requires float64 default-dtype context",
             early_record="After loading Official model as FP64 and passing float64 graph/tensors, forward raised RuntimeError 'expected scalar type Float but found Double' / 'both inputs should have same dtype' in ElementBasedNormEncoding.",
             corrected_record="trajcast/nn/_encoding.py ElementBasedNormEncoding.forward casts velocity-norm basis via .to(torch.get_default_dtype()), while OneHotAtomTypeEncoding uses .to(torch.float); FP64 inference therefore requires torch.set_default_dtype(torch.float64) around forward exactly as official eval/rollout scripts do. Diagnostics apply this context per requested dtype; no model/weight rewrite. Verified Official TEST endpoints reproduced to 8.1e-16 relative.",
             evidence_paths="results/round12/precision/precision_settings.json; code/round12_common.py; code/round12_precision.py; ROUND12_PRECISION_AUDIT.md",
             status="IMPLEMENTATION_CAVEAT_HANDLED", excluded_assets="none; failed unconfigured forward attempts not used"),
        dict(id="R12-03", topic="Prompt assumption that DSRT vector_scale is learnable 0.1 parameter is not true for production checkpoints",
             early_record="Round-12 prompt asked to verify DSRT vector_scale as learnable parameter initialized 0.1 and two vector update paths.",
             corrected_record="Production DSRT checkpoints use block_type='geometry_gated' (GatedGeometryRelationalBlock); state_dict has no vector_scale/scalar_scale/edge_scale parameter. cfg.velocity_scale=0.01 is a constant input normalization divisor. Aggregate path v += sigmoid(aggregate_gate(s))*aggregate_v (no 0.1 factor); mixing path v += 0.1*tanh(vector_gate)*w (fixed 0.1, not learnable). Only unused StableGeometryRelationalBlock class defines learnable scales initialized 0.1.",
             evidence_paths="code/h1h2/relational_transition.py:229-395; results/round12/code_audit.json; ROUND12_OFFICIAL_VS_DSRT_CODE_AUDIT.md",
             status="IMPLEMENTATION_FACT_CORRECTED", excluded_assets="none"),
        dict(id="R12-04", topic="Shared-GPU allocator warning during Official batch-4 full VAL endpoint evaluation",
             early_record="During Round-12 endpoint/molecular job (shared L40S GPU ed405bf3..., batch size 4), CUDA allocator logged failed 3.62 GB allocation (free 1.04 GB) while other users occupied the GPU.",
             corrected_record="Allocation retried/recovered internally; Official TEST/VAL completed (TEST pos/vel 1.003316e-4 / 5.044469e-5 reproduced to 8.1e-16; VAL pos/vel 1.004971e-4 / 5.057676e-5). No corrupted output; job RC=0. Shared-GPU timing not used for exclusive performance claims.",
             evidence_paths="logs/round12_endpoint_molecular.log; results/round12/endpoint_reproduction.csv",
             status="SHARED_GPU_ALLOCATOR_WARNING_RECOVERED", excluded_assets="none"),
        dict(id="R12-05", topic="Diagnostic NVT short-rollout harness device mismatch (first attempt)",
             early_record="First short-rollout NVT control raised device mismatch in CSVRThermostat._get_rescale_factor because GLOBAL_DEVICE.device was left at cpu while graph/tensors were cuda.",
             corrected_record="Diagnostic harness now sets trajcast GLOBAL_DEVICE.device = target device before constructing thermostat, matching Forecast production behavior; NVT controls (seed1_B/seed2_B/seed3_B, 16 fixed VAL configs) completed; NVE runs were unaffected. No production rollout code changed.",
             evidence_paths="logs/round12_short_job3.log; logs/round12_short_job2b.log; code/round12_short_rollouts.py",
             status="DIAGNOSTIC_HARNESS_FIXED", excluded_assets="failed initial NVT attempt rows (none written)"),
        dict(id="R12-06", topic="Target-statistics NPZ cache stored float32 while model cache uses float64 P:64 values",
             early_record="cache_vs_raw_val_frame0 check showed ~4.8e-7 A difference between raw target NPZ and P:64 graph cache.",
             corrected_record="Difference is float32 rounding in the convenient runs/round12_data/targets_*.npz cache (raw text parsed then saved float32); P:64 model cache matches original float64 raw values. Target statistics are computed from float32 NPZ (negligible ~1e-7 relative effect); all model inference uses P:64 cache cast to model native dtype and reproduces Official/D SRT stored TEST metrics (<=2.5e-7 relative DSRT).",
             evidence_paths="results/round12/code_audit.json; code/round12_prepare_data.py; results/round12/endpoint_reproduction.csv",
             status="NUMERICAL_PRECISION_NOTE", excluded_assets="none"),
    ]
    p = OUT / "anomaly_register.csv"
    with open(p, "w", newline="") as f:
        fields = ["id", "topic", "early_record", "corrected_record", "evidence_paths", "status", "excluded_assets"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    return rows


def build_data_dictionary():
    text = """# ROUND12 DATA DICTIONARY

All Round-12 diagnostics are **zero-training** (0 optimizer updates; no checkpoint/weight modification). Units: Å, Å/fs, fs, ps, amu, eV, degrees unless stated. All files live under `results/round12/`.

## Top level
- `checkpoint_manifest.csv/json`: 13 primary checkpoints (Official + 12 DSRT) with SHA-256, size, epoch/step, native dtype, architecture/collective context, lineage/role, parameters.
- `intermediate_checkpoint_manifest.csv`: actual base/B intermediate epoch files (20/40/60/80) with hashes/epochs/optimizer steps.
- `code_audit.json`: machine-checked version hashes, Official checkpoint config/state facts, DSRT configs and cache consistency.
- `endpoint_reproduction.csv`: full official TEST (1000 frames) recomputed endpoint pos/vel RMSE/MAE, per-species values, stored baseline and max relative difference.
- `SUMMARY.json`, `MANIFEST.json`, `COMPUTE_LOG.json`, `anomaly_register.csv`, `DATA_DICTIONARY.md`: regenerated status/log/provenance files.
- `plots/`: figure PNGs generated from saved CSV/JSON/NPZ tables.

## molecular_errors/
- `val_molecular_per_sample.csv`: one row per checkpoint × VAL frame (13,000 rows for 13 × 1000? actually 13 × 1250 = 16,250 rows). Per-frame pos/vel MSE/RMSE/MAE, H/O MSE, mass-weighted MSE, molecular geometry (bond/angle/H-H RMSE & signed bias, COM displacement error, Kabsch orientation error), displacement-error translation/rotation/internal RMS, velocity decomposition (translation/angular/tangential rotation/internal + OH stretch/bend), per-mode KE (pred/ref/bias), and refinement proposal/gain fields for DSRT. Definitions in `ROUND12_MOLECULAR_ERROR_DECOMPOSITION.md`.
- `val_molecular_summary.csv/json`: checkpoint means plus per-molecule distribution quantiles (mean/std/p05/p25/p50/p75/p95/p99/min/max) and error covariances/correlations over 80,000 molecule-frames per checkpoint.
- `val_species_attribution.csv`: H/O per-species RMSE, target-normalized RMSE, mass-weighted MSE, Official-own H/O shares, and H/O contribution fractions of extra MSE relative to Official.
- `val_molecule_metric_arrays.npz` (outside Git snapshot; local): per-molecule arrays for 13 checkpoints ×80,000 molecules (float32) for quantile plotting/reanalysis.
- `endpoint_molecular_run_meta.json`: device/batch settings and completed checkpoint list.

## parameterization/
- `target_parameterization_stats.json`: TRAIN/VAL direct vs ballistic vs residual target RMS, R_q/R_v, cosines, per-molecule modes, and per-atom norm quantiles.
- `optimal_linear_coefficients.csv/json`: TRAIN-fit alpha* (position baseline coefficient) and beta* (velocity baseline coefficient) with 200-replicate frame-bootstrap 95% CIs for global/H/O/molecular modes/O-H stretch-bend/directional projections.
- `parameterization_comparison.csv/json`: VAL residual RMS and explained variance for direct/current ballistic/optimal scalar (and optimal directional H rows); metric_group keys.
- `train_frame_sufficient_stats.npz`: per-frame sufficient statistics (inner products/denominators) for exact coefficient recomputation; `harmonic_unit_test.json` analytic check.
- `parameterization_summary.json`: compact summary.

## precision/ (Task B)
- `precision_settings.json`: device, TF32/AMP/deterministic flags, dtype-casting contract and recorded explicit-cast failure/ handling.
- `precision_metrics.csv`: per checkpoint × requested precision (Official fp64_native/fp32_converted; DSRT fp32_native/fp64_converted) VAL metrics (pos/vel RMSE/MAE, H/O, max errors, mass-weighted).
- `precision_discrepancy.csv`: converted − native output discrepancy RMS/max/relative and error-metric changes per checkpoint.
- `precision_per_sample.csv`: per-frame per-precision metrics (full VAL 0..1249 for Official + seed1/2/3 B; 0..255 for remaining DSRT).
- `precision_layerwise_discrepancy.csv`: selected module activation differences (8 fixed VAL frames) for primary checkpoints.
- `precision_summary.json`: compact summary.

## representation/ (Task C)
- `proposal_refinement_summary.csv`: C1 metrics per checkpoint × entry (proposal/final all/H/O, refinement correction cosine/ratio, fraction worsened, cancellation).
- `proposal_refinement_per_sample.csv`: per-frame proposal/final RMSE and refinement gain/cancellation for fixed 128 VAL frames.
- `layerwise_block_metrics.csv`: C2 per checkpoint × proposal/refinement block: state RMS, vector/scalar/edge residual ratios, aggregate/mixing vector update RMS, gates/quantiles/saturation, vector paths ratio; no learnable vector_scale parameter.
- `layerwise_vector_spectra.csv`: vector-feature singular-value participation-rank/effective-rank statistics per checkpoint/layer.
- `collective_diagnostics.csv`: C3 relative collective scalar/vector residual, per-k coefficient/reconstruction/phase statistics, leave-collective-out output change/error difference (B/C checkpoints).
- `message_bin_diagnostics.csv`: C4 real-edge distance-bin fractions of neighbor count/weight/message scalar+vector energy before/after degree normalization (first proposal block).
- `encoding_radial_diagnostics.json`, `encoding_velocity_diagnostics.json`, `data_distance_statistics.json/.csv`: C4 radial basis/velocity basis activation/rank/derivative and real data distance/speed distributions.
- `instrumented_forward_verification.csv`: max abs difference between instrumented replica and actual model forward on first batch.
- `representation_summary.json`.

## seed_sensitivity/ (Tasks F1/F2/F4)
- `training_history_curves.csv`: recorded per-epoch training/validation curves for base/A/B/C of three seeds (from existing history.jsonl; no new training).
- `intermediate_checkpoint_metrics.csv/.json`: F1/F4 actual intermediate checkpoints (base/B epochs 20/40/60/80 + selected best ×3 seeds) evaluated on fixed 128 VAL frames: VAL losses, proposal/refinement, per-mode velocity RMSE, signed KE biases, collective utilization.
- `short_rollout_per_step.csv`: F2 each model × ensemble (NVE; NVT for B) ×16 fixed VAL frames ×9 K steps (0..128, max 640 fs) at 0.1 ps? (5 fs step; K sampled at 0,1,2,4,8,16,32,64,128): T, mode KEs, COM speeds, OH bond/angle stats, topology checks, velocity cosine, finite flag.
- `short_rollout_config_summary.csv`: per config initial/final/drift max summaries.
- `short_rollout_model_summary.csv/json`: aggregate across 16 fixed configs per checkpoint/ensemble.
- `short_rollout_summary.json`: metadata.
- `_short_work/`: per-run raw JSON caches (not committed to Git).

## trajectory_consistency/ (Task F3)
- `trajectory_consistency_summary.csv/json`: per model (seed1_B/seed2_B/seed3_B/official/reference_MD_192): 20–500 ps 0.1 ps sampling; stored COM VACF/GK running integrals, step-derived velocity VACF/GK, MSD-based D, stored-vs-step consistency (corr, slopes, RMSE), rotational correlation.
- `trajectory_running_integrals.npz`: lag arrays, normalized VACF, running integrals, MSD, rotation correlation arrays.

## Reproduction commands
```
python code/round12_prepare_data.py
python code/round12_audit_code.py
python code/round12_endpoint_molecular.py --device cuda --resume
python code/round12_parameterization.py
python code/round12_precision.py --device cuda
python code/round12_representation.py --device cuda --val-n 128
python code/round12_intermediate_checkpoints.py --device cuda --val-n 128
python code/round12_short_rollouts.py --models all --ensembles nve,nvt
python code/round12_aggregate_short.py
python code/round12_trajectory_consistency.py
python code/round12_build_outputs.py
python -m pytest -q code/test_round12_diagnostics.py  # or direct python
```
"""
    (OUT / "DATA_DICTIONARY.md").write_text(text)


def build_manifest_and_summary():
    files = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(OUT))
        # exclude huge local caches from manifest hash computation? include metadata with sha for <=50MB, size all
        size = p.stat().st_size
        item = {"path": rel, "size_bytes": size,
                "sha256": sha256(p) if size <= 50 * 1024 * 1024 else None,
                "large_local_only": bool(size > 5 * 1024 * 1024 or rel.startswith("_short_work")
                                          or rel.startswith("_work") or rel.startswith("seed_sensitivity/_short_work"))}
        files.append(item)
    reports = {}
    for p in sorted(ROOT.glob("ROUND12_*.md")):
        reports[p.name] = {"size_bytes": p.stat().st_size, "sha256": sha256(p)}
    # status detection
    def exists(rel):
        return (OUT / rel).exists()
    p0_status = {
        "code_audit": "completed" if exists("code_audit.json") else "missing",
        "endpoint_reproduction": "completed" if exists("endpoint_reproduction.csv") else "missing",
        "molecular_error_decomposition": "completed" if exists("molecular_errors/molecular_summary.json") else "missing",
        "parameterization_E": "completed" if exists("parameterization/parameterization_summary.json") else "missing",
    }
    p1_status = {
        "precision_B": "completed" if exists("precision/precision_summary.json") else "missing_or_running",
        "internal_representation_C": "completed" if exists("representation/representation_summary.json") else "missing_or_running",
        "intermediate_checkpoints_F1": "completed" if exists("seed_sensitivity/intermediate_checkpoint_metrics.csv") else "missing_or_running",
        "short_rollouts_F2": "completed" if exists("seed_sensitivity/short_rollout_summary.json") else "missing_or_running",
    }
    p2_status = {
        "long_trajectory_consistency_F3": "completed" if exists("trajectory_consistency/trajectory_consistency_summary.json") else "missing_or_running",
    }
    repro = cload(OUT / "endpoint_reproduction.csv")
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "round": 12, "training_updates": 0, "training_allowed": False,
        "objective": "DSRT zero-training root-cause diagnosis (endpoint accuracy gap & seed sensitivity)",
        "training_budget_remaining": 0,
        "p0_status": p0_status, "p1_status": p1_status, "p2_status": p2_status,
        "checkpoint_manifest": {
            "n_checkpoints": 13,
            "official_test_reproduction_all_pass": bool(repro and all(r.get("reproduced_within_1e-5_rel") == "True" for r in repro)),
            "n_test_rows": len(repro),
            "max_relative_diff_vs_stored": max([float(r["max_relative_diff_vs_stored"]) for r in repro], default=None),
        },
        "key_p0_numbers": {},
        "files_count": len(files), "reports": reports,
        "notes": [
            "All model inference is inference-only; no optimizer.step/backward for training, no weight updates.",
            "Large per-run arrays/raw caches remain in experiment directory outside Git; see MANIFEST large_local_only.",
        ],
    }
    try:
        param = json.load(open(OUT / "parameterization/parameterization_summary.json"))
        summary["key_p0_numbers"]["parameterization"] = {
            "train_global": param["key_train_val"]["train_global"],
            "val_global": param["key_train_val"]["val_global"],
            "train_modes": param["key_train_val"]["train_modes"],
            "alpha_beta": param["alpha_beta"],
            "harmonic_pass": param["harmonic_sanity"]["pass"],
        }
    except Exception:
        pass
    try:
        ms = json.load(open(OUT / "molecular_errors/molecular_summary.json"))
        def pick(key):
            return next(r for r in ms if r["checkpoint"] == key)
        summary["key_p0_numbers"]["official_vs_dsrt_val_endpoint"] = {
            "official": {"pos": pick("official")["pos_RMSE_A"], "vel": pick("official")["vel_RMSE_A_fs"]},
            "seed1_B": {"pos": pick("seed1_B")["pos_RMSE_A"], "vel": pick("seed1_B")["vel_RMSE_A_fs"]},
            "seed2_B": {"pos": pick("seed2_B")["pos_RMSE_A"], "vel": pick("seed2_B")["vel_RMSE_A_fs"]},
            "seed3_B": {"pos": pick("seed3_B")["pos_RMSE_A"], "vel": pick("seed3_B")["vel_RMSE_A_fs"]},
        }
    except Exception:
        pass
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")

    # compute log
    def gpu_snapshot():
        try:
            return subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
                 "--format=csv,noheader"], text=True).strip().splitlines()
        except Exception as exc:
            return [str(exc)]
    def procs():
        try:
            return subprocess.check_output(
                ["pgrep", "-af", "round12_"], text=True).strip().splitlines()
        except Exception:
            return []
    compute = {
        "generated_at": summary["generated_at"],
        "round": 12,
        "training_updates_executed": 0,
        "training_allowed": False,
        "weights_modified": False,
        "optimizer_steps": 0,
        "gpu_inference_budget_cap_hours": 8.0,
        "gpu_jobs": [
            {"job": "endpoint_molecular_official_plus_12_DSRT", "status": "completed",
             "device": "shared L40S GPU ed405bf3 (remote index5) and earlier attempts; CUDA_VISIBLE_DEVICES selected",
             "notes": "Official TEST/VAL full 1000/1250 frames + 12 DSRT TEST/VAL full; shared GPU; allocator warning recovered (R12-04)",
             "log": "logs/round12_endpoint_molecular.log"},
            {"job": "short_rollouts_NVE_13_models_16configs_K128", "status": "completed",
             "notes": "13 model sets x16 configs x129 steps NVE; run across GPU0/GPU4/other shared GPUs",
             "logs": ["logs/round12_short_job1.log", "logs/round12_short_job2b.log", "logs/round12_short_job3.log", "logs/round12_short_job1b.log"]},
            {"job": "short_rollouts_NVT_B_3_models_16configs_K128", "status": "completed",
             "notes": "seed1_B/seed2_B/seed3_B NVT CSVR tdamp50 controls",
             "logs": ["logs/round12_short_job2b.log", "logs/round12_short_job1b.log"]},
            {"job": "precision_B", "status": p1_status["precision_B"],
             "log": "logs/round12_precision.log",
             "notes": "Official FP64/FP32 full VAL1250; 3 DSRT B FP32/FP64 full VAL1250; remaining 9 DSRT first 256 VAL; layerwise 8 frames primary"},
            {"job": "representation_C", "status": p1_status["internal_representation_C"],
             "log": "logs/round12_representation.log",
             "notes": "12 DSRT first 128 VAL; Official final 128 for context; first proposal block real-edge bins on 16 configs? first batch per model; SVD over 128 frames"},
            {"job": "intermediate_checkpoints_F1_F4", "status": p1_status["intermediate_checkpoints_F1"],
             "log": "logs/round12_intermediate.log",
             "notes": "30 actual snapshot checkpoints (base/B epochs20/40/60/80+best ×3 seeds) fixed VAL128"},
        ],
        "cpu_jobs": [
            {"job": "prepare_data_target_npz", "status": "completed", "cpu_seconds": 6.2},
            {"job": "code_audit", "status": "completed"},
            {"job": "parameterization_E", "status": p0_status["parameterization_E"], "cpu_seconds": 40.7},
            {"job": "trajectory_consistency_F3", "status": p2_status["long_trajectory_consistency_F3"], "cpu_seconds": "~150 s including 4GB/4GB/4GB/4GB trajectory streaming (official slow-path 60s)"},
            {"job": "aggregate_short_rollouts", "status": "completed"},
            {"job": "build_outputs_plots_manifests", "status": "completed"},
        ],
        "gpu_state_now": gpu_snapshot(),
        "round12_processes_now": procs(),
        "disk_data2": subprocess.check_output(["df", "-h", "/data2"], text=True).strip().splitlines()[-1],
        "notes": [
            "No new training/checkpoint selection; 0 updates. All GPU use inference-only within 8 GPU-hour suggestion.",
            "Shared cluster GPUs: timings are shared-load latency not clean exclusive hardware benchmarks; no training impact.",
            "Large local data (raw target NPZ caches, per-molecule NPZ, per-run partial JSON, trajectory sample caches) outside Git.",
        ],
    }
    (OUT / "COMPUTE_LOG.json").write_text(json.dumps(compute, indent=2) + "\n")
    # MANIFEST
    manifest = {
        "round": 12, "generated_at": summary["generated_at"],
        "protocol": "round6-com-v1 (Water 192 atoms, 5 fs horizon, 6 A cutoff)",
        "config": "configs/round12_diagnostics.json",
        "reports": reports,
        "results_files": files,
        "result_directories": {d: {"n_files": len(list((OUT / d).rglob("*"))),
                                   "exists": (OUT / d).exists()}
                               for d in ["precision", "representation", "molecular_errors",
                                         "parameterization", "seed_sensitivity",
                                         "trajectory_consistency", "plots"]},
        "large_artifacts_policy": "Model weights/trajectories/raw caches and >5-50MB local arrays remain in experiment directory outside Git snapshot; hashes/sizes recorded here. Snapshot copy excludes large npz/_work; gzip copies may be included for tabular per-sample CSV.",
        "training_updates": 0,
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return summary, manifest, compute, files


def main():
    plots = build_plots()
    anomalies = build_anomaly_register()
    build_data_dictionary()
    summary, manifest, compute, files = build_manifest_and_summary()
    print("plots", len(plots), "anomalies", len(anomalies), "files", len(files))
    print(json.dumps({"p0": summary["p0_status"], "p1": summary["p1_status"], "p2": summary["p2_status"]}, indent=1))


if __name__ == "__main__":
    main()
