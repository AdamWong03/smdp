"""Aggregate Round-13 Stage-1 training/eval/collective/short-rollout outputs.

Reads per-run outputs and the frozen Round-12 Official reference tables only;
writes structured CSV/JSON under results/round13/.  No training or weight edits.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round13_common as R13

OUT = R13.OUT
WORK_EVAL = OUT / "_work/eval"
WORK_SHORT = OUT / "_short_work"
R12 = R13.ROOT / "results/round12"
SEED = 20261222
BOOT_B = int(R13.read_json(R13.CONFIG)["evaluation"]["thresholds_pre_registered"]["paired_bootstrap_reps"])


def write_csv(path: Path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def flatten(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    else:
        out[prefix] = obj


def read_json(path):
    return R13.read_json(path)


def load_curves():
    rows = []
    for run_id in R13.RUN_IDS:
        run_dir = R13.run_dir(run_id)
        meta = read_json(run_dir / "metadata.json")
        p = run_dir / "training_curve.jsonl"
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            flat = {}
            flatten("", r, flat)
            flat.update({"run_id": run_id, "variant": meta["variant"],
                         "seed_name": meta["seed_name"], "seed": meta["seed"],
                         "alpha": meta["alpha"], "beta": meta["beta"]})
            rows.append(flat)
    write_csv(OUT / "learning_curves.csv", rows)
    R13.write_json(OUT / "learning_curves.json", rows)
    return rows


def official_reference():
    val = {}
    ms = read_json(R12 / "molecular_errors/molecular_summary.json")
    off = next(x for x in ms if x["checkpoint"] == "official")
    val_map = {
        "position_RMSE_A": "pos_RMSE_A", "velocity_RMSE_A_fs": "vel_RMSE_A_fs",
        "position_MAE_A": "pos_MAE_A", "velocity_MAE_A_fs": "vel_MAE_A_fs",
        "H_position_RMSE_A": "pos_RMSE_H_A", "O_position_RMSE_A": "pos_RMSE_O_A",
        "H_velocity_RMSE_A_fs": "vel_RMSE_H_A_fs", "O_velocity_RMSE_A_fs": "vel_RMSE_O_A_fs",
    }
    for k, src in val_map.items():
        val[k] = off[src]
    for k in list(off):
        if k.startswith(("bond_length", "angle_", "HH_", "com_displacement",
                         "orientation_error", "disp_error", "vel_", "KE_")):
            val[k] = off[k]
    test = {}
    rows = list(csv.DictReader(open(R12 / "endpoint_reproduction.csv")))
    otr = next(x for x in rows if x["checkpoint"] == "official")
    tmap = {
        "position_RMSE_A": "position_RMSE_A", "velocity_RMSE_A_fs": "velocity_RMSE_A_fs",
        "position_MAE_A": "position_MAE_A", "velocity_MAE_A_fs": "velocity_MAE_A_fs",
        "H_position_RMSE_A": "H_position_RMSE_A", "O_position_RMSE_A": "O_position_RMSE_A",
        "H_velocity_RMSE_A_fs": "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs": "O_velocity_RMSE_A_fs",
        "H_position_MAE_A": "H_position_MAE_A", "O_position_MAE_A": "O_position_MAE_A",
        "H_velocity_MAE_A_fs": "H_velocity_MAE_A_fs", "O_velocity_MAE_A_fs": "O_velocity_MAE_A_fs",
    }
    for k, src in tmap.items():
        test[k] = float(otr[src])
    return {
        "source": {
            "val": "results/round12/molecular_errors/molecular_summary.json [checkpoint=official]",
            "test": "results/round12/endpoint_reproduction.csv [checkpoint=official]",
        },
        "val": val, "test": test,
    }


def load_endpoint_summaries():
    rows = []
    for run_id in R13.RUN_IDS:
        for p in sorted(WORK_EVAL.glob(f"{run_id}__*__*_summary.json")):
            d = read_json(p)
            r = {k: v for k, v in d.items() if not k.startswith("per_frame")}
            r["per_frame_csv_gz"] = str(Path(d["per_frame_csv_gz"]).relative_to(R13.ROOT)) if d.get("per_frame_csv_gz") else None
            rows.append(r)
    # deterministic order: variant, seed, which, split
    def key(r):
        return (R13.VARIANT_ORDER.index(r["variant"]), R13.SEED_ORDER.index(r["seed_name"]),
                {"best": 0, "final": 1}.get(r["which"], 9), {"val": 0, "test": 1}.get(r["split"], 9))
    rows.sort(key=key)
    return rows


def write_relative_changes(rows, official):
    metric_keys = [
        "position_RMSE_A", "velocity_RMSE_A_fs",
        "H_position_RMSE_A", "O_position_RMSE_A",
        "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs",
        "position_MAE_A", "velocity_MAE_A_fs",
        "mass_weighted_position_RMSE_A", "mass_weighted_velocity_RMSE_A_fs",
        "proposal_position_RMSE_A", "proposal_velocity_RMSE_A_fs",
        "proposal_H_position_RMSE_A", "proposal_O_position_RMSE_A",
        "proposal_H_velocity_RMSE_A_fs", "proposal_O_velocity_RMSE_A_fs",
        "bond_length_RMSE_A", "angle_RMSE_deg", "HH_RMSE_A",
        "com_displacement_RMSE_A", "orientation_error_deg_mean",
        "disp_error_trans_RMS_A", "disp_error_rot_RMS_A", "disp_error_internal_RMS_A",
        "vel_trans_RMS_A_fs", "vel_rot_tangential_RMS_A_fs", "vel_internal_RMS_A_fs",
        "vel_OH_stretch_RMS_A_fs", "vel_bend_RMS_A_fs",
        "KE_trans_MAE_per_molecule_eV", "KE_rot_MAE_per_molecule_eV",
        "KE_internal_MAE_per_molecule_eV", "KE_total_MAE_per_molecule_eV",
    ]
    index = {(r["run_id"], r["which"], r["split"]): r for r in rows}
    out = []
    for r in rows:
        off = official.get(r["split"], {})
        p0 = index.get((f"P0_{r['seed_name']}", r["which"], r["split"]))
        for k in metric_keys:
            if k not in r or r[k] is None:
                continue
            val = float(r[k])
            ov = off.get(k)
            p0v = p0.get(k) if p0 is not None and p0.get(k) is not None else None
            rec = {
                "run_id": r["run_id"], "variant": r["variant"], "seed_name": r["seed_name"],
                "which": r["which"], "split": r["split"], "metric": k, "value": val,
                "official_value": float(ov) if ov is not None else None,
                "p0_same_seed_value": float(p0v) if p0v is not None else None,
                "pct_change_vs_official": (100.0 * (val - float(ov)) / float(ov)) if ov not in (None, 0) else None,
                "pct_improvement_vs_p0_same_seed": (100.0 * (float(p0v) - val) / float(p0v)) if p0v not in (None, 0) else None,
            }
            out.append(rec)
    write_csv(OUT / "relative_changes.csv", out)
    R13.write_json(OUT / "official_reference.json", official)
    return out


def read_per_frame(run_id, which, split, cols):
    p = WORK_EVAL / f"{run_id}__{which}__{split}_per_frame.csv.gz"
    data = {c: [] for c in cols}
    with gzip.open(p, "rt", newline="") as f:
        for row in csv.DictReader(f):
            for c in cols:
                data[c].append(float(row[c]))
    return {c: np.asarray(v, dtype=np.float64) for c, v in data.items()}


def bootstrap_significance(rows):
    metrics = {
        "position_RMSE_A": "final_pos_RMSE_A",
        "velocity_RMSE_A_fs": "final_vel_RMSE_A_fs",
        "H_position_RMSE_A": "final_H_pos_RMSE_A",
        "O_position_RMSE_A": "final_O_pos_RMSE_A",
        "H_velocity_RMSE_A_fs": "final_H_vel_RMSE_A_fs",
        "O_velocity_RMSE_A_fs": "final_O_vel_RMSE_A_fs",
    }
    thresholds = R13.read_json(R13.CONFIG)["evaluation"]["thresholds_pre_registered"]
    by_seed_rows = []
    summary_rows = []
    # pre-generate identical paired resample indices per split/seed using fixed RNG
    idx_cache = {}
    for split in ("val", "test"):
        n = 1250 if split == "val" else 1000
        for si, seed_name in enumerate(R13.SEED_ORDER):
            rng = np.random.default_rng(SEED + (100000 if split == "test" else 0) + si * 1000)
            idx_cache[(split, seed_name)] = rng.integers(0, n, size=(BOOT_B, n), dtype=np.int32)
    for variant in ("P1", "P2", "P3"):
        for split in ("val", "test"):
            for mkey, col in metrics.items():
                seed_records = []
                for seed_name in R13.SEED_ORDER:
                    p0_id = f"P0_{seed_name}"
                    v_id = f"{variant}_{seed_name}"
                    a0 = read_per_frame(p0_id, "best", split, {col})[col]
                    av = read_per_frame(v_id, "best", split, {col})[col]
                    assert len(a0) == len(av)
                    mse0 = a0 ** 2; msev = av ** 2
                    rmse0 = float(np.sqrt(mse0.mean()))
                    rmsev = float(np.sqrt(msev.mean()))
                    rel_imp = 100.0 * (rmse0 - rmsev) / rmse0
                    idx = idx_cache[(split, seed_name)]
                    # resample paired frames; all frames equal atom counts
                    m0_b = mse0[idx].mean(axis=1)
                    mv_b = msev[idx].mean(axis=1)
                    r0_b = np.sqrt(m0_b); rv_b = np.sqrt(mv_b)
                    diff_b = rv_b - r0_b
                    rel_b = 100.0 * (r0_b - rv_b) / np.maximum(r0_b, 1e-30)
                    diff_lo, diff_hi = np.percentile(diff_b, [2.5, 97.5])
                    rel_lo, rel_hi = np.percentile(rel_b, [2.5, 97.5])
                    ci_excl_zero = bool(diff_hi < 0.0 or diff_lo > 0.0)
                    significant_improvement = bool(diff_hi < 0.0)
                    meets_pct = bool(rel_imp >= thresholds["practical_relative_rmse_improvement_pct"])
                    rec = {
                        "variant": variant, "seed_name": seed_name, "split": split,
                        "metric": mkey, "n_frames": int(len(a0)),
                        "p0_RMSE": rmse0, "variant_RMSE": rmsev,
                        "delta_RMSE_variant_minus_p0": rmsev - rmse0,
                        "relative_improvement_pct": rel_imp,
                        "bootstrap_reps": BOOT_B,
                        "bootstrap_delta_RMSE_ci95_low": float(diff_lo),
                        "bootstrap_delta_RMSE_ci95_high": float(diff_hi),
                        "bootstrap_relative_improvement_ci95_low_pct": float(rel_lo),
                        "bootstrap_relative_improvement_ci95_high_pct": float(rel_hi),
                        "ci95_excludes_zero": ci_excl_zero,
                        "significant_improvement_ci95": significant_improvement,
                        "meets_2pct_practical_threshold": meets_pct,
                        "seed_pass_threshold": bool(meets_pct and significant_improvement),
                    }
                    by_seed_rows.append(rec); seed_records.append(rec)
                rels = [r["relative_improvement_pct"] for r in seed_records]
                summary_rows.append({
                    "variant": variant, "split": split, "metric": mkey,
                    "seed1_relative_improvement_pct": seed_records[0]["relative_improvement_pct"],
                    "seed2_relative_improvement_pct": seed_records[1]["relative_improvement_pct"],
                    "seed_mean_relative_improvement_pct": float(np.mean(rels)),
                    "seed1_seed_pass_threshold": seed_records[0]["seed_pass_threshold"],
                    "seed2_seed_pass_threshold": seed_records[1]["seed_pass_threshold"],
                    "n_seeds_pass_threshold": int(sum(r["seed_pass_threshold"] for r in seed_records)),
                    "both_seeds_pass_threshold": bool(all(r["seed_pass_threshold"] for r in seed_records)),
                    "both_seeds_improve_any_pct": bool(all(x > 0 for x in rels)),
                    "threshold_relative_pct": thresholds["practical_relative_rmse_improvement_pct"],
                    "threshold_definition": "per seed: relative RMSE improvement >=2% AND paired-frame bootstrap 95% CI of variant-minus-P0 RMSE excludes 0 on improvement side; both seeds required",
                })
    write_csv(OUT / "significance_by_seed.csv", by_seed_rows)
    write_csv(OUT / "significance_summary.csv", summary_rows)
    R13.write_json(OUT / "significance_tests.json", {
        "bootstrap_method": "paired frame bootstrap, 2000 resamples, same fixed resample indices across metrics/variants within split/seed; RMSE computed as sqrt(mean per-frame MSE), equal atom counts per frame",
        "pre_registered_threshold": thresholds,
        "by_seed": by_seed_rows, "summary": summary_rows,
        "caveat": "n=2 seeds; descriptive seed-consistency, not population-level inference",
    })
    return summary_rows, by_seed_rows


def load_collective():
    rows = []
    for run_id in R13.RUN_IDS:
        p = WORK_EVAL / f"{run_id}__collective.json"
        d = read_json(p)
        meta = read_json(R13.run_dir(run_id) / "metadata.json")
        for label, m in d.items():
            r = {"run_id": run_id, "variant": meta["variant"], "seed_name": meta["seed_name"],
                 "seed": meta["seed"], **m}
            rows.append(r)
    def key(r):
        return (R13.VARIANT_ORDER.index(r["variant"]), R13.SEED_ORDER.index(r["seed_name"]),
                {"epoch20": 0, "best": 1}.get(r["label"], 9))
    rows.sort(key=key)
    write_csv(OUT / "collective_summary.csv", rows)
    # seed gaps
    gaps = []
    metrics = [
        "collective_scalar_relative_residual_RMS", "collective_vector_relative_residual_RMS",
        "collective_output_change_position_RMS_A", "collective_output_change_velocity_RMS_A_fs",
        "delta_position_RMSE_with_minus_without_collective_A",
        "delta_velocity_RMSE_with_minus_without_collective_A_fs",
    ]
    idx = {(r["variant"], r["seed_name"], r["label"]): r for r in rows}
    for variant in R13.VARIANT_ORDER:
        for label in ("epoch20", "best"):
            a = idx.get((variant, "seed1", label)); b = idx.get((variant, "seed2", label))
            if not a or not b:
                continue
            for m in metrics:
                va, vb = float(a[m]), float(b[m])
                gaps.append({
                    "variant": variant, "label": label, "metric": m,
                    "seed1_value": va, "seed2_value": vb,
                    "seed1_minus_seed2": va - vb, "abs_seed_gap": abs(va - vb),
                    "ratio_seed1_over_seed2": (va / vb) if vb != 0 else None,
                })
    write_csv(OUT / "collective_seed_gap.csv", gaps)
    R13.write_json(OUT / "collective_summary.json", {
        "rows": rows, "seed_gaps": gaps,
    })
    return rows, gaps


def load_short_rollouts():
    # Official paired reference from Round12 (same 16 fixed VAL configs, NVE).
    off_rows = list(csv.DictReader(open(R12 / "seed_sensitivity/short_rollout_config_summary.csv")))
    official = {int(r["config_index"]): r for r in off_rows
                if r["checkpoint"] == "official" and r["ensemble"] == "nve"}
    assert len(official) == 16, len(official)
    config_rows = []
    model_rows = []
    per_step_rows = []
    paired_rows = []
    for run_id in R13.RUN_IDS:
        meta = read_json(R13.run_dir(run_id) / "metadata.json")
        for p in sorted(WORK_SHORT.glob(f"{run_id}__*__config_summaries.json")):
            d = read_json(p)
            which = d["which"]
            recs = d["rows"]
            for rec in recs:
                ci = int(rec["config_index"])
                off = official[ci]
                off_final = float(off["final_KE_internal_eV"])
                off_delta = float(off["delta_final_minus_initial_KE_internal_eV"])
                rec2 = {
                    "run_id": run_id, "variant": d["variant"], "seed_name": d["seed_name"],
                    "seed": d["seed"], "which": which, "checkpoint_step": d["checkpoint_step"],
                    "alpha": d["alpha"], "beta": d["beta"], **rec,
                    "official_final_KE_internal_eV": off_final,
                    "official_delta_final_minus_initial_KE_internal_eV": off_delta,
                    "paired_final_KE_internal_diff_vs_official_eV": float(rec["final_KE_internal_eV"]) - off_final,
                    "paired_delta_KE_internal_diff_vs_official_eV": (
                        float(rec["delta_final_minus_initial_KE_internal_eV"]) - off_delta),
                }
                config_rows.append(rec2)
                paired_rows.append({
                    "run_id": run_id, "variant": d["variant"], "seed_name": d["seed_name"],
                    "seed": d["seed"], "which": which, "checkpoint_step": d["checkpoint_step"],
                    "config_index": ci, "frame": rec["frame"],
                    "model_final_KE_internal_eV": rec["final_KE_internal_eV"],
                    "official_final_KE_internal_eV": off_final,
                    "paired_internal_KE_drift_eV": float(rec2["paired_final_KE_internal_diff_vs_official_eV"]),
                    "model_delta_KE_internal_eV": rec["delta_final_minus_initial_KE_internal_eV"],
                    "official_delta_KE_internal_eV": off_delta,
                    "paired_delta_KE_drift_eV": float(rec2["paired_delta_KE_internal_diff_vs_official_eV"]),
                })
            # per-step rows
            sp = WORK_SHORT / f"{run_id}__{which}__rows.json"
            if sp.exists():
                for r in read_json(sp):
                    per_step_rows.append({"run_id": run_id, "variant": d["variant"],
                                          "seed_name": d["seed_name"], "seed": d["seed"],
                                          "which": which, "checkpoint_step": d["checkpoint_step"], **r})
            # model aggregate
            paired_cfg = [r["paired_internal_KE_drift_eV"] for r in paired_rows
                          if r["run_id"] == run_id and r["which"] == which]
            paired_delta_cfg = [r["paired_delta_KE_drift_eV"] for r in paired_rows
                                if r["run_id"] == run_id and r["which"] == which]
            p_arr = np.asarray(paired_cfg, dtype=np.float64)
            # paired bootstrap CI over 16 configs
            rng = np.random.default_rng(SEED + 7)
            idx = rng.integers(0, len(p_arr), size=(2000, len(p_arr)))
            boot = p_arr[idx].mean(axis=1)
            ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
            finite_all = bool(all(r["finite_all"] for r in recs))
            failed_steps = [int(r["failed_step"]) for r in recs if int(r["failed_step"]) != -1]
            row = {
                "run_id": run_id, "variant": d["variant"], "seed_name": d["seed_name"],
                "seed": d["seed"], "which": which, "checkpoint_step": d["checkpoint_step"],
                "alpha": d["alpha"], "beta": d["beta"],
                "n_configs": len(recs), "all_finite_configs": finite_all,
                "n_failed_configs": int(len(failed_steps)),
                "max_failed_step": int(max(failed_steps)) if failed_steps else -1,
                "max_original_OH_A": float(max(r["max_original_OH_A"] for r in recs)),
                "max_nearest_OH_A": float(max(r["max_nearest_OH_A"] for r in recs)),
                "total_K_points_with_original_OH_gt1p3": int(sum(r["n_K_with_original_OH_gt1p3"] for r in recs)),
                "total_nearest_O_changed_events": int(sum(r["sum_nearest_O_changed_across_K"] for r in recs)),
                "max_nearest_O_changed_any_K": int(max(r["max_nearest_O_changed_any_K"] for r in recs)),
                "final_T_K_mean": float(np.mean([float(r["final_T_K"]) for r in recs])),
                "final_T_K_std": float(np.std([float(r["final_T_K"]) for r in recs], ddof=1)),
                "delta_T_K_mean": float(np.mean([float(r["delta_final_minus_initial_T_K"]) for r in recs])),
                "final_KE_internal_eV_mean": float(np.mean([float(r["final_KE_internal_eV"]) for r in recs])),
                "delta_KE_internal_eV_mean": float(np.mean([float(r["delta_final_minus_initial_KE_internal_eV"]) for r in recs])),
                "delta_KE_total_eV_mean": float(np.mean([float(r["delta_final_minus_initial_KE_total_eV"]) for r in recs])),
                "delta_KE_translation_eV_mean": float(np.mean([float(r["delta_final_minus_initial_KE_translation_eV"]) for r in recs])),
                "delta_KE_rotation_eV_mean": float(np.mean([float(r["delta_final_minus_initial_KE_rotation_eV"]) for r in recs])),
                "paired_internal_KE_drift_vs_official_mean_eV": float(p_arr.mean()),
                "paired_internal_KE_drift_vs_official_std_eV": float(p_arr.std(ddof=1)),
                "paired_internal_KE_drift_vs_official_median_eV": float(np.median(p_arr)),
                "paired_internal_KE_drift_vs_official_min_eV": float(p_arr.min()),
                "paired_internal_KE_drift_vs_official_max_eV": float(p_arr.max()),
                "paired_internal_KE_drift_bootstrap95_low_eV": float(ci_lo),
                "paired_internal_KE_drift_bootstrap95_high_eV": float(ci_hi),
                "paired_delta_KE_internal_drift_vs_official_mean_eV": float(np.mean(paired_delta_cfg)),
                "paired_delta_KE_internal_drift_vs_official_std_eV": float(np.std(paired_delta_cfg, ddof=1)),
                "final_velocity_cos_v0_vt_mean": float(np.mean([float(r["final_velocity_cos_v0_vt"]) for r in recs])),
            }
            model_rows.append(row)
    def key(r):
        return (R13.VARIANT_ORDER.index(r["variant"]), R13.SEED_ORDER.index(r["seed_name"]),
                {"best": 0, "final": 1}.get(r["which"], 9))
    config_rows.sort(key=key)
    paired_rows.sort(key=key)
    model_rows.sort(key=key)
    per_step_rows.sort(key=lambda r: (R13.VARIANT_ORDER.index(r["variant"]),
                                      R13.SEED_ORDER.index(r["seed_name"]), r["which"],
                                      int(r["config_index"]), int(r["step"])))
    write_csv(OUT / "short_rollout_config_summary.csv", config_rows)
    write_csv(OUT / "paired_internal_KE_by_config.csv", paired_rows)
    write_csv(OUT / "short_rollout_model_summary.csv", model_rows)
    write_csv(OUT / "short_rollout_per_step.csv", per_step_rows)
    R13.write_json(OUT / "short_rollout_model_summary.json", model_rows)
    # seed gaps in paired internal KE drift
    gaps = []
    idx = {(r["variant"], r["seed_name"], r["which"]): r for r in model_rows}
    for variant in R13.VARIANT_ORDER:
        for which in ("best", "final"):
            a = idx.get((variant, "seed1", which)); b = idx.get((variant, "seed2", which))
            if not a or not b:
                continue
            va = a["paired_internal_KE_drift_vs_official_mean_eV"]
            vb = b["paired_internal_KE_drift_vs_official_mean_eV"]
            gaps.append({
                "variant": variant, "which": which,
                "seed1_paired_KE_drift_mean_eV": va, "seed2_paired_KE_drift_mean_eV": vb,
                "seed1_minus_seed2_eV": va - vb, "abs_seed_gap_eV": abs(va - vb),
                "seed1_delta_T_mean_K": a["delta_T_K_mean"], "seed2_delta_T_mean_K": b["delta_T_K_mean"],
                "seed1_collective_note": "see collective_seed_gap.csv",
            })
    write_csv(OUT / "short_rollout_seed_gap.csv", gaps)
    return config_rows, model_rows, gaps


def build_run_summary(curves, endpoint_rows):
    rows = []
    for run_id in R13.RUN_IDS:
        run_dir = R13.run_dir(run_id)
        meta = read_json(run_dir / "metadata.json")
        comp = read_json(run_dir / "stage1_complete.json")
        best = read_json(run_dir / "best_meta.json")
        # best endpoint val/test
        best_val = next((r for r in endpoint_rows if r["run_id"] == run_id and r["which"] == "best" and r["split"] == "val"), None)
        best_test = next((r for r in endpoint_rows if r["run_id"] == run_id and r["which"] == "best" and r["split"] == "test"), None)
        rows.append({
            "run_id": run_id, "variant": meta["variant"], "seed_name": meta["seed_name"],
            "seed": meta["seed"], "alpha": meta["alpha"], "beta": meta["beta"],
            "parameters": meta["parameters"], "init_state_sha256": meta["init_state_sha256"],
            "first_batch_sha256": meta["first_batch_sha256"],
            "optimizer_steps": comp["optimizer_steps"],
            "best_step": comp["best_step"], "best_selection_loss": comp["best_selection_loss"],
            "final_lr_after_stage1": comp["final_lr_after_stage1"],
            "scheduler_total_steps": comp["scheduler_total_steps"],
            "epoch20_checkpoint_exists": (run_dir / "checkpoints/epoch_0020.pt").exists(),
            "stage1_final_exists": (run_dir / "stage1_final.pt").exists(),
            "best_val_position_RMSE_A": best_val["position_RMSE_A"] if best_val else None,
            "best_val_velocity_RMSE_A_fs": best_val["velocity_RMSE_A_fs"] if best_val else None,
            "best_val_H_position_RMSE_A": best_val["H_position_RMSE_A"] if best_val else None,
            "best_val_O_position_RMSE_A": best_val["O_position_RMSE_A"] if best_val else None,
            "best_test_position_RMSE_A": best_test["position_RMSE_A"] if best_test else None,
            "best_test_velocity_RMSE_A_fs": best_test["velocity_RMSE_A_fs"] if best_test else None,
            "best_test_H_position_RMSE_A": best_test["H_position_RMSE_A"] if best_test else None,
            "best_test_O_position_RMSE_A": best_test["O_position_RMSE_A"] if best_test else None,
            "elapsed_seconds": comp["elapsed_seconds"],
            "completed_at": comp["completed_at"],
        })
    write_csv(OUT / "run_summary.csv", rows)
    R13.write_json(OUT / "run_summary.json", rows)
    # seed alignment audit: identical init state and first batch across variants within seed
    audit = {}
    for seed_name in R13.SEED_ORDER:
        rs = [r for r in rows if r["seed_name"] == seed_name]
        audit[seed_name] = {
            "init_state_sha_unique": sorted(set(r["init_state_sha256"] for r in rs)),
            "init_state_identical_all_variants": len(set(r["init_state_sha256"] for r in rs)) == 1,
            "first_batch_sha_unique": sorted(set(r["first_batch_sha256"] for r in rs)),
            "first_batch_identical_all_variants": len(set(r["first_batch_sha256"] for r in rs)) == 1,
            "variant_runs": [r["run_id"] for r in rs],
        }
    R13.write_json(OUT / "seed_alignment_audit.json", audit)
    return rows, audit


def build_answers(endpoint_rows, sig_summary, collective_gap, short_gap):
    # (a) threshold evaluation per variant/split/metric
    a_summary = {}
    for v in ("P1", "P2", "P3"):
        a_summary[v] = {}
        for split in ("val", "test"):
            recs = [r for r in sig_summary if r["variant"] == v and r["split"] == split]
            a_summary[v][split] = {r["metric"]: {
                "seed1_rel_improvement_pct": r["seed1_relative_improvement_pct"],
                "seed2_rel_improvement_pct": r["seed2_relative_improvement_pct"],
                "seed_mean_rel_improvement_pct": r["seed_mean_relative_improvement_pct"],
                "both_seeds_pass_threshold": r["both_seeds_pass_threshold"],
            } for r in recs}
    # (b) O vs H improvement by variant/seed/split
    rel_rows = list(csv.DictReader(open(OUT / "relative_changes.csv")))
    rel_idx = {(r["run_id"], r["which"], r["split"], r["metric"]): r for r in rel_rows}
    b_summary = {}
    for v in ("P1", "P2", "P3"):
        b_summary[v] = {}
        for seed_name in R13.SEED_ORDER:
            rid = f"{v}_{seed_name}"
            b_summary[v][seed_name] = {}
            for split in ("val", "test"):
                rec = {}
                for met in ("H_position_RMSE_A", "O_position_RMSE_A",
                            "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs",
                            "position_RMSE_A", "velocity_RMSE_A_fs"):
                    rr = rel_idx.get((rid, "best", split, met))
                    if rr:
                        rec[met] = {
                            "value": float(rr["value"]),
                            "p0_same_seed_value": float(rr["p0_same_seed_value"]),
                            "pct_improvement_vs_p0_same_seed": float(rr["pct_improvement_vs_p0_same_seed"]),
                            "pct_change_vs_official": float(rr["pct_change_vs_official"]) if rr["pct_change_vs_official"] not in ("", None) else None,
                        }
                b_summary[v][seed_name][split] = rec
    # (c) seed gap in collective residual and short drift per variant
    c_summary = {}
    for v in R13.VARIANT_ORDER:
        c_summary[v] = {}
        for label in ("epoch20", "best"):
            g = next((x for x in collective_gap if x["variant"] == v and x["label"] == label
                      and x["metric"] == "collective_scalar_relative_residual_RMS"), None)
            if g:
                c_summary[v][f"collective_scalar_residual_{label}"] = g
        sg = next((x for x in short_gap if x["variant"] == v and x["which"] == "best"), None)
        if sg:
            c_summary[v]["short_rollout_best"] = sg
    ans = {"a_thresholds": a_summary, "b_HO_improvement": b_summary, "c_seed_gaps": c_summary}
    R13.write_json(OUT / "q_answers.json", ans)
    return ans


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("[agg] curves", flush=True)
    curves = load_curves()
    print("[agg] endpoint summaries", flush=True)
    endpoint_rows = load_endpoint_summaries()
    write_csv(OUT / "endpoint_summary.csv", endpoint_rows)
    R13.write_json(OUT / "endpoint_summary.json", endpoint_rows)
    official = official_reference()
    rel = write_relative_changes(endpoint_rows, official)
    print("[agg] significance bootstrap", flush=True)
    sig_summary, sig_seed = bootstrap_significance(endpoint_rows)
    print("[agg] collective", flush=True)
    coll_rows, coll_gap = load_collective()
    print("[agg] short rollouts", flush=True)
    short_cfg, short_model, short_gap = load_short_rollouts()
    print("[agg] run summary / answers", flush=True)
    run_summary, seed_audit = build_run_summary(curves, endpoint_rows)
    ans = build_answers(endpoint_rows, sig_summary, coll_gap, short_gap)
    R13.write_json(OUT / "aggregation_metadata.json", {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_curve_rows": len(curves), "n_endpoint_rows": len(endpoint_rows),
        "n_significance_summary_rows": len(sig_summary),
        "n_collective_rows": len(coll_rows), "n_short_model_rows": len(short_model),
        "n_relative_change_rows": len(rel),
    })
    print("[agg] DONE", len(curves), len(endpoint_rows), len(sig_summary), len(coll_rows), len(short_model), flush=True)


if __name__ == "__main__":
    main()
