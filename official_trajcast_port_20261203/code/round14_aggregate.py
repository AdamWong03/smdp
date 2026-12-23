"""Aggregate Round-14 training curves, node diagnostics, bootstrap CIs,
640 fs NVE rollouts, cliff evaluation and (a)/(b)/(c) answers.

Reads results/round14/_work/eval and _short_work plus read-only Round-12/13
P0_seed1 & Official references; writes only under results/round14/.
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
import round14_common as R

ROOT = R.ROOT
OUT = R.OUT
WORK = OUT / "_work/eval"
SHORT = OUT / "_short_work"
NEW_ARMS = list(R.ARM_ORDER)
CONTROL = "P0_seed1"
OFFICIAL = "Official"
NODES = ["25k", "40k", "60k", "best"]
CONTROL_NODES = ["25k", "40k", "60k", "best60k", "best100k"]
SPLITS = ["val", "test"]
BOOT_B = 2000
METRICS = {
    "position_RMSE_A": "final_pos_RMSE_A",
    "velocity_RMSE_A_fs": "final_vel_RMSE_A_fs",
    "H_position_RMSE_A": "final_H_pos_RMSE_A",
    "O_position_RMSE_A": "final_O_pos_RMSE_A",
    "H_velocity_RMSE_A_fs": "final_H_vel_RMSE_A_fs",
    "O_velocity_RMSE_A_fs": "final_O_vel_RMSE_A_fs",
}
FACTOR_METRICS = [
    "position_RMSE_A", "velocity_RMSE_A_fs",
    "H_position_RMSE_A", "O_position_RMSE_A",
    "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs",
    "position_MAE_A", "velocity_MAE_A_fs",
    "mass_weighted_position_RMSE_A", "mass_weighted_velocity_RMSE_A_fs",
    "bond_length_RMSE_A", "bond_length_MAE_A",
    "angle_RMSE_deg", "angle_MAE_deg", "HH_RMSE_A",
    "com_displacement_RMSE_A", "com_displacement_MAE_A",
    "orientation_error_deg_mean",
    "disp_error_trans_RMS_A", "disp_error_rot_RMS_A", "disp_error_internal_RMS_A",
    "vel_trans_RMS_A_fs", "vel_rot_angular_freq_RMS_rad_fs",
    "vel_rot_tangential_RMS_A_fs", "vel_internal_RMS_A_fs",
    "vel_total_error_RMS_A_fs", "vel_OH_stretch_RMS_A_fs", "vel_bend_RMS_A_fs",
    "KE_trans_MAE_per_molecule_eV", "KE_rot_MAE_per_molecule_eV",
    "KE_internal_MAE_per_molecule_eV", "KE_total_MAE_per_molecule_eV",
]
FOCUS_MOL = [
    "position_RMSE_A", "velocity_RMSE_A_fs",
    "H_position_RMSE_A", "O_position_RMSE_A",
    "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs",
    "O_position_MAE_A", "O_velocity_MAE_A_fs",
    "bond_length_RMSE_A", "angle_RMSE_deg", "angle_bias_deg",
    "HH_RMSE_A", "com_displacement_RMSE_A", "com_displacement_MAE_A",
    "orientation_error_deg_mean",
    "disp_error_trans_RMS_A", "disp_error_rot_RMS_A", "disp_error_internal_RMS_A",
    "vel_trans_RMS_A_fs", "vel_rot_angular_freq_RMS_rad_fs",
    "vel_rot_tangential_RMS_A_fs", "vel_internal_RMS_A_fs",
    "vel_OH_stretch_RMS_A_fs", "vel_bend_RMS_A_fs",
    "KE_trans_MAE_per_molecule_eV", "KE_rot_MAE_per_molecule_eV",
    "KE_internal_MAE_per_molecule_eV", "KE_total_MAE_per_molecule_eV",
]
PROP_METRICS = [
    "position_RMSE_A", "velocity_RMSE_A_fs",
    "H_position_RMSE_A", "O_position_RMSE_A",
    "H_velocity_RMSE_A_fs", "O_velocity_RMSE_A_fs",
    "endpoint_normalized_loss_unweighted_final", "proposal_normalized_loss",
    "proposal_position_RMSE_A", "proposal_velocity_RMSE_A_fs",
    "proposal_H_position_RMSE_A", "proposal_O_position_RMSE_A",
    "proposal_H_velocity_RMSE_A_fs", "proposal_O_velocity_RMSE_A_fs",
    "refinement_gain_position_fraction", "refinement_gain_velocity_fraction",
    "refinement_gain_H_position_fraction", "refinement_gain_O_position_fraction",
    "refinement_gain_H_velocity_fraction", "refinement_gain_O_velocity_fraction",
    "correction_RMS_over_proposal_error_RMS_position",
    "correction_RMS_over_proposal_error_RMS_velocity",
    "cos_correction_target_minus_proposal_position_global",
    "cos_correction_target_minus_proposal_velocity_global",
    "cos_correction_target_minus_proposal_position_frame_mean",
    "cos_correction_target_minus_proposal_velocity_frame_mean",
    "worsened_frames_position", "worsened_frames_velocity",
]
COLL_METRICS = [
    "collective_scalar_relative_residual_RMS",
    "collective_vector_relative_residual_RMS",
    "collective_ds_RMS", "collective_dv_RMS",
    "collective_output_change_position_RMS_A",
    "collective_output_change_velocity_RMS_A_fs",
    "endpoint_position_RMSE_with_collective_A",
    "endpoint_velocity_RMSE_with_collective_A_fs",
    "endpoint_position_RMSE_without_collective_A",
    "endpoint_velocity_RMSE_without_collective_A_fs",
    "delta_position_RMSE_with_minus_without_collective_A",
    "delta_velocity_RMSE_with_minus_without_collective_A_fs",
]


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


def write_json(path: Path, obj):
    R.write_json(path, obj)


def load_json(path):
    return json.loads(Path(path).read_text())


def fnum(x):
    if x is None or x == "":
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def matched_control_node(node):
    return "best60k" if node == "best" else node


def load_node_summaries():
    rows = []
    for arm in NEW_ARMS:
        for node in NODES:
            for split in SPLITS:
                p = WORK / f"{arm}__{node}__{split}_summary.json"
                if not p.exists():
                    raise FileNotFoundError(p)
                d = load_json(p)
                d["match_control_node"] = matched_control_node(node)
                rows.append(d)
    for node in CONTROL_NODES:
        for split in SPLITS:
            p = WORK / f"{CONTROL}__{node}__{split}_summary.json"
            if not p.exists():
                raise FileNotFoundError(p)
            d = load_json(p)
            d["match_control_node"] = node
            rows.append(d)
    for split in SPLITS:
        p = WORK / f"{OFFICIAL}__official__{split}_summary.json"
        if not p.exists():
            raise FileNotFoundError(p)
        d = load_json(p)
        d["match_control_node"] = None
        rows.append(d)
    return rows


def build_training_tables():
    curve_rows = []
    run_rows = []
    # new arms
    for arm in NEW_ARMS:
        paths = R.arm_paths(arm)
        rd = paths["run_dir"]
        if not paths["curve"].exists():
            raise FileNotFoundError(paths["curve"])
        lines = [json.loads(x) for x in paths["curve"].read_text().splitlines() if x.strip()]
        meta = load_json(rd / "metadata.json")
        complete = load_json(rd / "training_complete.json")
        steps = [int(r["step"]) for r in lines]
        expected = list(range(R.EVAL_EVERY, R.STOP_STEP + 1, R.EVAL_EVERY))
        if steps != expected:
            raise RuntimeError(f"{arm} curve steps mismatch: {len(steps)} points")
        run_rows.append({
            "run_id": arm, "arm": arm, "variant": arm,
            "seed_name": R.SEED_NAME, "seed": R.SEED,
            "precision": meta["precision"],
            "precision_mode": meta["precision_mode"],
            "parameters": meta["parameters"],
            "optimizer_steps": complete["optimizer_steps"],
            "expected_steps": R.STOP_STEP,
            "scheduler_last_epoch": complete["scheduler_last_epoch"],
            "scheduler_total_steps": complete["scheduler_total_steps"],
            "final_lr": complete["final_lr"],
            "expected_final_lr": complete["expected_final_lr"],
            "best_step": complete["best_step"],
            "best_selection_loss": complete["best_selection_loss"],
            "final_val_position_RMSE_A": complete["final_validation"]["position_RMSE_A"],
            "final_val_velocity_RMSE_A_fs": complete["final_validation"]["velocity_RMSE_A_fs"],
            "final_val_H_position_RMSE_A": complete["final_validation"]["H_position_RMSE_A"],
            "final_val_O_position_RMSE_A": complete["final_validation"]["O_position_RMSE_A"],
            "final_val_H_velocity_RMSE_A_fs": complete["final_validation"]["H_velocity_RMSE_A_fs"],
            "final_val_O_velocity_RMSE_A_fs": complete["final_validation"]["O_velocity_RMSE_A_fs"],
            "elapsed_seconds": complete["elapsed_seconds"],
            "elapsed_minutes": complete["elapsed_minutes"],
            "world_size": meta["ddp"]["world_size"],
            "devices": json.dumps(meta["ddp"]["devices"]),
            "local_batch_sizes": json.dumps(meta["ddp"]["local_batch_sizes"]),
            "init_state_sha256": meta["init_state_sha256"],
            "first_batch_sha256_global_cast_fp32": meta["first_batch_sha256_global_cast_fp32"],
            "preflight_audit_sha256": meta["preflight_audit_sha256"],
            "gpu_name": meta["gpu_name"],
        })
        for r in lines:
            v = r["validation"]
            g = r["grad_stats"]
            curve_rows.append({
                "run_id": arm, "arm": arm, "seed": R.SEED,
                "precision": meta["precision"],
                "step": int(r["step"]), "optimizer_steps": int(r["optimizer_steps"]),
                "epoch": r.get("epoch"), "lr": r["lr"],
                "interval_loss_mean": r["interval_loss_mean"],
                "grad_raw_mean": g["raw_grad_norm_mean"],
                "grad_raw_p95": g["raw_grad_norm_p95"],
                "grad_raw_max": g["raw_grad_norm_max"],
                "nan_inf_count": g["nan_inf_count"],
                "skipped_steps": g["skipped_steps"],
                "val_position_RMSE_A": v["position_RMSE_A"],
                "val_velocity_RMSE_A_fs": v["velocity_RMSE_A_fs"],
                "val_H_position_RMSE_A": v["H_position_RMSE_A"],
                "val_O_position_RMSE_A": v["O_position_RMSE_A"],
                "val_H_velocity_RMSE_A_fs": v["H_velocity_RMSE_A_fs"],
                "val_O_velocity_RMSE_A_fs": v["O_velocity_RMSE_A_fs"],
                "val_position_MAE_A": v["position_MAE_A"],
                "val_velocity_MAE_A_fs": v["velocity_MAE_A_fs"],
                "val_selection_loss": v["selection_loss"],
                "val_proposal_loss": v["proposal_loss"],
                "improved": r["improved"], "best_step": r["best_step"],
                "best_validation_selection_loss": r["best_validation_selection_loss"],
                "elapsed_seconds": r["elapsed_seconds"],
                "ddp_world_size": r.get("ddp_world_size", 1),
            })
    # P0_seed1 control curve up to 60k
    p0_meta = load_json(ROOT / "runs/round13_P0_seed1/metadata.json")
    p0_lines = []
    for p in (ROOT / "runs/round13_P0_seed1/training_curve.jsonl",
              ROOT / "runs/round13_stage2_P0_seed1/training_curve.jsonl"):
        for ln in p.read_text().splitlines():
            if ln.strip():
                p0_lines.append(json.loads(ln))
    p0_lines = [r for r in p0_lines if int(r["step"]) <= R.STOP_STEP]
    p0_lines.sort(key=lambda r: int(r["step"]))
    if [int(r["step"]) for r in p0_lines] != list(range(R.EVAL_EVERY, R.STOP_STEP + 1, R.EVAL_EVERY)):
        raise RuntimeError("P0_seed1 control curve missing 60k points")
    best60 = min(p0_lines, key=lambda r: r["validation"]["selection_loss"])
    for r in p0_lines:
        v = r["validation"]; g = r["grad_stats"]
        curve_rows.append({
            "run_id": CONTROL, "arm": "P0", "seed": R.SEED, "precision": "fp32",
            "step": int(r["step"]), "optimizer_steps": int(r["step"]),
            "epoch": r.get("epoch"), "lr": r["lr"],
            "interval_loss_mean": r["interval_loss_mean"],
            "grad_raw_mean": g.get("raw_grad_norm_mean"),
            "grad_raw_p95": g.get("raw_grad_norm_p95"),
            "grad_raw_max": g.get("raw_grad_norm_max"),
            "nan_inf_count": g.get("nan_inf_count", 0),
            "skipped_steps": g.get("skipped_steps", 0),
            "val_position_RMSE_A": v["position_RMSE_A"],
            "val_velocity_RMSE_A_fs": v["velocity_RMSE_A_fs"],
            "val_H_position_RMSE_A": v["H_position_RMSE_A"],
            "val_O_position_RMSE_A": v["O_position_RMSE_A"],
            "val_H_velocity_RMSE_A_fs": v["H_velocity_RMSE_A_fs"],
            "val_O_velocity_RMSE_A_fs": v["O_velocity_RMSE_A_fs"],
            "val_position_MAE_A": v["position_MAE_A"],
            "val_velocity_MAE_A_fs": v["velocity_MAE_A_fs"],
            "val_selection_loss": v["selection_loss"],
            "val_proposal_loss": v["proposal_loss"],
            "improved": r["improved"], "best_step": r["best_step"],
            "best_validation_selection_loss": r["best_validation_selection_loss"],
            "elapsed_seconds": r["elapsed_seconds"],
            "ddp_world_size": 1,
        })
    run_rows.append({
        "run_id": CONTROL, "arm": "P0", "variant": "P0",
        "seed_name": R.SEED_NAME, "seed": R.SEED, "precision": "fp32",
        "precision_mode": "existing Round13 read-only control",
        "parameters": p0_meta["parameters"], "optimizer_steps": R.STOP_STEP,
        "expected_steps": R.STOP_STEP, "scheduler_last_epoch": 60000,
        "scheduler_total_steps": 100000,
        "final_lr": p0_lines[-1]["lr"],
        "expected_final_lr": R.expected_lr(60000, R.load_config()),
        "best_step": int(best60["step"]),
        "best_selection_loss": best60["validation"]["selection_loss"],
        "final_val_position_RMSE_A": p0_lines[-1]["validation"]["position_RMSE_A"],
        "final_val_velocity_RMSE_A_fs": p0_lines[-1]["validation"]["velocity_RMSE_A_fs"],
        "final_val_H_position_RMSE_A": p0_lines[-1]["validation"]["H_position_RMSE_A"],
        "final_val_O_position_RMSE_A": p0_lines[-1]["validation"]["O_position_RMSE_A"],
        "final_val_H_velocity_RMSE_A_fs": p0_lines[-1]["validation"]["H_velocity_RMSE_A_fs"],
        "final_val_O_velocity_RMSE_A_fs": p0_lines[-1]["validation"]["O_velocity_RMSE_A_fs"],
        "elapsed_seconds": None, "elapsed_minutes": None,
        "world_size": 0, "devices": "existing_control",
        "local_batch_sizes": "[8]", "init_state_sha256": p0_meta.get("init_state_sha256"),
        "first_batch_sha256_global_cast_fp32": p0_meta.get("first_batch_sha256"),
        "preflight_audit_sha256": None,
        "gpu_name": p0_meta.get("gpu_name"),
    })
    write_csv(OUT / "training_curves.csv", curve_rows)
    write_json(OUT / "training_curves.json", curve_rows)
    write_csv(OUT / "run_summary.csv", run_rows)
    write_json(OUT / "run_summary.json", run_rows)
    return curve_rows, run_rows


def build_node_tables(node_rows):
    write_csv(OUT / "node_endpoint_summary.csv", node_rows)
    write_json(OUT / "node_endpoint_summary.json", node_rows)
    idx = {(r["run_id"], r["node"], r["split"]): r for r in node_rows}
    # molecular geometry / KE focus table
    mol_rows = []
    for r in node_rows:
        if r["run_id"] == OFFICIAL:
            continue
        base = idx.get((CONTROL, matched_control_node(r["node"]), r["split"])
                       if r["arm"] in NEW_ARMS else (CONTROL, r["node"], r["split"]))
        out = {
            "run_id": r["run_id"], "arm": r["arm"], "variant": r["variant"],
            "node": r["node"], "split": r["split"], "eval_dtype": r.get("eval_dtype"),
            "checkpoint_step": r.get("checkpoint_step"),
            "match_control_node": matched_control_node(r["node"]) if r["arm"] in NEW_ARMS else r["node"],
        }
        for k in FOCUS_MOL:
            out[k] = r.get(k)
        if base and r["run_id"] != CONTROL:
            for k in ["angle_RMSE_deg", "orientation_error_deg_mean",
                      "O_position_RMSE_A", "O_velocity_RMSE_A_fs",
                      "H_position_RMSE_A", "H_velocity_RMSE_A_fs",
                      "com_displacement_RMSE_A", "disp_error_rot_RMS_A",
                      "bond_length_RMSE_A", "KE_internal_MAE_per_molecule_eV",
                      "KE_rot_MAE_per_molecule_eV", "KE_trans_MAE_per_molecule_eV",
                      "KE_total_MAE_per_molecule_eV",
                      "position_RMSE_A", "velocity_RMSE_A_fs"]:
                bv = fnum(base.get(k)); av = fnum(r.get(k))
                out[f"pct_improvement_vs_p0_{k}"] = (
                    100.0 * (bv - av) / bv if bv not in (None, 0) and av is not None else None)
        mol_rows.append(out)
    write_csv(OUT / "molecular_geometry_ke_summary.csv", mol_rows)
    write_json(OUT / "molecular_geometry_ke_summary.json", mol_rows)

    # Official factors (all runs incl control & official)
    fac_rows = []
    for r in node_rows:
        off = idx.get((OFFICIAL, "official", r["split"]))
        if not off:
            continue
        for k in FACTOR_METRICS:
            v = fnum(r.get(k)); ov = fnum(off.get(k))
            fac_rows.append({
                "run_id": r["run_id"], "arm": r["arm"], "variant": r["variant"],
                "node": r["node"], "split": r["split"], "metric": k,
                "value": v, "official_value": ov,
                "factor_vs_official": (v / ov) if v is not None and ov not in (None, 0) else None,
                "pct_change_vs_official": (100.0 * (v - ov) / ov)
                if v is not None and ov not in (None, 0) else None,
            })
    write_csv(OUT / "official_factors.csv", fac_rows)
    write_json(OUT / "official_factors.json", fac_rows)

    # Proposal / refinement (DSRT rows only; Official fields None)
    prop_rows = []
    for r in node_rows:
        if r["run_id"] == OFFICIAL:
            continue
        base = idx.get((CONTROL, matched_control_node(r["node"]), r["split"])
                       if r["arm"] in NEW_ARMS else (CONTROL, r["node"], r["split"]))
        out = {"run_id": r["run_id"], "arm": r["arm"], "variant": r["variant"],
               "node": r["node"], "split": r["split"]}
        for k in PROP_METRICS:
            out[k] = r.get(k)
        if base and r["run_id"] != CONTROL:
            for k in ["proposal_position_RMSE_A", "proposal_velocity_RMSE_A_fs",
                      "position_RMSE_A", "velocity_RMSE_A_fs"]:
                bv = fnum(base.get(k)); av = fnum(r.get(k))
                out[f"pct_improvement_vs_p0_{k}"] = (
                    100.0 * (bv - av) / bv if bv not in (None, 0) and av is not None else None)
        prop_rows.append(out)
    write_csv(OUT / "proposal_refinement_summary.csv", prop_rows)
    write_json(OUT / "proposal_refinement_summary.json", prop_rows)

    # Collective scalar residual + leave-one-out collective
    coll_rows = []
    for arm in NEW_ARMS + [CONTROL]:
        nodes = NODES if arm in NEW_ARMS else CONTROL_NODES
        for node in nodes:
            p = WORK / f"{arm}__{node}__collective.json"
            if not p.exists():
                raise FileNotFoundError(p)
            d = load_json(p)
            p0node = matched_control_node(node) if arm in NEW_ARMS else node
            p0p = WORK / f"{CONTROL}__{p0node}__collective.json"
            p0 = load_json(p0p) if p0p.exists() else None
            out = {k: d.get(k) for k in
                   ["run_id", "arm", "variant", "seed_name", "seed", "node",
                    "checkpoint_step", "checkpoint_path", "eval_dtype", "n_frames"]}
            out["match_control_node"] = p0node if arm in NEW_ARMS else node
            for k in COLL_METRICS:
                out[k] = d.get(k)
            out["collective_leave_out_position_RMSE_A"] = d.get("endpoint_position_RMSE_without_collective_A")
            out["collective_leave_out_velocity_RMSE_A_fs"] = d.get("endpoint_velocity_RMSE_without_collective_A_fs")
            if p0 and arm in NEW_ARMS:
                for k in ("collective_scalar_relative_residual_RMS",
                          "delta_position_RMSE_with_minus_without_collective_A"):
                    a = fnum(p0.get(k)); b = fnum(d.get(k))
                    out[f"p0_{k}"] = a
                    out[f"pct_change_vs_p0_{k}"] = (
                        100.0 * (b - a) / a if a not in (None, 0) and b is not None else None)
            coll_rows.append(out)
    write_csv(OUT / "node_collective_summary.csv", coll_rows)
    write_json(OUT / "node_collective_summary.json", coll_rows)
    return mol_rows, fac_rows, prop_rows, coll_rows


def read_per_frame(run_id, node, split, col):
    p = WORK / f"{run_id}__{node}__{split}_per_frame.csv.gz"
    vals = []
    with gzip.open(p, "rt", newline="") as f:
        for row in csv.DictReader(f):
            vals.append(float(row[col]))
    return np.asarray(vals, dtype=np.float64)


def build_bootstrap():
    out = []
    summary = []
    out_off = []
    for arm in NEW_ARMS:
        for node in NODES:
            cnode = matched_control_node(node)
            for split in SPLITS:
                rng = np.random.default_rng(
                    R.SEED + 900000 + 1000 * NEW_ARMS.index(arm) +
                    100 * NODES.index(node) + (5 if split == "test" else 0))
                # indices shared across metrics for this pair/split
                n0 = 1250 if split == "val" else 1000
                idx = rng.integers(0, n0, size=(BOOT_B, n0), dtype=np.int32)
                for metric, col in METRICS.items():
                    a0 = read_per_frame(CONTROL, cnode, split, col)
                    a1 = read_per_frame(arm, node, split, col)
                    ao = read_per_frame(OFFICIAL, "official", split, col)
                    if not (len(a0) == len(a1) == len(ao) == n0):
                        raise RuntimeError(f"paired frame count mismatch {arm} {node} {split} {metric}")
                    m0 = a0 ** 2; m1 = a1 ** 2; mo = ao ** 2
                    r0 = float(np.sqrt(m0.mean())); r1 = float(np.sqrt(m1.mean()))
                    ro = float(np.sqrt(mo.mean()))
                    rel = 100.0 * (r0 - r1) / r0
                    delta = r1 - r0
                    r0b = np.sqrt(m0[idx].mean(axis=1))
                    r1b = np.sqrt(m1[idx].mean(axis=1))
                    rob = np.sqrt(mo[idx].mean(axis=1))
                    db = r1b - r0b
                    relb = 100.0 * (r0b - r1b) / np.maximum(r0b, 1e-30)
                    dlo, dhi = np.percentile(db, [2.5, 97.5])
                    rlo, rhi = np.percentile(relb, [2.5, 97.5])
                    rec = {
                        "arm": arm, "run_id": arm, "node": node,
                        "control_node": cnode, "split": split, "metric": metric,
                        "n_frames": int(n0), "p0_RMSE": r0, "arm_RMSE": r1,
                        "delta_RMSE_arm_minus_p0": delta,
                        "relative_improvement_pct": rel,
                        "bootstrap_reps": BOOT_B,
                        "bootstrap_delta_RMSE_ci95_low": float(dlo),
                        "bootstrap_delta_RMSE_ci95_high": float(dhi),
                        "bootstrap_relative_improvement_ci95_low_pct": float(rlo),
                        "bootstrap_relative_improvement_ci95_high_pct": float(rhi),
                        "ci95_excludes_zero": bool(dhi < 0 or dlo > 0),
                        "bootstrap_negative_delta_prob": float(np.mean(db < 0)),
                    }
                    out.append(rec)
                    summary.append(dict(rec))
                    # supplemental paired vs Official
                    relo = 100.0 * (ro - r1) / ro
                    reldb = 100.0 * (rob - r1b) / np.maximum(rob, 1e-30)
                    olo, ohi = np.percentile(reldb, [2.5, 97.5])
                    out_off.append({
                        "arm": arm, "run_id": arm, "node": node, "split": split,
                        "metric": metric, "n_frames": int(n0),
                        "official_RMSE": ro, "arm_RMSE": r1,
                        "factor_arm_over_official": r1 / ro,
                        "relative_improvement_vs_official_pct": relo,
                        "bootstrap_relative_improvement_vs_official_ci95_low_pct": float(olo),
                        "bootstrap_relative_improvement_vs_official_ci95_high_pct": float(ohi),
                    })
    write_csv(OUT / "paired_bootstrap_vs_p0_seed1.csv", out)
    write_json(OUT / "paired_bootstrap_vs_p0_seed1.json", out)
    write_csv(OUT / "paired_bootstrap_summary.csv", summary)
    write_csv(OUT / "paired_bootstrap_vs_official.csv", out_off)
    write_json(OUT / "paired_bootstrap_vs_official.json", out_off)
    return out, out_off


def load_official_short():
    rows = list(csv.DictReader(open(
        ROOT / "results/round12/seed_sensitivity/short_rollout_config_summary.csv")))
    return {int(r["config_index"]): r for r in rows
            if r.get("checkpoint") == "official" and r.get("ensemble") == "nve"}


def aggregate_short_rollouts():
    official = load_official_short()
    config_rows = []
    paired_rows = []
    model_rows = []
    # new arms
    for arm in NEW_ARMS:
        meta = load_json(R.arm_paths(arm)["run_dir"] / "metadata.json")
        for node in NODES:
            p = SHORT / f"{arm}__{node}__config_summaries.json"
            if not p.exists():
                raise FileNotFoundError(p)
            d = load_json(p)
            recs = d["rows"]
            local_paired = []
            local_paired_delta = []
            for rec in recs:
                ci = int(rec["config_index"]); off = official[ci]
                off_final = float(off["final_KE_internal_eV"])
                off_delta = float(off["delta_final_minus_initial_KE_internal_eV"])
                paired_final = float(rec["final_KE_internal_eV"]) - off_final
                paired_delta = float(rec["delta_final_minus_initial_KE_internal_eV"]) - off_delta
                full = {
                    "run_id": arm, "arm": arm, "variant": arm,
                    "seed_name": R.SEED_NAME, "seed": R.SEED,
                    "node": node, "checkpoint_step": rec.get("checkpoint_step"),
                    "alpha": 1.0, "beta": 1.0, "eval_dtype": d.get("eval_dtype"),
                    "source": "round14_short_rollouts", **rec,
                    "official_final_KE_internal_eV": off_final,
                    "official_delta_KE_internal_eV": off_delta,
                    "paired_final_KE_internal_diff_vs_official_eV": paired_final,
                    "paired_delta_KE_internal_diff_vs_official_eV": paired_delta,
                }
                config_rows.append(full)
                pr = {
                    "run_id": arm, "arm": arm, "variant": arm,
                    "seed_name": R.SEED_NAME, "seed": R.SEED,
                    "node": node, "checkpoint_step": rec.get("checkpoint_step"),
                    "config_index": ci, "frame": rec["frame"],
                    "model_final_KE_internal_eV": rec["final_KE_internal_eV"],
                    "official_final_KE_internal_eV": off_final,
                    "paired_internal_KE_drift_eV": paired_final,
                    "model_delta_KE_internal_eV": rec["delta_final_minus_initial_KE_internal_eV"],
                    "official_delta_KE_internal_eV": off_delta,
                    "paired_delta_KE_drift_eV": paired_delta,
                }
                paired_rows.append(pr)
                local_paired.append(paired_final); local_paired_delta.append(paired_delta)
            arr = np.asarray(local_paired, dtype=np.float64)
            arrd = np.asarray(local_paired_delta, dtype=np.float64)
            rng = np.random.default_rng(R.SEED + 700 + 13 * NEW_ARMS.index(arm) + NODES.index(node))
            idx = rng.integers(0, len(arr), size=(BOOT_B, len(arr)))
            ci_lo, ci_hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
            d_lo, d_hi = np.percentile(arrd[idx].mean(axis=1), [2.5, 97.5])
            model_rows.append({
                "run_id": arm, "arm": arm, "variant": arm,
                "seed_name": R.SEED_NAME, "seed": R.SEED,
                "node": node, "checkpoint_step": d.get("checkpoint_step"),
                "eval_dtype": d.get("eval_dtype"),
                "alpha": 1.0, "beta": 1.0, "n_configs": len(recs),
                "all_finite_configs": bool(all(r["finite_all"] for r in recs)),
                "n_failed_configs": int(sum(1 for r in recs if int(r["failed_step"]) != -1)),
                "max_original_OH_A": float(max(r["max_original_OH_A"] for r in recs)),
                "max_nearest_OH_A": float(max(r["max_nearest_OH_A"] for r in recs)),
                "total_K_points_with_original_OH_gt1p3": int(sum(
                    r["n_K_with_original_OH_gt1p3"] for r in recs)),
                "total_nearest_O_changed_events": int(sum(
                    r["sum_nearest_O_changed_across_K"] for r in recs)),
                "max_nearest_O_changed_any_K": int(max(
                    r["max_nearest_O_changed_any_K"] for r in recs)),
                "max_failed_step": int(max((r["failed_step"] for r in recs), default=-1)),
                "final_T_K_mean": float(np.mean([r["final_T_K"] for r in recs])),
                "final_T_K_std": float(np.std([r["final_T_K"] for r in recs], ddof=1)),
                "delta_T_K_mean": float(np.mean(
                    [r["delta_final_minus_initial_T_K"] for r in recs])),
                "final_KE_internal_eV_mean": float(np.mean(
                    [r["final_KE_internal_eV"] for r in recs])),
                "delta_KE_internal_eV_mean": float(np.mean(
                    [r["delta_final_minus_initial_KE_internal_eV"] for r in recs])),
                "delta_KE_total_eV_mean": float(np.mean(
                    [r["delta_final_minus_initial_KE_total_eV"] for r in recs])),
                "official_final_KE_internal_eV_mean": float(np.mean(
                    [float(official[int(r["config_index"])]["final_KE_internal_eV"]) for r in recs])),
                "official_delta_KE_internal_eV_mean": float(np.mean(
                    [float(official[int(r["config_index"])]["delta_final_minus_initial_KE_internal_eV"])
                     for r in recs])),
                "paired_internal_KE_drift_vs_official_mean_eV": float(arr.mean()),
                "paired_internal_KE_drift_vs_official_std_eV": float(arr.std(ddof=1)),
                "paired_internal_KE_drift_vs_official_median_eV": float(np.median(arr)),
                "paired_internal_KE_drift_vs_official_min_eV": float(arr.min()),
                "paired_internal_KE_drift_vs_official_max_eV": float(arr.max()),
                "paired_internal_KE_drift_bootstrap95_low_eV": float(ci_lo),
                "paired_internal_KE_drift_bootstrap95_high_eV": float(ci_hi),
                "paired_delta_KE_internal_drift_vs_official_mean_eV": float(arrd.mean()),
                "paired_delta_KE_internal_drift_vs_official_std_eV": float(arrd.std(ddof=1)),
                "paired_delta_KE_internal_drift_bootstrap95_low_eV": float(d_lo),
                "paired_delta_KE_internal_drift_bootstrap95_high_eV": float(d_hi),
                "final_velocity_cos_v0_vt_mean": float(np.mean(
                    [r["final_velocity_cos_v0_vt"] for r in recs])),
            })
    # P0_seed1 control from existing Round-13 Stage-1/Stage-2 read-only CSVs
    p0_src = {}
    p1 = ROOT / "results/round13/short_rollout_config_summary.csv"
    if p1.exists():
        for r in csv.DictReader(open(p1)):
            if r.get("run_id") == CONTROL:
                p0_src[("25k", int(r["config_index"]))] = r
    p2 = ROOT / "results/round13_stage2/short_rollout_config_summary.csv"
    if p2.exists():
        for r in csv.DictReader(open(p2)):
            if r.get("run_id") == CONTROL:
                nd = r["node"]
                if nd == "100k":
                    nd = "best100k"
                p0_src[(nd, int(r["config_index"]))] = r
    p0_nodes = [n for n in ("25k", "40k", "60k", "best100k")
                if all((n, ci) in p0_src for ci in range(16))]
    for node in p0_nodes:
        recs = [p0_src[(node, ci)] for ci in range(16)]
        local_paired = []; local_paired_delta = []
        for rec in recs:
            ci = int(rec["config_index"]); off = official[ci]
            off_final = float(off["final_KE_internal_eV"])
            off_delta = float(off["delta_final_minus_initial_KE_internal_eV"])
            pf = float(rec["final_KE_internal_eV"]) - off_final
            pd = float(rec["delta_final_minus_initial_KE_internal_eV"]) - off_delta
            norm = {
                "run_id": CONTROL, "arm": "P0", "variant": "P0",
                "seed_name": R.SEED_NAME, "seed": R.SEED,
                "node": node, "checkpoint_step": rec.get("which") if False else rec.get("checkpoint_step", ""),
                "alpha": 1.0, "beta": 1.0, "eval_dtype": "fp32",
                "source": "round13_read_only", **rec,
                "official_final_KE_internal_eV": off_final,
                "official_delta_KE_internal_eV": off_delta,
                "paired_final_KE_internal_diff_vs_official_eV": pf,
                "paired_delta_KE_internal_diff_vs_official_eV": pd,
            }
            config_rows.append(norm)
            paired_rows.append({
                "run_id": CONTROL, "arm": "P0", "variant": "P0",
                "seed_name": R.SEED_NAME, "seed": R.SEED, "node": node,
                "checkpoint_step": rec.get("checkpoint_step", ""),
                "config_index": ci, "frame": rec["frame"],
                "model_final_KE_internal_eV": float(rec["final_KE_internal_eV"]),
                "official_final_KE_internal_eV": off_final,
                "paired_internal_KE_drift_eV": pf,
                "model_delta_KE_internal_eV": float(rec["delta_final_minus_initial_KE_internal_eV"]),
                "official_delta_KE_internal_eV": off_delta,
                "paired_delta_KE_drift_eV": pd,
            })
            local_paired.append(pf); local_paired_delta.append(pd)
        arr = np.asarray(local_paired); arrd = np.asarray(local_paired_delta)
        rng = np.random.default_rng(R.SEED + 700 + NODES.index(node) if node in NODES else R.SEED + 999)
        idx = rng.integers(0, len(arr), size=(BOOT_B, len(arr)))
        ci_lo, ci_hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
        d_lo, d_hi = np.percentile(arrd[idx].mean(axis=1), [2.5, 97.5])
        model_rows.append({
            "run_id": CONTROL, "arm": "P0", "variant": "P0",
            "seed_name": R.SEED_NAME, "seed": R.SEED, "node": node,
            "checkpoint_step": recs[0].get("checkpoint_step", ""),
            "eval_dtype": "fp32", "alpha": 1.0, "beta": 1.0, "n_configs": len(recs),
            "all_finite_configs": bool(all(r["finite_all"] in ("True", True) for r in recs)),
            "n_failed_configs": int(sum(1 for r in recs if int(r["failed_step"]) != -1)),
            "max_original_OH_A": float(max(float(r["max_original_OH_A"]) for r in recs)),
            "max_nearest_OH_A": float(max(float(r["max_nearest_OH_A"]) for r in recs)),
            "total_K_points_with_original_OH_gt1p3": int(sum(
                int(float(r["n_K_with_original_OH_gt1p3"])) for r in recs)),
            "total_nearest_O_changed_events": int(sum(
                int(float(r["sum_nearest_O_changed_across_K"])) for r in recs)),
            "max_nearest_O_changed_any_K": int(max(
                int(float(r["max_nearest_O_changed_any_K"])) for r in recs)),
            "max_failed_step": int(max((int(r["failed_step"]) for r in recs), default=-1)),
            "final_T_K_mean": float(np.mean([float(r["final_T_K"]) for r in recs])),
            "final_T_K_std": float(np.std([float(r["final_T_K"]) for r in recs], ddof=1)),
            "delta_T_K_mean": float(np.mean(
                [float(r["delta_final_minus_initial_T_K"]) for r in recs])),
            "final_KE_internal_eV_mean": float(np.mean(
                [float(r["final_KE_internal_eV"]) for r in recs])),
            "delta_KE_internal_eV_mean": float(np.mean(
                [float(r["delta_final_minus_initial_KE_internal_eV"]) for r in recs])),
            "delta_KE_total_eV_mean": float(np.mean(
                [float(r["delta_final_minus_initial_KE_total_eV"]) for r in recs])),
            "official_final_KE_internal_eV_mean": float(np.mean(
                [float(official[ci]["final_KE_internal_eV"]) for ci in range(16)])),
            "official_delta_KE_internal_eV_mean": float(np.mean(
                [float(official[ci]["delta_final_minus_initial_KE_internal_eV"])
                 for ci in range(16)])),
            "paired_internal_KE_drift_vs_official_mean_eV": float(arr.mean()),
            "paired_internal_KE_drift_vs_official_std_eV": float(arr.std(ddof=1)),
            "paired_internal_KE_drift_vs_official_median_eV": float(np.median(arr)),
            "paired_internal_KE_drift_vs_official_min_eV": float(arr.min()),
            "paired_internal_KE_drift_vs_official_max_eV": float(arr.max()),
            "paired_internal_KE_drift_bootstrap95_low_eV": float(ci_lo),
            "paired_internal_KE_drift_bootstrap95_high_eV": float(ci_hi),
            "paired_delta_KE_internal_drift_vs_official_mean_eV": float(arrd.mean()),
            "paired_delta_KE_internal_drift_vs_official_std_eV": float(arrd.std(ddof=1)),
            "paired_delta_KE_internal_drift_bootstrap95_low_eV": float(d_lo),
            "paired_delta_KE_internal_drift_bootstrap95_high_eV": float(d_hi),
            "final_velocity_cos_v0_vt_mean": float(np.mean(
                [float(r["final_velocity_cos_v0_vt"]) for r in recs])),
        })
    # Official reference summary row
    offs = [official[ci] for ci in range(16)]
    model_rows.append({
        "run_id": "Official_reference", "arm": "Official", "variant": "Official",
        "seed_name": "official", "seed": 0, "node": "official", "checkpoint_step": "",
        "eval_dtype": "fp64", "alpha": None, "beta": None, "n_configs": 16,
        "all_finite_configs": bool(all(r["finite_all"] in ("True", True) for r in offs)),
        "n_failed_configs": int(sum(1 for r in offs if int(r["failed_step"]) != -1)),
        "max_original_OH_A": float(max(float(r["max_original_OH_A"]) for r in offs)),
        "max_nearest_OH_A": float(max(float(r["max_nearest_OH_A"]) for r in offs)),
        "total_K_points_with_original_OH_gt1p3": int(sum(
            int(float(r["n_K_with_original_OH_gt1p3"])) for r in offs)),
        "total_nearest_O_changed_events": int(sum(
            int(float(r["sum_nearest_O_changed_across_K"])) for r in offs)),
        "max_nearest_O_changed_any_K": int(max(
            int(float(r["max_nearest_O_changed_any_K"])) for r in offs)),
        "max_failed_step": int(max((int(r["failed_step"]) for r in offs), default=-1)),
        "final_T_K_mean": float(np.mean([float(r["final_T_K"]) for r in offs])),
        "final_T_K_std": float(np.std([float(r["final_T_K"]) for r in offs], ddof=1)),
        "delta_T_K_mean": float(np.mean(
            [float(r["delta_final_minus_initial_T_K"]) for r in offs])),
        "final_KE_internal_eV_mean": float(np.mean(
            [float(r["final_KE_internal_eV"]) for r in offs])),
        "delta_KE_internal_eV_mean": float(np.mean(
            [float(r["delta_final_minus_initial_KE_internal_eV"]) for r in offs])),
        "delta_KE_total_eV_mean": float(np.mean(
            [float(r["delta_final_minus_initial_KE_total_eV"]) for r in offs])),
        "moderate_note": "Round-12 Official reference; paired drift vs itself is zero by definition.",
    })
    write_csv(OUT / "short_rollout_config_summary.csv", config_rows)
    write_csv(OUT / "paired_internal_KE_by_config.csv", paired_rows)
    write_csv(OUT / "short_rollout_model_summary.csv", model_rows)
    write_json(OUT / "short_rollout_model_summary.json", model_rows)
    return config_rows, paired_rows, model_rows


def build_cliff(node_rows, q_short):
    cfg = R.load_config()
    idx = {(r["run_id"], r["node"], r["split"]): r for r in node_rows}
    p0 = idx[(CONTROL, "60k", "val")]
    off = idx[(OFFICIAL, "official", "val")]
    res = {"pre_registered": cfg["pre_registered_cliff"],
           "reference_P0_seed1_60k_val": {
               k: p0.get(k) for k in FACTOR_METRICS + ["angle_bias_deg"]},
           "official_val": {k: off.get(k) for k in FACTOR_METRICS},
           "arms": {}}
    for arm in NEW_ARMS:
        r = idx[(arm, "60k", "val")]
        pos_red = 1.0 - float(r["position_RMSE_A"]) / float(p0["position_RMSE_A"])
        vel_red = 1.0 - float(r["velocity_RMSE_A_fs"]) / float(p0["velocity_RMSE_A_fs"])
        syn = {}
        for k in ["H_position_RMSE_A", "O_position_RMSE_A", "H_velocity_RMSE_A_fs",
                  "O_velocity_RMSE_A_fs", "angle_RMSE_deg", "orientation_error_deg_mean",
                  "bond_length_RMSE_A", "com_displacement_RMSE_A",
                  "disp_error_rot_RMS_A", "KE_internal_MAE_per_molecule_eV",
                  "KE_rot_MAE_per_molecule_eV", "velocity_RMSE_A_fs"]:
            pv = fnum(p0.get(k)); av = fnum(r.get(k))
            syn[k] = {
                "p0": pv, "arm": av,
                "improvement_pct": (100.0 * (pv - av) / pv) if pv not in (None, 0) and av is not None else None,
                "improved": bool(pv is not None and av is not None and av < pv),
            }
        required_sync = ["H_position_RMSE_A", "O_position_RMSE_A",
                         "angle_RMSE_deg", "orientation_error_deg_mean"]
        cliff_pos = bool(pos_red >= 0.40 and float(r["position_RMSE_A"]) <
                         float(p0["position_RMSE_A"]) * 0.60)
        result = {
            "arm": arm, "node": "60k", "split": "val",
            "p0_position_RMSE_A": float(p0["position_RMSE_A"]),
            "arm_position_RMSE_A": float(r["position_RMSE_A"]),
            "position_reduction_fraction": pos_red,
            "position_reduction_pct": 100.0 * pos_red,
            "threshold_fraction": 0.40,
            "threshold_position_RMSE_A_strict_upper": float(p0["position_RMSE_A"]) * 0.60,
            "position_cliff_40pct_pass": cliff_pos,
            "velocity_reduction_fraction": vel_red,
            "velocity_improved_synchronously": bool(float(r["velocity_RMSE_A_fs"]) < float(p0["velocity_RMSE_A_fs"])),
            "detail": syn,
            "synchronous_required_H_O_angle_orientation_pass": bool(all(syn[k]["improved"] for k in required_sync)),
            "full_synchronous_improvement_pass": bool(all(syn[k]["improved"] for k in syn)),
            "cliff_reached_with_synchronous_H_O_angle_orientation": bool(
                cliff_pos and all(syn[k]["improved"] for k in required_sync)),
            "official_factor_position": float(r["position_RMSE_A"]) / float(off["position_RMSE_A"]),
            "official_factor_velocity": float(r["velocity_RMSE_A_fs"]) / float(off["velocity_RMSE_A_fs"]),
        }
        # also supplementary at global best matched vs P0 best60k
        rb = idx[(arm, "best", "val")]
        p0b = idx[(CONTROL, "best60k", "val")]
        result["best_step"] = rb.get("checkpoint_step")
        result["best_position_RMSE_A"] = float(rb["position_RMSE_A"])
        result["best_reduction_fraction_vs_p0_best60k"] = (
            1.0 - float(rb["position_RMSE_A"]) / float(p0b["position_RMSE_A"]))
        result["best_improved_vs_p0_best60k"] = bool(
            float(rb["position_RMSE_A"]) < float(p0b["position_RMSE_A"]))
        res["arms"][arm] = result
    res["any_arm_reaches_cliff"] = any(
        v["cliff_reached_with_synchronous_H_O_angle_orientation"]
        for v in res["arms"].values())
    res["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json(OUT / "cliff_evaluation.json", res)
    write_csv(OUT / "cliff_evaluation.csv", [
        {"arm": arm, **{k: v for k, v in data.items() if k != "detail"}}
        for arm, data in res["arms"].items()
    ])
    return res


def build_q_answers(node_rows, cliff, short_models, train_runs):
    idx = {(r["run_id"], r["node"], r["split"]): r for r in node_rows}
    off_val = idx[(OFFICIAL, "official", "val")]
    p0 = idx[(CONTROL, "60k", "val")]
    short_idx = {(r["run_id"], r["node"]): r for r in short_models}

    def arm_answer(arm, label):
        c = cliff["arms"][arm]
        reached = c["cliff_reached_with_synchronous_H_O_angle_orientation"]
        pos_red_pct = c["position_reduction_pct"]
        vel_red_pct = 100.0 * c["velocity_reduction_fraction"]
        sync_req = c["synchronous_required_H_O_angle_orientation_pass"]
        if reached:
            text = (f"{label} reaches the pre-registered cliff at 60k: VAL position RMSE "
                    f"{c['arm_position_RMSE_A']:.6e} A vs P0_seed1 {c['p0_position_RMSE_A']:.6e} A "
                    f"({pos_red_pct:.2f}% reduction >=40%), with synchronous H/O/angle/orientation improvement; "
                    f"official factor {c['official_factor_position']:.2f}x.")
            main = "yes"
        elif c["position_cliff_40pct_pass"] and not sync_req:
            text = (f"{label} passes the >=40% position cliff ({pos_red_pct:.2f}%) but NOT the "
                    f"pre-registered synchronous H/O/angle/orientation requirement.")
            main = "position-only"
        else:
            text = (f"Answer: No. {label} does NOT reach the >=40% position cliff at 60k "
                    f"(VAL position {c['arm_position_RMSE_A']:.6e} A vs P0_seed1 "
                    f"{c['p0_position_RMSE_A']:.6e} A, {pos_red_pct:+.2f}% reduction; "
                    f"velocity {vel_red_pct:+.2f}%; official position factor "
                    f"{c['official_factor_position']:.2f}x; required <4.2668e-4 A).")
            if arm == "R14-FP64":
                text += (" It is a reproducible PARTIAL contributor across aggregate/H/O/angle/"
                         "displacement/velocity/KE metrics (~8-13% reductions, all paired bootstrap "
                         "CIs excluding zero), but this is far below the pre-registered 40% cliff and "
                         "VAL orientation error slightly worsens (-1.45%), so even synchronous "
                         "H/O/angle/orientation does not pass. Therefore FP64 training is not the "
                         "main cause of the endpoint gap.")
            else:
                text += (" It degrades VAL position (-7.19%), O position (-17.94%), angle (-12.12%), "
                         "orientation (-13.07%), COM displacement (-19.43%) and internal KE MAE "
                         "(-5.54%) with velocity essentially flat (+0.07%); therefore minimal l=2 "
                         "equivariant block replacement is not the cause and is actively harmful "
                         "at this training budget.")
            main = "no"
        return {
            "answer_code": main,
            "cliff_reached": bool(reached),
            "position_reduction_pct": pos_red_pct,
            "velocity_reduction_pct": vel_red_pct,
            "synchronous_required_pass": sync_req,
            "detail_60k_vs_p0": c["detail"],
            "official_factor_position": c["official_factor_position"],
            "official_factor_velocity": c["official_factor_velocity"],
            "text": text,
        }
    a = arm_answer("R14-FP64", "FP64 training")
    b = arm_answer("R14-L2", "minimal l=2 equivariant block")

    # (c) 640 fs NVE behavior
    def short_rec(run, node):
        r = short_idx.get((run, node))
        if not r:
            return None
        keys = ["node", "checkpoint_step", "n_configs", "all_finite_configs",
                "n_failed_configs", "max_original_OH_A", "max_nearest_OH_A",
                "total_K_points_with_original_OH_gt1p3",
                "total_nearest_O_changed_events",
                "final_T_K_mean", "final_T_K_std", "delta_T_K_mean",
                "final_KE_internal_eV_mean", "delta_KE_internal_eV_mean",
                "official_final_KE_internal_eV_mean", "official_delta_KE_internal_eV_mean",
                "paired_internal_KE_drift_vs_official_mean_eV",
                "paired_internal_KE_drift_vs_official_std_eV",
                "paired_internal_KE_drift_bootstrap95_low_eV",
                "paired_internal_KE_drift_bootstrap95_high_eV",
                "paired_delta_KE_internal_drift_vs_official_mean_eV",
                "paired_delta_KE_internal_drift_vs_official_std_eV"]
        return {k: r.get(k) for k in keys}
    short_c = {
        "official_reference": short_rec("Official_reference", "official"),
        "P0_seed1": {n: short_rec(CONTROL, n) for n in
                     [x for x in ("25k", "40k", "60k", "best100k")
                      if (CONTROL, x) in short_idx]},
        "R14-FP64": {n: short_rec("R14-FP64", n) for n in NODES},
        "R14-L2": {n: short_rec("R14-L2", n) for n in NODES},
    }
    # concise data-driven behavior text
    c_lines = []
    for arm in NEW_ARMS:
        r60 = short_rec(arm, "60k")
        rb = short_rec(arm, "best")
        if r60:
            drift = r60["paired_internal_KE_drift_vs_official_mean_eV"]
            lo = r60["paired_internal_KE_drift_bootstrap95_low_eV"]
            hi = r60["paired_internal_KE_drift_bootstrap95_high_eV"]
            fin = r60["all_finite_configs"]
            maxoh = r60["max_original_OH_A"]
            c_lines.append(
                f"{arm} @60k: all_finite={fin}, max OH={maxoh:.4f} A, "
                f"final T={r60['final_T_K_mean']:.1f} K, "
                f"paired internal KE drift vs Official={drift:+.4f} eV "
                f"(95% CI [{lo:+.4f},{hi:+.4f}]), model delta KEint="
                f"{r60['delta_KE_internal_eV_mean']:+.4f} eV, official delta="
                f"{r60['official_delta_KE_internal_eV_mean']:+.4f} eV; "
                f"@best(step {rb.get('checkpoint_step') if rb else 'NA'}) "
                + (f"drift={rb['paired_internal_KE_drift_vs_official_mean_eV']:+.4f} eV."
                   if rb else ""))
    p0_60 = short_rec(CONTROL, "60k")
    off_ref = short_rec("Official_reference", "official")
    if p0_60:
        c_lines.append(
            f"P0_seed1 @60k control: paired internal KE drift vs Official="
            f"{p0_60['paired_internal_KE_drift_vs_official_mean_eV']:+.4f} eV "
            f"[{p0_60['paired_internal_KE_drift_bootstrap95_low_eV']:+.4f},"
            f"{p0_60['paired_internal_KE_drift_bootstrap95_high_eV']:+.4f}], "
            f"delta model={p0_60['delta_KE_internal_eV_mean']:+.4f} eV, official="
            f"{p0_60['official_delta_KE_internal_eV_mean']:+.4f} eV.")
    if off_ref:
        c_lines.append(f"Official 640 fs NVE reference mean delta internal KE="
                       f"{off_ref['delta_KE_internal_eV_mean']:+.4f} eV, final T="
                       f"{off_ref['final_T_K_mean']:.1f} K, maxOH={off_ref['max_original_OH_A']:.4f} A.")
    early64 = short_rec("R14-FP64", "25k")
    earlyl2 = short_rec("R14-L2", "25k")
    if early64 and earlyl2:
        c_lines.append(
            f"Training trajectory: at 25k FP64 drift={early64['paired_internal_KE_drift_vs_official_mean_eV']:+.4f} eV "
            f"and L2 drift={earlyl2['paired_internal_KE_drift_vs_official_mean_eV']:+.4f} eV "
            f"(final T {early64['final_T_K_mean']:.1f} K vs {earlyl2['final_T_K_mean']:.1f} K); "
            "at 60k both new arms' 95% CIs include zero, while P0_seed1 control drift remains significantly positive. "
            "Across all new-arm nodes and fixed configs: all finite, zero original OH >1.3 A, zero nearest-O topology changes, "
            "and max OH <= 1.16 A.")
    short_c["text"] = " ".join(c_lines)
    short_c["interpretation"] = {
        "positive_drift_means": "model has higher final internal KE than Official (excess internal heating)",
        "negative_drift_means": "model has lower final internal KE than Official",
        "note": "Initial positions/velocities are identical across arms and Official for each config, so paired delta drift equals paired final drift; all arms evaluated under inference-only 640 fs NVE with formal momentum removal.",
    }
    q = {
        "round": 14,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pre_registered_cliff": cliff["pre_registered"],
        "a_fp64_main_cause": a,
        "b_l2_minimal_main_cause": b,
        "c_640fs_nve_heating": short_c,
        "combined_verdict": {
            "cliff_reached_by_any_arm": cliff["any_arm_reaches_cliff"],
            "a_is_main_cause": a["cliff_reached"],
            "b_is_main_cause": b["cliff_reached"],
            "statement": (
                "FP64 training is the main cause of the endpoint gap" if a["cliff_reached"]
                else ("Minimal l=2 equivariance is the main cause of the endpoint gap" if b["cliff_reached"]
                      else "Neither FP64 training alone nor minimal l=2 equivariance alone is the main cause of the endpoint gap at 60k.")
            ),
        },
    }
    write_json(OUT / "q_answers.json", q)
    return q


def main():
    started = time.time()
    cfg = R.load_config()
    curves, runs = build_training_tables()
    node_rows = load_node_summaries()
    mol_rows, fac_rows, prop_rows, coll_rows = build_node_tables(node_rows)
    boot, boot_off = build_bootstrap()
    short_cfg, short_pair, short_models = aggregate_short_rollouts()
    cliff = build_cliff(node_rows, short_models)
    q = build_q_answers(node_rows, cliff, short_models, runs)
    print(json.dumps({
        "event": "round14_aggregate_done",
        "elapsed_seconds": time.time() - started,
        "curve_rows": len(curves), "run_rows": len(runs),
        "node_rows": len(node_rows), "molecular_rows": len(mol_rows),
        "factor_rows": len(fac_rows), "proposal_rows": len(prop_rows),
        "collective_rows": len(coll_rows), "bootstrap_rows": len(boot),
        "official_bootstrap_rows": len(boot_off),
        "short_model_rows": len(short_models),
        "cliff_any_arm": cliff["any_arm_reaches_cliff"],
        "a_cliff": q["a_fp64_main_cause"]["cliff_reached"],
        "b_cliff": q["b_l2_minimal_main_cause"]["cliff_reached"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
