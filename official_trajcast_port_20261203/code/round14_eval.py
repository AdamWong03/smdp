"""Round-14 unified fixed-node endpoint / molecular / collective evaluation.

Inference-only.  Nodes:
  R14-FP64, R14-L2 : 25k, 40k, 60k, best (best.pt by VAL1250 selection)
  P0_seed1 control : 25k, 40k, 60k, best60k (matched <=60k budget), best100k
  Official         : official (native published checkpoint, FP64)

For DSRT arms uses the arm's native dtype end-to-end (FP64 arm float64
graphs/model; L2/control float32).  Official is evaluated in native float64.
Per-frame gzip CSVs + summary JSONs are written under
results/round14/_work/eval (outside Git).  Definitions of global atom RMSE,
molecular frame metrics, KE partition MAE, proposal/refinement and collective
metrics follow Round-12/13 exactly.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round14_common as R
import round12_common as C12
import round12_endpoint_molecular as R12M

OUT = R.OUT
WORK = OUT / "_work/eval"
WORK.mkdir(parents=True, exist_ok=True)
CELL = np.array([[12.4172, 0.0, 0.0], [0.0, 12.4172, 0.0],
                 [0.0, 0.0, 12.4172]], dtype=np.float64)


def vec_cos(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.sum(a * b) / den) if den > 1e-30 else float("nan")


def node_specs(cfg, arm, control_best60k_step=60000, control_best100k_step=100000):
    """Return ordered [(node, checkpoint_path, step, eval_dtype, kind)] for arm."""
    specs = []
    if arm in R.ARM_ORDER:
        rd = R.ROOT / cfg["arms"][arm]["run_dir"]
        dtype = "fp64" if arm == "R14-FP64" else "fp32"
        bm = R.read_json(rd / "best_meta.json") if (rd / "best_meta.json").exists() else None
        best_step = int(bm["best_step"]) if bm else None
        specs = [
            ("25k", rd / "checkpoints/step_025000.pt", 25000, dtype, "dsrt"),
            ("40k", rd / "checkpoints/step_040000.pt", 40000, dtype, "dsrt"),
            ("60k", rd / "checkpoints/step_060000.pt", 60000, dtype, "dsrt"),
            ("best", rd / "best.pt", best_step, dtype, "dsrt"),
        ]
    elif arm == "P0_seed1":
        paths = cfg["control"]["paths"]
        step = int(control_best60k_step)
        step_path = {25000: paths["25k"], 40000: paths["40k"],
                     60000: paths["60k"]}
        if step not in step_path:
            raise ValueError(f"unexpected P0_seed1 best<=60k step {step}")
        specs = [
            ("25k", R.ROOT / paths["25k"], 25000, "fp32", "dsrt"),
            ("40k", R.ROOT / paths["40k"], 40000, "fp32", "dsrt"),
            ("60k", R.ROOT / paths["60k"], 60000, "fp32", "dsrt"),
            ("best60k", R.ROOT / step_path[step], step, "fp32", "dsrt"),
            ("best100k", R.ROOT / paths["stage2_best"], control_best100k_step, "fp32", "dsrt"),
        ]
    elif arm == "Official":
        specs = [("official", R.REPO / "reference/trajcast_published_water/published_checkpoint.pt",
                  None, "fp64", "official")]
    else:
        raise ValueError(arm)
    return specs


def make_batches(graphs, batch_size):
    for start in range(0, len(graphs), batch_size):
        yield Batch.from_data_list(graphs[start:start + batch_size])


def load_model_for_eval(arm, ckpt, device):
    if arm == "Official":
        model, payload, cfg = C12.load_official_model(device=device, dtype="fp64")
        model.eval()
        return model, payload, cfg, None, None, "official", "fp64"
    model, payload, run_cfg, alpha, beta, audit = R.load_run_checkpoint(
        ckpt, arm, device)
    model.eval()
    return model, payload, run_cfg, alpha, beta, "dsrt", audit["model_dtype"]


def evaluate_split_typed(model, kind, run_meta, split, graphs, batch_size, device, dtype_str):
    from relational_transition import endpoint_loss_components

    t0 = time.time()
    rms_q, rms_v = 2.4528e-2, 5.65e-3  # overwritten below for DSRT via model buffer
    if kind == "dsrt":
        rms_q, rms_v = [float(x) for x in run_meta["rms_targets"]]
    S = defaultdict(float)
    counts = defaultdict(int)
    frame_fields = [
        "bond_length_RMSE_A", "bond_length_bias_A", "bond_length_MAE_A",
        "angle_RMSE_deg", "angle_bias_deg", "angle_MAE_deg", "HH_RMSE_A",
        "com_displacement_RMSE_A", "com_displacement_MAE_A",
        "orientation_error_deg_mean", "disp_error_trans_RMS_A",
        "disp_error_rot_RMS_A", "disp_error_internal_RMS_A",
        "vel_trans_RMS_A_fs", "vel_rot_angular_freq_RMS_rad_fs",
        "vel_rot_tangential_RMS_A_fs", "vel_internal_RMS_A_fs",
        "vel_total_error_RMS_A_fs", "vel_trans_bias_vec_mean_A_fs",
        "vel_OH_stretch_RMS_A_fs", "vel_bend_RMS_A_fs",
        "KE_trans_pred_eV", "KE_trans_ref_eV", "KE_rot_pred_eV",
        "KE_rot_ref_eV", "KE_internal_pred_eV", "KE_internal_ref_eV",
        "KE_total_pred_eV", "KE_total_ref_eV", "KE_trans_error_eV",
        "KE_rot_error_eV", "KE_internal_error_eV", "KE_total_error_eV",
    ]
    frame_sum = {k: 0.0 for k in frame_fields}
    mol_abs = {"ke_trans": 0.0, "ke_rot": 0.0, "ke_int": 0.0, "ke_total": 0.0}
    mol_count = 0
    row_path = WORK / f"{run_meta['run_id']}__{run_meta['node']}__{split}_per_frame.csv.gz"
    row_fields = [
        "run_id", "arm", "variant", "seed_name", "seed", "which", "split",
        "sample_id", "checkpoint_step", "eval_dtype",
        "final_pos_RMSE_A", "final_vel_RMSE_A_fs",
        "final_pos_MAE_A", "final_vel_MAE_A_fs",
        "proposal_pos_RMSE_A", "proposal_vel_RMSE_A_fs",
        "proposal_pos_MAE_A", "proposal_vel_MAE_A_fs",
        "final_H_pos_RMSE_A", "final_H_vel_RMSE_A_fs",
        "final_O_pos_RMSE_A", "final_O_vel_RMSE_A_fs",
        "proposal_H_pos_RMSE_A", "proposal_H_vel_RMSE_A_fs",
        "proposal_O_pos_RMSE_A", "proposal_O_vel_RMSE_A_fs",
        "cos_corr_target_minus_proposal_pos",
        "cos_corr_target_minus_proposal_vel",
        "refinement_gain_pos", "refinement_gain_vel",
        "refinement_gain_pos_H", "refinement_gain_pos_O",
        "refinement_gain_vel_H", "refinement_gain_vel_O",
        *frame_fields,
    ]
    row_fh = gzip.open(row_path, "wt", newline="", compresslevel=5)
    row_writer = csv.DictWriter(row_fh, fieldnames=row_fields, extrasaction="ignore")
    row_writer.writeheader()
    prop_worsened_pos = 0; prop_worsened_vel = 0
    n_graphs = 0
    prop_available = kind == "dsrt"

    with torch.no_grad(), C12.default_dtype_context(dtype_str):
        for batch in make_batches(graphs, batch_size):
            batch = batch.to(device)
            # Copy labels/inputs before forward: Official model may mutate target fields.
            q_all = batch.pos.detach().cpu().numpy()
            v_all = batch.velocities.detach().cpu().numpy()
            dq_ref_all = batch.displacements.detach().cpu().clone().numpy()
            vn_ref_all = batch.update_velocities.detach().cpu().clone().numpy()
            ptr = batch.ptr.detach().cpu().numpy()
            if kind == "official":
                out = model(batch)
                dq_pred = (out.target[:, :3] * model.rms_targets[0]).detach().cpu().numpy()
                vn_pred = (out.target[:, 3:6] * model.rms_targets[1]).detach().cpu().numpy()
                dqp = None; vnp = None
            else:
                out = model(batch)
                dq_pred = out["displacements"].detach().cpu().numpy()
                vn_pred = out["velocities"].detach().cpu().numpy()
                dqp = out["proposal_displacements"].detach().cpu().numpy()
                vnp = out["proposal_velocities"].detach().cpu().numpy()
            for gi in range(batch.num_graphs):
                a, e = int(ptr[gi]), int(ptr[gi + 1])
                idx = n_graphs + gi
                q, v = q_all[a:e], v_all[a:e]
                dq_ref, vn_ref = dq_ref_all[a:e], vn_ref_all[a:e]
                dq_p, vn_p = dq_pred[a:e], vn_pred[a:e]
                dq_prop = dqp[a:e] if dqp is not None else None
                vn_prop = vnp[a:e] if vnp is not None else None
                z = np.where(np.arange(len(q)) % 3 == 0, 8, 1)
                masses = np.where(z == 1, 1.008, 15.999)
                d, mol = R12M.frame_metrics(
                    q, v, dq_ref, vn_ref, dq_p, vn_p, masses, CELL, z)
                H, O = z == 1, z == 8
                eq = dq_p - dq_ref; ev = vn_p - vn_ref
                S["final_pos_sq"] += float(np.sum(eq ** 2))
                S["final_vel_sq"] += float(np.sum(ev ** 2))
                S["final_pos_abs"] += float(np.sum(np.abs(eq)))
                S["final_vel_abs"] += float(np.sum(np.abs(ev)))
                S["final_H_pos_sq"] += float(np.sum(eq[H] ** 2))
                S["final_H_vel_sq"] += float(np.sum(ev[H] ** 2))
                S["final_O_pos_sq"] += float(np.sum(eq[O] ** 2))
                S["final_O_vel_sq"] += float(np.sum(ev[O] ** 2))
                S["final_H_pos_abs"] += float(np.sum(np.abs(eq[H])))
                S["final_H_vel_abs"] += float(np.sum(np.abs(ev[H])))
                S["final_O_pos_abs"] += float(np.sum(np.abs(eq[O])))
                S["final_O_vel_abs"] += float(np.sum(np.abs(ev[O])))
                counts["all"] += eq.size
                counts["H"] += int(H.sum()) * 3; counts["O"] += int(O.sum()) * 3
                S["mass_pos"] += float(np.sum(masses[:, None] * eq ** 2))
                S["mass_vel"] += float(np.sum(masses[:, None] * ev ** 2))
                fl = 0.5 * (float(np.mean((eq / rms_q) ** 2)) + float(np.mean((ev / rms_v) ** 2)))
                S["endpoint_norm_loss"] += fl
                for src_key, dst_key in (("ke_trans_err", "ke_trans"),
                                         ("ke_rot_err", "ke_rot"),
                                         ("ke_int_err", "ke_int"),
                                         ("ke_total_err", "ke_total")):
                    mol_abs[dst_key] += float(np.sum(np.abs(np.asarray(mol[src_key], dtype=np.float64))))
                mol_count += int(len(mol["ke_trans_err"]))
                for k in frame_fields:
                    frame_sum[k] += float(d[k])
                row = {
                    "run_id": run_meta["run_id"], "arm": run_meta["arm"],
                    "variant": run_meta["variant"], "seed_name": run_meta["seed_name"],
                    "seed": run_meta["seed"], "which": run_meta["node"],
                    "split": split, "sample_id": idx,
                    "checkpoint_step": run_meta.get("checkpoint_step"),
                    "eval_dtype": dtype_str,
                    "final_pos_RMSE_A": float(np.sqrt(np.mean(eq ** 2))),
                    "final_vel_RMSE_A_fs": float(np.sqrt(np.mean(ev ** 2))),
                    "final_pos_MAE_A": float(np.mean(np.abs(eq))),
                    "final_vel_MAE_A_fs": float(np.mean(np.abs(ev))),
                    "final_H_pos_RMSE_A": float(np.sqrt(np.mean(eq[H] ** 2))),
                    "final_H_vel_RMSE_A_fs": float(np.sqrt(np.mean(ev[H] ** 2))),
                    "final_O_pos_RMSE_A": float(np.sqrt(np.mean(eq[O] ** 2))),
                    "final_O_vel_RMSE_A_fs": float(np.sqrt(np.mean(ev[O] ** 2))),
                    **{k: float(d[k]) for k in frame_fields},
                }
                if kind == "dsrt":
                    eqp = dq_prop - dq_ref; evp = vn_prop - vn_ref
                    S["prop_pos_sq"] += float(np.sum(eqp ** 2))
                    S["prop_vel_sq"] += float(np.sum(evp ** 2))
                    S["prop_pos_abs"] += float(np.sum(np.abs(eqp)))
                    S["prop_vel_abs"] += float(np.sum(np.abs(evp)))
                    S["prop_H_pos_sq"] += float(np.sum(eqp[H] ** 2))
                    S["prop_H_vel_sq"] += float(np.sum(evp[H] ** 2))
                    S["prop_O_pos_sq"] += float(np.sum(eqp[O] ** 2))
                    S["prop_O_vel_sq"] += float(np.sum(evp[O] ** 2))
                    corr_q = dq_p - dq_prop; corr_v = vn_p - vn_prop
                    tq = dq_ref - dq_prop; tv = vn_ref - vn_prop
                    S["corr_q_sq"] += float(np.sum(corr_q ** 2))
                    S["corr_v_sq"] += float(np.sum(corr_v ** 2))
                    S["t_q_sq"] += float(np.sum(tq ** 2))
                    S["t_v_sq"] += float(np.sum(tv ** 2))
                    S["global_corr_t_q_dot"] += float(np.sum(corr_q * tq))
                    S["global_corr_t_v_dot"] += float(np.sum(corr_v * tv))
                    cos_q = vec_cos(corr_q, tq); cos_v = vec_cos(corr_v, tv)
                    S["cos_q_dot"] += cos_q if math.isfinite(cos_q) else 0.0
                    S["cos_v_dot"] += cos_v if math.isfinite(cos_v) else 0.0
                    S["cos_q_valid"] += 1.0 if math.isfinite(cos_q) else 0.0
                    S["cos_v_valid"] += 1.0 if math.isfinite(cos_v) else 0.0
                    pl = 0.5 * (float(np.mean((eqp / rms_q) ** 2)) + float(np.mean((evp / rms_v) ** 2)))
                    S["proposal_norm_loss"] += pl
                    if float(np.mean(eq ** 2)) > float(np.mean(eqp ** 2)):
                        prop_worsened_pos += 1
                    if float(np.mean(ev ** 2)) > float(np.mean(evp ** 2)):
                        prop_worsened_vel += 1
                    row.update({
                        "proposal_pos_RMSE_A": float(np.sqrt(np.mean(eqp ** 2))),
                        "proposal_vel_RMSE_A_fs": float(np.sqrt(np.mean(evp ** 2))),
                        "proposal_pos_MAE_A": float(np.mean(np.abs(eqp))),
                        "proposal_vel_MAE_A_fs": float(np.mean(np.abs(evp))),
                        "proposal_H_pos_RMSE_A": float(np.sqrt(np.mean(eqp[H] ** 2))),
                        "proposal_H_vel_RMSE_A_fs": float(np.sqrt(np.mean(evp[H] ** 2))),
                        "proposal_O_pos_RMSE_A": float(np.sqrt(np.mean(eqp[O] ** 2))),
                        "proposal_O_vel_RMSE_A_fs": float(np.sqrt(np.mean(evp[O] ** 2))),
                        "cos_corr_target_minus_proposal_pos": cos_q,
                        "cos_corr_target_minus_proposal_vel": cos_v,
                        "refinement_gain_pos": 1.0 - float(np.mean(eq ** 2)) / max(float(np.mean(eqp ** 2)), 1e-30),
                        "refinement_gain_vel": 1.0 - float(np.mean(ev ** 2)) / max(float(np.mean(evp ** 2)), 1e-30),
                        "refinement_gain_pos_H": 1.0 - float(np.mean(eq[H] ** 2)) / max(float(np.mean(eqp[H] ** 2)), 1e-30),
                        "refinement_gain_pos_O": 1.0 - float(np.mean(eq[O] ** 2)) / max(float(np.mean(eqp[O] ** 2)), 1e-30),
                        "refinement_gain_vel_H": 1.0 - float(np.mean(ev[H] ** 2)) / max(float(np.mean(evp[H] ** 2)), 1e-30),
                        "refinement_gain_vel_O": 1.0 - float(np.mean(ev[O] ** 2)) / max(float(np.mean(evp[O] ** 2)), 1e-30),
                    })
                row_writer.writerow(row)
                n_graphs += 1
    row_fh.close()

    def rmse(key, count_key):
        return math.sqrt(S[key] / max(counts[count_key], 1))

    gcos_q = (S["global_corr_t_q_dot"] /
              math.sqrt(max(S["corr_q_sq"] * S["t_q_sq"], 1e-30))) if kind == "dsrt" else None
    gcos_v = (S["global_corr_t_v_dot"] /
              math.sqrt(max(S["corr_v_sq"] * S["t_v_sq"], 1e-30))) if kind == "dsrt" else None
    summary = {
        "run_id": run_meta["run_id"], "arm": run_meta["arm"],
        "variant": run_meta["variant"], "seed_name": run_meta["seed_name"],
        "seed": run_meta["seed"], "alpha": run_meta.get("alpha"),
        "beta": run_meta.get("beta"), "which": run_meta["node"],
        "node": run_meta["node"],
        "checkpoint_path": run_meta["checkpoint_path"],
        "checkpoint_step": run_meta.get("checkpoint_step"),
        "eval_dtype": dtype_str, "split": split, "n_frames": n_graphs,
        "position_RMSE_A": rmse("final_pos_sq", "all"),
        "velocity_RMSE_A_fs": rmse("final_vel_sq", "all"),
        "position_MAE_A": S["final_pos_abs"] / counts["all"],
        "velocity_MAE_A_fs": S["final_vel_abs"] / counts["all"],
        "H_position_RMSE_A": rmse("final_H_pos_sq", "H"),
        "O_position_RMSE_A": rmse("final_O_pos_sq", "O"),
        "H_velocity_RMSE_A_fs": rmse("final_H_vel_sq", "H"),
        "O_velocity_RMSE_A_fs": rmse("final_O_vel_sq", "O"),
        "H_position_MAE_A": S["final_H_pos_abs"] / max(counts["H"], 1),
        "O_position_MAE_A": S["final_O_pos_abs"] / max(counts["O"], 1),
        "H_velocity_MAE_A_fs": S["final_H_vel_abs"] / max(counts["H"], 1),
        "O_velocity_MAE_A_fs": S["final_O_vel_abs"] / max(counts["O"], 1),
        "mass_weighted_position_RMSE_A": math.sqrt(
            S["mass_pos"] / (n_graphs * (128 * 1.008 + 64 * 15.999) * 3)),
        "mass_weighted_velocity_RMSE_A_fs": math.sqrt(
            S["mass_vel"] / (n_graphs * (128 * 1.008 + 64 * 15.999) * 3)),
        "endpoint_normalized_loss_unweighted_final": S["endpoint_norm_loss"] / n_graphs,
        "proposal_available": bool(prop_available),
    }
    if prop_available:
        summary.update({
            "proposal_normalized_loss": S["proposal_norm_loss"] / n_graphs,
            "proposal_position_RMSE_A": rmse("prop_pos_sq", "all"),
            "proposal_velocity_RMSE_A_fs": rmse("prop_vel_sq", "all"),
            "proposal_H_position_RMSE_A": rmse("prop_H_pos_sq", "H"),
            "proposal_O_position_RMSE_A": rmse("prop_O_pos_sq", "O"),
            "proposal_H_velocity_RMSE_A_fs": rmse("prop_H_vel_sq", "H"),
            "proposal_O_velocity_RMSE_A_fs": rmse("prop_O_vel_sq", "O"),
            "refinement_gain_position_fraction": 1.0 - S["final_pos_sq"] / max(S["prop_pos_sq"], 1e-30),
            "refinement_gain_velocity_fraction": 1.0 - S["final_vel_sq"] / max(S["prop_vel_sq"], 1e-30),
            "refinement_gain_H_position_fraction": 1.0 - S["final_H_pos_sq"] / max(S["prop_H_pos_sq"], 1e-30),
            "refinement_gain_O_position_fraction": 1.0 - S["final_O_pos_sq"] / max(S["prop_O_pos_sq"], 1e-30),
            "refinement_gain_H_velocity_fraction": 1.0 - S["final_H_vel_sq"] / max(S["prop_H_vel_sq"], 1e-30),
            "refinement_gain_O_velocity_fraction": 1.0 - S["final_O_vel_sq"] / max(S["prop_O_vel_sq"], 1e-30),
            "correction_RMS_over_proposal_error_RMS_position": math.sqrt(S["corr_q_sq"] / max(S["prop_pos_sq"], 1e-30)),
            "correction_RMS_over_proposal_error_RMS_velocity": math.sqrt(S["corr_v_sq"] / max(S["prop_vel_sq"], 1e-30)),
            "cos_correction_target_minus_proposal_position_global": gcos_q,
            "cos_correction_target_minus_proposal_velocity_global": gcos_v,
            "cos_correction_target_minus_proposal_position_frame_mean": (
                S["cos_q_dot"] / S["cos_q_valid"] if S["cos_q_valid"] else None),
            "cos_correction_target_minus_proposal_velocity_frame_mean": (
                S["cos_v_dot"] / S["cos_v_valid"] if S["cos_v_valid"] else None),
            "worsened_frames_position": int(prop_worsened_pos),
            "worsened_frames_velocity": int(prop_worsened_vel),
        })
    else:
        for k in ("proposal_normalized_loss", "proposal_position_RMSE_A", "proposal_velocity_RMSE_A_fs",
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
                  "worsened_frames_position", "worsened_frames_velocity"):
            summary[k] = None
    summary.update({k: frame_sum[k] / n_graphs for k in frame_fields})
    summary.update({
        "KE_trans_MAE_per_molecule_eV": mol_abs["ke_trans"] / max(mol_count, 1),
        "KE_rot_MAE_per_molecule_eV": mol_abs["ke_rot"] / max(mol_count, 1),
        "KE_internal_MAE_per_molecule_eV": mol_abs["ke_int"] / max(mol_count, 1),
        "KE_total_MAE_per_molecule_eV": mol_abs["ke_total"] / max(mol_count, 1),
        "n_molecules": mol_count,
        "eval_seconds": time.time() - t0,
        "per_frame_csv_gz": (str(row_path.relative_to(R.ROOT))
                             if str(row_path).startswith(str(R.ROOT)) else str(row_path)),
    })
    return summary


def evaluate_collective_typed(model, run_meta, val_graphs, batch_size, device, dtype_str):
    model.eval()
    S = defaultdict(float)
    counts = defaultdict(int)
    with torch.no_grad():
        for batch in make_batches(val_graphs, batch_size):
            batch = batch.to(device)
            out_on = model(batch, return_context=True)
            ctx = out_on["context"]
            s_pre = ctx["scalar_before"]; v_pre = ctx["vector_before"]
            ds = ctx["scalar_delta"]; dv = ctx["vector_delta"]
            S["s_pre_sq"] += float(s_pre.square().sum())
            S["v_pre_sq"] += float(v_pre.square().sum())
            S["ds_sq"] += float(ds.square().sum())
            S["dv_sq"] += float(dv.square().sum())
            out_off = model.forward_without_collective(batch)
            dq_on = out_on["displacements"]; dv_on = out_on["velocities"]
            dq_off = out_off["displacements"]; dv_off = out_off["velocities"]
            S["delta_out_pos_sq"] += float((dq_on - dq_off).square().sum())
            S["delta_out_vel_sq"] += float((dv_on - dv_off).square().sum())
            S["eq_on_sq"] += float((dq_on - batch.displacements).square().sum())
            S["ev_on_sq"] += float((dv_on - batch.update_velocities).square().sum())
            S["eq_off_sq"] += float((dq_off - batch.displacements).square().sum())
            S["ev_off_sq"] += float((dv_off - batch.update_velocities).square().sum())
            counts["n_atoms"] += int(dq_on.numel())
    n_atoms = max(counts["n_atoms"], 1)
    return {
        "run_id": run_meta["run_id"], "arm": run_meta["arm"],
        "variant": run_meta["variant"], "seed_name": run_meta["seed_name"],
        "seed": run_meta["seed"], "node": run_meta["node"],
        "which": run_meta["node"], "checkpoint_step": run_meta.get("checkpoint_step"),
        "checkpoint_path": run_meta["checkpoint_path"], "eval_dtype": dtype_str,
        "n_frames": len(val_graphs),
        "collective_scalar_relative_residual_RMS": math.sqrt(S["ds_sq"] / max(S["s_pre_sq"], 1e-30)),
        "collective_vector_relative_residual_RMS": math.sqrt(S["dv_sq"] / max(S["v_pre_sq"], 1e-30)),
        "collective_ds_RMS": math.sqrt(S["ds_sq"] / n_atoms),
        "collective_dv_RMS": math.sqrt(S["dv_sq"] / n_atoms),
        "collective_output_change_position_RMS_A": math.sqrt(S["delta_out_pos_sq"] / n_atoms),
        "collective_output_change_velocity_RMS_A_fs": math.sqrt(S["delta_out_vel_sq"] / n_atoms),
        "endpoint_position_RMSE_with_collective_A": math.sqrt(S["eq_on_sq"] / n_atoms),
        "endpoint_velocity_RMSE_with_collective_A_fs": math.sqrt(S["ev_on_sq"] / n_atoms),
        "endpoint_position_RMSE_without_collective_A": math.sqrt(S["eq_off_sq"] / n_atoms),
        "endpoint_velocity_RMSE_without_collective_A_fs": math.sqrt(S["ev_off_sq"] / n_atoms),
        "delta_position_RMSE_with_minus_without_collective_A": (
            math.sqrt(S["eq_on_sq"] / n_atoms) - math.sqrt(S["eq_off_sq"] / n_atoms)),
        "delta_velocity_RMSE_with_minus_without_collective_A_fs": (
            math.sqrt(S["ev_on_sq"] / n_atoms) - math.sqrt(S["ev_off_sq"] / n_atoms)),
    }


def control_best60k_step(cfg):
    """P0_seed1 best VAL selection checkpoint within <=60k budget (read-only curves)."""
    rows = []
    for p in (R.ROOT / "runs/round13_P0_seed1/training_curve.jsonl",
              R.ROOT / "runs/round13_stage2_P0_seed1/training_curve.jsonl"):
        if p.exists():
            for ln in p.read_text().splitlines():
                if ln.strip():
                    rows.append(json.loads(ln))
    rows = [r for r in rows if 0 < int(r["step"]) <= 60000 and "validation" in r]
    best = min(rows, key=lambda r: float(r["validation"]["selection_loss"]))
    return int(best["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=R.CONFIG_PATH)
    ap.add_argument("--arm", default="all",
                    choices=["all", "R14-FP64", "R14-L2", "P0_seed1", "Official"])
    ap.add_argument("--nodes", default=None,
                    help="comma-separated node names; default all for arm")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-collective", action="store_true")
    args = ap.parse_args()
    cfg = R.load_config(args.config)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    arms = R.ARM_ORDER + ["P0_seed1", "Official"] if args.arm == "all" else [args.arm]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    want_nodes = [n.strip() for n in args.nodes.split(",")] if args.nodes else None
    best60 = control_best60k_step(cfg)
    p0_bm = R.read_json(R.ROOT / "runs/round13_stage2_P0_seed1/best_meta.json")
    t_all = time.time()
    for arm in arms:
        specs = node_specs(cfg, arm, best60, int(p0_bm["best_step"]))
        if want_nodes is not None:
            specs = [s for s in specs if s[0] in want_nodes]
        # Load graphs once per dtype used by this arm
        graph_cache = {}
        for node, ckpt, step, dtype_str, kind in specs:
            if not Path(ckpt).exists():
                raise FileNotFoundError(ckpt)
            for split in splits:
                summary_path = WORK / f"{arm}__{node}__{split}_summary.json"
                per_frame = WORK / f"{arm}__{node}__{split}_per_frame.csv.gz"
                if summary_path.exists() and per_frame.exists() and not args.force:
                    print(f"[r14eval] skip {arm} {node} {split}", flush=True)
                    continue
                td = torch.float64 if dtype_str == "fp64" else torch.float32
                if (split, str(td)) not in graph_cache:
                    t = time.time()
                    graph_cache[(split, str(td))] = R.load_graphs(
                        R.CACHE, split, td, cfg)
                    print(f"[r14eval] loaded {split} {td} in {time.time()-t:.1f}s",
                          flush=True)
                graphs = graph_cache[(split, str(td))]
                model, payload, run_cfg, alpha, beta, kind2, model_dtype = \
                    load_model_for_eval(arm, ckpt, device)
                if arm == "Official":
                    run_meta = {
                        "run_id": "Official", "arm": "Official",
                        "variant": "Official", "seed_name": "official",
                        "seed": 0, "alpha": None, "beta": None,
                        "node": node, "checkpoint_path": str(ckpt),
                        "checkpoint_step": None, "rms_targets": None,
                    }
                    if str(model_dtype) != dtype_str:
                        raise TypeError(f"Official dtype {model_dtype} != {dtype_str}")
                else:
                    rms = run_cfg["normalization"]["rms_targets"]
                    payload_b = payload.get("baseline", {})
                    variant = arm if arm in R.ARM_ORDER else str(
                        payload.get("variant", "P0"))
                    if arm == "P0_seed1":
                        variant = "P0"
                    run_meta = {
                        "run_id": arm, "arm": arm, "variant": variant,
                        "seed_name": R.SEED_NAME, "seed": R.SEED,
                        "alpha": alpha, "beta": beta, "node": node,
                        "checkpoint_path": str(ckpt),
                        "checkpoint_step": step,
                        "rms_targets": [float(x) for x in rms],
                    }
                    exp_dtype = "fp64" if arm == "R14-FP64" else "fp32"
                    if dtype_str != exp_dtype:
                        raise ValueError("dtype spec mismatch")
                sm = evaluate_split_typed(
                    model, kind2, run_meta, split, graphs, args.batch_size,
                    device, dtype_str)
                sm["parameters"] = R.count_parameters(model)
                R.write_json(summary_path, sm)
                print(f"[r14eval] {arm} {node} {split} pos={sm['position_RMSE_A']:.6e} "
                      f"vel={sm['velocity_RMSE_A_fs']:.6e} "
                      f"Hpos={sm['H_position_RMSE_A']:.6e} Opos={sm['O_position_RMSE_A']:.6e} "
                      f"sec={sm['eval_seconds']:.1f}", flush=True)
                if (split == "val" and kind2 == "dsrt" and not args.skip_collective):
                    coll_path = WORK / f"{arm}__{node}__collective.json"
                    if not coll_path.exists() or args.force:
                        cm = evaluate_collective_typed(
                            model, run_meta, graphs, args.batch_size, device, dtype_str)
                        R.write_json(coll_path, cm)
                        print(f"[r14eval] {arm} {node} collective scalar_rel="
                              f"{cm['collective_scalar_relative_residual_RMS']:.6e} "
                              f"leave_out_dpos="
                              f"{cm['delta_position_RMSE_with_minus_without_collective_A']:.3e}",
                              flush=True)
                del model, payload
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        graph_cache.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"[r14eval] ALL DONE elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
