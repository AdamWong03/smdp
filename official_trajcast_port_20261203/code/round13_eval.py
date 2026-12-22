"""Round-13 Stage-1 unified evaluation for one run_id (best/final + collective).

Inference only, no weight changes. Uses production/r12 molecular geometry
definitions and canonical global atom-component RMSE for primary metrics.
Per-run summary JSON + compressed per-frame CSV + collective JSON.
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
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C12
import round12_endpoint_molecular as R12M
import round13_common as R13
from round13_model import BaselineRelationalTransition

OUT = R13.OUT
WORK = OUT / "_work/eval"
WORK.mkdir(parents=True, exist_ok=True)
CELL = np.array([[12.4172, 0.0, 0.0], [0.0, 12.4172, 0.0], [0.0, 0.0, 12.4172]], dtype=np.float64)


def load_run_model(ckpt: Path, device):
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    cfg = payload["config"]
    b = payload.get("baseline", {})
    alpha = float(b.get("alpha", cfg.get("baseline", {}).get("alpha")))
    beta = float(b.get("beta", cfg.get("baseline", {}).get("beta")))
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = BaselineRelationalTransition(
            cfg["model"], rms_targets=tuple(cfg["normalization"]["rms_targets"]),
            alpha=alpha, beta=beta)
        state = {}
        for k, v in payload["model"].items():
            state[k] = v.float() if torch.is_floating_point(v) else v.clone()
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
    finally:
        torch.set_default_dtype(old)
    return model, payload, cfg, alpha, beta


def cast_f32_graphs(split):
    ds = C12.load_validation_graphs(split, dtype=torch.float64)
    return [C12.cast_graph(ds[i].clone(), torch.float32) for i in range(len(ds))]


def vec_cos(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.sum(a * b) / den) if den > 1e-30 else float("nan")


def species_mask(z):
    return z == 1, z == 8


def evaluate_split(model, cfg, run_meta, which, split, graphs, batch_size, device):
    t0 = time.time()
    rms_q, rms_v = [float(x) for x in cfg["normalization"]["rms_targets"]]
    n_graphs = 0
    # global sums for canonical RMSE / errors
    S = defaultdict(float)
    counts = defaultdict(int)
    # frame-level scalar accumulators (average over frames)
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
        "KE_trans_pred_eV", "KE_trans_ref_eV", "KE_rot_pred_eV", "KE_rot_ref_eV",
        "KE_internal_pred_eV", "KE_internal_ref_eV", "KE_total_pred_eV", "KE_total_ref_eV",
        "KE_trans_error_eV", "KE_rot_error_eV", "KE_internal_error_eV", "KE_total_error_eV",
    ]
    frame_sum = {k: 0.0 for k in frame_fields}
    # molecule-level absolute KE errors (mean absolute over all molecules)
    mol_abs = {"ke_trans": 0.0, "ke_rot": 0.0, "ke_int": 0.0, "ke_total": 0.0}
    mol_count = 0
    # per-frame rows written gz
    row_path = WORK / f"{run_meta['run_id']}__{which}__{split}_per_frame.csv.gz"
    row_fh = gzip.open(row_path, "wt", newline="", compresslevel=5)
    row_writer = None
    overwrite_h = 0.0; overwrite_n = 0
    prop_worsened_pos = 0; prop_worsened_vel = 0

    for idx, q, v, dq_ref, vn_ref, dq_pred, vn_pred, dqp, vnp in R12M.iter_predictions(
            model, "dsrt", graphs, batch_size, device, "fp32"):
        n_graphs += 1
        z = np.where(np.arange(len(q)) % 3 == 0, 8, 1)
        masses = np.where(z == 1, 1.008, 15.999)
        # verify cell is constant official cell (only used by frame_metrics)
        d, mol = R12M.frame_metrics(q, v, dq_ref, vn_ref, dq_pred, vn_pred, masses, CELL, z)
        H, O = species_mask(z)
        eq = dq_pred - dq_ref; ev = vn_pred - vn_ref
        eqp = dqp - dq_ref; evp = vnp - vn_ref
        # global accumulators final & proposal
        S["final_pos_sq"] += float(np.sum(eq ** 2)); S["final_vel_sq"] += float(np.sum(ev ** 2))
        S["prop_pos_sq"] += float(np.sum(eqp ** 2)); S["prop_vel_sq"] += float(np.sum(evp ** 2))
        S["final_pos_abs"] += float(np.sum(np.abs(eq))); S["final_vel_abs"] += float(np.sum(np.abs(ev)))
        S["final_H_pos_sq"] += float(np.sum(eq[H] ** 2)); S["final_H_vel_sq"] += float(np.sum(ev[H] ** 2))
        S["final_O_pos_sq"] += float(np.sum(eq[O] ** 2)); S["final_O_vel_sq"] += float(np.sum(ev[O] ** 2))
        S["final_H_pos_abs"] += float(np.sum(np.abs(eq[H]))); S["final_H_vel_abs"] += float(np.sum(np.abs(ev[H])))
        S["final_O_pos_abs"] += float(np.sum(np.abs(eq[O]))); S["final_O_vel_abs"] += float(np.sum(np.abs(ev[O])))
        S["prop_H_pos_sq"] += float(np.sum(eqp[H] ** 2)); S["prop_H_vel_sq"] += float(np.sum(evp[H] ** 2))
        S["prop_O_pos_sq"] += float(np.sum(eqp[O] ** 2)); S["prop_O_vel_sq"] += float(np.sum(evp[O] ** 2))
        counts["all"] += eq.size
        counts["H"] += int(H.sum()) * 3; counts["O"] += int(O.sum()) * 3
        # mass-weighted (unweighted per atom mass*err^2 / mass sum /3)
        S["mass_pos"] += float(np.sum(masses[:, None] * eq ** 2))
        S["mass_vel"] += float(np.sum(masses[:, None] * ev ** 2))
        # proposals / correction
        corr_q = dq_pred - dqp; corr_v = vn_pred - vnp
        tq = dq_ref - dqp; tv = vn_ref - vnp
        S["corr_q_sq"] += float(np.sum(corr_q ** 2)); S["corr_v_sq"] += float(np.sum(corr_v ** 2))
        S["t_q_sq"] += float(np.sum(tq ** 2)); S["t_v_sq"] += float(np.sum(tv ** 2))
        cos_q = vec_cos(corr_q, tq); cos_v = vec_cos(corr_v, tv)
        S["cos_q_dot"] += cos_q if math.isfinite(cos_q) else 0.0
        S["cos_v_dot"] += cos_v if math.isfinite(cos_v) else 0.0
        S["cos_q_valid"] += 1.0 if math.isfinite(cos_q) else 0.0
        S["cos_v_valid"] += 1.0 if math.isfinite(cos_v) else 0.0
        # global concatenated cosine across frames
        S["global_corr_t_q_dot"] += float(np.sum(corr_q * tq))
        S["global_corr_t_v_dot"] += float(np.sum(corr_v * tv))
        # per-frame normalized endpoint loss
        fl = 0.5 * (float(np.mean((eq / rms_q) ** 2)) + float(np.mean((ev / rms_v) ** 2)))
        pl = 0.5 * (float(np.mean((eqp / rms_q) ** 2)) + float(np.mean((evp / rms_v) ** 2)))
        S["endpoint_norm_loss"] += fl; S["proposal_norm_loss"] += pl
        # molecule-level KE absolute errors
        for src_key, dst_key in (("ke_trans_err", "ke_trans"), ("ke_rot_err", "ke_rot"),
                                 ("ke_int_err", "ke_int"), ("ke_total_err", "ke_total")):
            arr = np.asarray(mol[src_key], dtype=np.float64)
            mol_abs[dst_key] += float(np.sum(np.abs(arr)))
        mol_count += int(len(mol["ke_trans_err"]))
        # worsened frame counts
        if float(np.mean(eq ** 2)) > float(np.mean(eqp ** 2)) + 0.0:
            prop_worsened_pos += 1
        if float(np.mean(ev ** 2)) > float(np.mean(evp ** 2)) + 0.0:
            prop_worsened_vel += 1
        for k in frame_fields:
            frame_sum[k] += float(d[k])
        # per-frame row (compact but complete)
        row = {
            "run_id": run_meta["run_id"], "variant": run_meta["variant"],
            "seed_name": run_meta["seed_name"], "seed": run_meta["seed"],
            "which": which, "split": split, "sample_id": idx,
            "final_pos_RMSE_A": float(np.sqrt(np.mean(eq ** 2))),
            "final_vel_RMSE_A_fs": float(np.sqrt(np.mean(ev ** 2))),
            "final_pos_MAE_A": float(np.mean(np.abs(eq))),
            "final_vel_MAE_A_fs": float(np.mean(np.abs(ev))),
            "proposal_pos_RMSE_A": float(np.sqrt(np.mean(eqp ** 2))),
            "proposal_vel_RMSE_A_fs": float(np.sqrt(np.mean(evp ** 2))),
            "proposal_pos_MAE_A": float(np.mean(np.abs(eqp))),
            "proposal_vel_MAE_A_fs": float(np.mean(np.abs(evp))),
            "final_H_pos_RMSE_A": float(np.sqrt(np.mean(eq[H] ** 2))),
            "final_H_vel_RMSE_A_fs": float(np.sqrt(np.mean(ev[H] ** 2))),
            "final_O_pos_RMSE_A": float(np.sqrt(np.mean(eq[O] ** 2))),
            "final_O_vel_RMSE_A_fs": float(np.sqrt(np.mean(ev[O] ** 2))),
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
            **{k: d[k] for k in frame_fields},
        }
        if row_writer is None:
            row_writer = csv.DictWriter(row_fh, fieldnames=list(row.keys()))
            row_writer.writeheader()
        row_writer.writerow(row)
    row_fh.close()

    def rmse(key, count_key):
        return math.sqrt(S[key] / max(counts[count_key], 1))
    # global concatenated cosine
    gcos_q = (S["global_corr_t_q_dot"] /
              math.sqrt(max(S["corr_q_sq"] * S["t_q_sq"], 1e-30)))
    gcos_v = (S["global_corr_t_v_dot"] /
              math.sqrt(max(S["corr_v_sq"] * S["t_v_sq"], 1e-30)))
    summary = {
        "run_id": run_meta["run_id"], "variant": run_meta["variant"],
        "seed_name": run_meta["seed_name"], "seed": run_meta["seed"],
        "alpha": run_meta["alpha"], "beta": run_meta["beta"],
        "which": which, "checkpoint_path": run_meta["checkpoint_path"],
        "checkpoint_step": run_meta.get("checkpoint_step"),
        "split": split, "n_frames": n_graphs,
        # canonical global RMSE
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
            S["mass_pos"] / (sum((128 * 1.008 + 64 * 15.999) for _ in range(n_graphs)) * 3)),
        "mass_weighted_velocity_RMSE_A_fs": math.sqrt(
            S["mass_vel"] / (sum((128 * 1.008 + 64 * 15.999) for _ in range(n_graphs)) * 3)),
        "endpoint_normalized_loss_unweighted_final": S["endpoint_norm_loss"] / n_graphs,
        "proposal_normalized_loss": S["proposal_norm_loss"] / n_graphs,
        # proposal / refinement global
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
        # molecular geometry / modes / KE (frame means)
        **{k: frame_sum[k] / n_graphs for k in frame_fields},
        # molecule-level KE MAE
        "KE_trans_MAE_per_molecule_eV": mol_abs["ke_trans"] / max(mol_count, 1),
        "KE_rot_MAE_per_molecule_eV": mol_abs["ke_rot"] / max(mol_count, 1),
        "KE_internal_MAE_per_molecule_eV": mol_abs["ke_int"] / max(mol_count, 1),
        "KE_total_MAE_per_molecule_eV": mol_abs["ke_total"] / max(mol_count, 1),
        "n_molecules": mol_count,
        "eval_seconds": time.time() - t0,
        "per_frame_csv_gz": str(row_path),
    }
    return summary


@torch.no_grad()
def evaluate_collective(model, val_graphs, batch_size, device):
    """Full VAL1250 instrumental forward with/without collective; inference only."""
    model.eval()
    S = defaultdict(float)
    counts = defaultdict(int)
    # store per-batch? accumulate global sums across all frames/atoms
    loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        out_on = model(batch, return_context=True)
        ctx = out_on["context"]
        s_pre = ctx["scalar_before"]; v_pre = ctx["vector_before"]
        ds = ctx["scalar_delta"]; dv = ctx["vector_delta"]
        S["s_pre_sq"] += float(s_pre.square().sum().item())
        S["v_pre_sq"] += float(v_pre.square().sum().item())
        S["ds_sq"] += float(ds.square().sum().item())
        S["dv_sq"] += float(dv.square().sum().item())
        out_off = model.forward_without_collective(batch)
        dq_on = out_on["displacements"]; dv_on = out_on["velocities"]
        dq_off = out_off["displacements"]; dv_off = out_off["velocities"]
        S["delta_out_pos_sq"] += float((dq_on - dq_off).square().sum().item())
        S["delta_out_vel_sq"] += float((dv_on - dv_off).square().sum().item())
        S["eq_on_sq"] += float((dq_on - batch.displacements).square().sum().item())
        S["ev_on_sq"] += float((dv_on - batch.update_velocities).square().sum().item())
        S["eq_off_sq"] += float((dq_off - batch.displacements).square().sum().item())
        S["ev_off_sq"] += float((dv_off - batch.update_velocities).square().sum().item())
        counts["n_atoms"] += int(dq_on.numel())
    return {
        "n_frames": len(val_graphs),
        "collective_scalar_relative_residual_RMS": math.sqrt(S["ds_sq"] / max(S["s_pre_sq"], 1e-30)),
        "collective_vector_relative_residual_RMS": math.sqrt(S["dv_sq"] / max(S["v_pre_sq"], 1e-30)),
        "collective_ds_RMS": math.sqrt(S["ds_sq"] / counts["n_atoms"]),
        "collective_dv_RMS": math.sqrt(S["dv_sq"] / counts["n_atoms"]),
        "collective_output_change_position_RMS_A": math.sqrt(S["delta_out_pos_sq"] / counts["n_atoms"]),
        "collective_output_change_velocity_RMS_A_fs": math.sqrt(S["delta_out_vel_sq"] / counts["n_atoms"]),
        "endpoint_position_RMSE_with_collective_A": math.sqrt(S["eq_on_sq"] / counts["n_atoms"]),
        "endpoint_velocity_RMSE_with_collective_A_fs": math.sqrt(S["ev_on_sq"] / counts["n_atoms"]),
        "endpoint_position_RMSE_without_collective_A": math.sqrt(S["eq_off_sq"] / counts["n_atoms"]),
        "endpoint_velocity_RMSE_without_collective_A_fs": math.sqrt(S["ev_off_sq"] / counts["n_atoms"]),
        "delta_position_RMSE_with_minus_without_collective_A": math.sqrt(
            S["eq_on_sq"] / counts["n_atoms"]) - math.sqrt(S["eq_off_sq"] / counts["n_atoms"]),
        "delta_velocity_RMSE_with_minus_without_collective_A_fs": math.sqrt(
            S["ev_on_sq"] / counts["n_atoms"]) - math.sqrt(S["ev_off_sq"] / counts["n_atoms"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True, choices=R13.RUN_IDS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--skip-endpoint", action="store_true")
    ap.add_argument("--skip-collective", action="store_true")
    args = ap.parse_args()
    C12.initialize_standard_flags()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_id = args.run_id
    run_dir = R13.run_dir(run_id)
    meta = R13.read_json(run_dir / "metadata.json")
    base = R13.read_json(run_dir / "config.json")
    done_path = WORK / f"{run_id}__eval_done.json"
    if done_path.exists():
        print(f"[eval] skip already done {run_id}", flush=True)
        return
    t0 = time.time()
    val_graphs = cast_f32_graphs("val")
    test_graphs = cast_f32_graphs("test")
    summaries = []
    # Choose checkpoints: best always; final only when its step differs from best step.
    best_meta = R13.read_json(run_dir / "best_meta.json")
    ckpts = [("best", run_dir / "best.pt", int(best_meta["best_step"]))]
    complete = R13.read_json(run_dir / "stage1_complete.json")
    if int(complete["optimizer_steps"]) != int(best_meta["best_step"]):
        ckpts.append(("final", run_dir / "stage1_final.pt", int(complete["optimizer_steps"])))
    for which, ckpt_path, step in ckpts:
        model, payload, cfg, alpha, beta = load_run_model(ckpt_path, device)
        run_meta = {
            "run_id": run_id, "variant": meta["variant"], "seed_name": meta["seed_name"],
            "seed": meta["seed"], "alpha": alpha, "beta": beta,
            "checkpoint_path": str(ckpt_path), "checkpoint_step": step,
        }
        for split, graphs in (("val", val_graphs), ("test", test_graphs)):
            out_json = WORK / f"{run_id}__{which}__{split}_summary.json"
            if not args.skip_endpoint or not out_json.exists():
                print(f"[eval] {run_id} {which} {split} start", flush=True)
                sm = evaluate_split(model, cfg, run_meta, which, split, graphs,
                                    args.batch_size, device)
                R13.write_json(out_json, sm)
                sums = {k: v for k, v in sm.items() if not k.startswith("per_frame")}
                summaries.append(sums)
                print(f"[eval] {run_id} {which} {split} done pos={sm['position_RMSE_A']:.6e} "
                      f"vel={sm['velocity_RMSE_A_fs']:.6e} H/O pos={sm['H_position_RMSE_A']:.6e}/"
                      f"{sm['O_position_RMSE_A']:.6e} sec={sm['eval_seconds']:.1f}", flush=True)
            else:
                sm = R13.read_json(out_json)
                summaries.append({k: v for k, v in sm.items() if not k.startswith("per_frame")})
        del model, payload
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    collective = None
    if not args.skip_collective:
        ckpts_coll = [("epoch20", run_dir / "checkpoints" / "epoch_0020.pt", int(complete["epoch20_step"]))
                      if "epoch20_step" in complete else ("epoch20", run_dir / "checkpoints" / "epoch_0020.pt", 12500)]
        # best
        ckpts_coll.append(("best", run_dir / "best.pt", int(best_meta["best_step"])))
        collective = {}
        for label, path, step in ckpts_coll:
            model, payload, cfg, alpha, beta = load_run_model(path, device)
            print(f"[eval] {run_id} collective {label} step={step} start", flush=True)
            cm = evaluate_collective(model, val_graphs, args.batch_size, device)
            cm.update({"run_id": run_id, "variant": meta["variant"],
                       "seed_name": meta["seed_name"], "seed": meta["seed"],
                       "label": label, "checkpoint_step": step, "checkpoint_path": str(path)})
            collective[label] = cm
            print(f"[eval] {run_id} collective {label} relS={cm['collective_scalar_relative_residual_RMS']:.6e} "
                  f"relV={cm['collective_vector_relative_residual_RMS']:.6e} "
                  f"dpos={cm['delta_position_RMSE_with_minus_without_collective_A']:.3e}", flush=True)
            del model, payload
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        R13.write_json(WORK / f"{run_id}__collective.json", collective)

    # Also include compact collective values in each best summary for aggregator convenience.
    done = {
        "run_id": run_id, "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "eval_seconds": time.time() - t0, "n_summaries": len(summaries),
        "checkpoints": [f"{w}@{s}" for w, _, s in ckpts],
        "collective_available": collective is not None,
    }
    R13.write_json(done_path, done)
    print(f"[eval] DONE {run_id} total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
