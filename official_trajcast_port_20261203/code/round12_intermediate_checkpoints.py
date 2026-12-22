"""Round-12 Task F1/F4: intermediate checkpoint diagnostics (zero training).

Evaluates actual saved base/B intermediate checkpoints (epochs 20/40/60/80 and
selected best) for the three training seeds on a fixed 128-frame VAL subset,
plus extracts recorded full-VAL training histories.  Checkpoint stages are NOT
independent training replicates.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_common as C

ROOT = C.ROOT
OUT = ROOT / "results/round12/seed_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)
VAL_N = 128


def ke_modes_frame(q, v, masses, cell):
    dt = C.decompose_velocity_fixed_geometry(q, v, masses, cell)
    mass = dt["mass"]
    trans = 0.5 * C.KINETIC_TO_EV * mass * np.sum(dt["vcom"] ** 2, axis=1)
    L = np.einsum("mab,mb->ma", dt["inertia"], dt["omega"])
    rot = 0.5 * C.KINETIC_TO_EV * np.einsum("ma,ma->m", dt["omega"], L)
    total = 0.5 * C.KINETIC_TO_EV * np.einsum("mi,mia->m", masses.reshape(-1, 3), dt["vm"] ** 2)
    internal = total - trans - rot
    return float(trans.sum()), float(rot.sum()), float(internal.sum()), float(total.sum()), dt


def eval_checkpoint(model, graphs_d, batch_size, device, has_collective):
    loader = DataLoader([C.cast_graph(g.clone(), torch.float32) for g in graphs_d],
                        batch_size=batch_size, shuffle=False)
    sums = {k: 0.0 for k in ["n", "dq2", "dv2", "dpq2", "dpv2", "ndq2", "ndv2", "npdq2", "npdv2",
                             "vel_trans2", "vel_rot2", "vel_int2", "ke_t_err", "ke_r_err", "ke_i_err",
                             "ke_tot_err", "ke_t_abs", "ke_r_abs", "ke_i_abs", "col_rel_s", "col_rel_v",
                             "cos_corr_p_num", "cos_corr_p_den", "corr_p2", "tm_p2"]}
    n = 0
    rms0, rms1 = model.rms_targets[0].item(), model.rms_targets[1].item()
    col_caps = []
    hooks = []
    if has_collective:
        def hook(mod, inp, out):
            s_in, v_in = inp[0], inp[1]
            ds, dv = out
            col_caps.append((float(torch.sqrt(torch.mean(s_in.float() ** 2)).detach().cpu()),
                             float(torch.sqrt(torch.mean(v_in.float() ** 2)).detach().cpu()),
                             float(torch.sqrt(torch.mean(ds.float() ** 2)).detach().cpu()),
                             float(torch.sqrt(torch.mean(dv.float() ** 2)).detach().cpu())))
        hooks.append(model.collective.register_forward_hook(hook))
    try:
        with torch.no_grad():
            for bi, batch in enumerate(loader):
                start = bi * batch_size
                ng = batch.num_graphs
                refs_q = [graphs_d[start + j].pos.numpy() for j in range(ng)]
                refs_v = [graphs_d[start + j].velocities.numpy() for j in range(ng)]
                refs_dq = [graphs_d[start + j].displacements.numpy() for j in range(ng)]
                refs_vn = [graphs_d[start + j].update_velocities.numpy() for j in range(ng)]
                b = C.cast_batch(batch.to(device), torch.float32)
                out = model(b)
                dq = out["displacements"].detach().cpu().numpy()
                vn = out["velocities"].detach().cpu().numpy()
                dqp = out["proposal_displacements"].detach().cpu().numpy()
                vnp = out["proposal_velocities"].detach().cpu().numpy()
                ptr = batch.ptr.cpu().numpy() if hasattr(batch, "ptr") and batch.ptr is not None else np.arange(0, (ng + 1) * 192, 192)
                for j in range(ng):
                    a, e = ptr[j], ptr[j + 1]
                    qj = refs_q[j]; vj = refs_v[j]
                    dq_ref = refs_dq[j]; vn_ref = refs_vn[j]
                    dqj = dq[a:e]; vnj = vn[a:e]; dqpj = dqp[a:e]; vnpj = vnp[a:e]
                    mass = np.where(np.arange(192) % 3 == 0, 15.999, 1.008)
                    cell = np.array([[12.4172, 0, 0], [0, 12.4172, 0], [0, 0, 12.4172]])
                    dt_ref = C.decompose_velocity_fixed_geometry(qj, vn_ref, mass, cell)
                    dt_pred = C.decompose_velocity_fixed_geometry(qj, vnj, mass, cell)
                    t_ref, r_ref, i_ref, tot_ref, _ = ke_modes_frame(qj, vn_ref, mass, cell)
                    t_pred, r_pred, i_pred, tot_pred, _ = ke_modes_frame(qj, vnj, mass, cell)
                    edq = dqj - dq_ref; edv = vnj - vn_ref
                    epq = dqpj - dq_ref; epv = vnpj - vn_ref
                    sums["n"] += edq.size
                    sums["dq2"] += float(np.sum(edq ** 2)); sums["dv2"] += float(np.sum(edv ** 2))
                    sums["dpq2"] += float(np.sum(epq ** 2)); sums["dpv2"] += float(np.sum(epv ** 2))
                    sums["ndq2"] += float(np.sum((edq / rms0) ** 2)); sums["ndv2"] += float(np.sum((edv / rms1) ** 2))
                    sums["npdq2"] += float(np.sum((epq / rms0) ** 2)); sums["npdv2"] += float(np.sum((epv / rms1) ** 2))
                    vti = (dt_pred["translation_atom"] - dt_ref["translation_atom"]).reshape(64, 3, 3)
                    vri = (dt_pred["rotation_atom"] - dt_ref["rotation_atom"]).reshape(64, 3, 3)
                    vii = (dt_pred["internal_atom"] - dt_ref["internal_atom"]).reshape(64, 3, 3)
                    sums["vel_trans2"] += float(np.sum(vti ** 2)); sums["vel_rot2"] += float(np.sum(vri ** 2)); sums["vel_int2"] += float(np.sum(vii ** 2))
                    sums["ke_t_err"] += t_pred - t_ref; sums["ke_r_err"] += r_pred - r_ref
                    sums["ke_i_err"] += i_pred - i_ref; sums["ke_tot_err"] += tot_pred - tot_ref
                    sums["ke_t_abs"] += abs(t_pred - t_ref); sums["ke_r_abs"] += abs(r_pred - r_ref); sums["ke_i_abs"] += abs(i_pred - i_ref)
                    n += 1
                    # correction cos with target - proposal (all atoms)
                    cp = dqj - dqpj; tp = dq_ref - dqpj
                    sums["cos_corr_p_num"] += float(np.sum(cp * tp))
                    sums["cos_corr_p_den"] += float(np.sqrt(np.sum(cp ** 2) * np.sum(tp ** 2)))
                    sums["corr_p2"] += float(np.sum(cp ** 2)); sums["tm_p2"] += float(np.sum(tp ** 2))
    finally:
        for h in hooks:
            h.remove()
    nval = sums["n"]; frames = sums["corr_p2"]  # placeholder
    out = {
        "fixed_val_frames": int(n),
        "position_RMSE_A": math.sqrt(sums["dq2"] / nval),
        "velocity_RMSE_A_fs": math.sqrt(sums["dv2"] / nval),
        "proposal_position_RMSE_A": math.sqrt(sums["dpq2"] / nval),
        "proposal_velocity_RMSE_A_fs": math.sqrt(sums["dpv2"] / nval),
        "normalized_final_loss": 0.5 * ((sums["ndq2"] + sums["ndv2"]) / nval),
        "normalized_proposal_loss": 0.5 * ((sums["npdq2"] + sums["npdv2"]) / nval),
        "refinement_pos_gain_fraction": 1 - math.sqrt(sums["dq2"] / max(sums["dpq2"], 1e-30)),
        "refinement_vel_gain_fraction": 1 - math.sqrt(sums["dv2"] / max(sums["dpv2"], 1e-30)),
        "velocity_mode_RMSE_translation_A_fs": math.sqrt(sums["vel_trans2"] / nval),
        "velocity_mode_RMSE_rotation_A_fs": math.sqrt(sums["vel_rot2"] / nval),
        "velocity_mode_RMSE_internal_A_fs": math.sqrt(sums["vel_int2"] / nval),
        "KE_bias_translation_eV": sums["ke_t_err"] / max(n, 1),
        "KE_bias_rotation_eV": sums["ke_r_err"] / max(n, 1),
        "KE_bias_internal_eV": sums["ke_i_err"] / max(n, 1),
        "KE_bias_total_eV": sums["ke_tot_err"] / max(n, 1),
        "KE_MAE_translation_eV": sums["ke_t_abs"] / max(n, 1),
        "KE_MAE_rotation_eV": sums["ke_r_abs"] / max(n, 1),
        "KE_MAE_internal_eV": sums["ke_i_abs"] / max(n, 1),
        "cos_correction_target_minus_proposal_pos": sums["cos_corr_p_num"] / max(sums["cos_corr_p_den"], 1e-30),
    }
    if col_caps:
        arr = np.array(col_caps)
        out["collective_rel_scalar_residual"] = float(np.mean(arr[:, 2] / np.maximum(arr[:, 0], 1e-30)))
        out["collective_rel_vector_residual"] = float(np.mean(arr[:, 3] / np.maximum(arr[:, 1], 1e-30)))
    else:
        out["collective_rel_scalar_residual"] = None
        out["collective_rel_vector_residual"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--val-n", type=int, default=VAL_N)
    args = ap.parse_args()
    C.initialize_standard_flags()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ds = C.load_validation_graphs("val", torch.float64)
    graphs_d = [ds[i].clone() for i in range(args.val_n)]
    # training history curves
    hist_rows = []
    run_map = {
        ("seed1_20261204", "base"): ROOT / "runs/dsrt_official_water_5fs_6A_mass",
        ("seed1_20261204", "A"): ROOT / "runs/dsrt_c_v2_water_A_50k",
        ("seed1_20261204", "B"): ROOT / "runs/dsrt_c_v2_water_B_50k",
        ("seed1_20261204", "C"): ROOT / "runs/dsrt_c_v2_water_C_50k",
        ("seed2_20261214", "base"): ROOT / "runs/dsrt_independent_water_v1_seed20261214",
        ("seed2_20261214", "A"): ROOT / "runs/dsrt_independent_water_A_50k",
        ("seed2_20261214", "B"): ROOT / "runs/dsrt_independent_water_B_50k",
        ("seed2_20261214", "C"): ROOT / "runs/dsrt_independent_water_C_50k",
        ("seed3_20261218", "base"): ROOT / "runs/dsrt_round11_water_v1_seed20261218",
        ("seed3_20261218", "A"): ROOT / "runs/round11_water_A_seed20261218_50k",
        ("seed3_20261218", "B"): ROOT / "runs/round11_water_B_seed20261218_50k",
        ("seed3_20261218", "C"): ROOT / "runs/round11_water_C_seed20261218_50k",
    }
    for (seed, model_name), run_dir in run_map.items():
        hist = run_dir / "history.jsonl"
        if not hist.exists():
            continue
        for line in hist.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            v = rec.get("validation", {}) or {}
            hist_rows.append({
                "seed": seed, "model": model_name, "epoch": rec["epoch"],
                "optimizer_steps": rec.get("optimizer_steps"),
                "validation_selection_loss": v.get("selection_loss"),
                "validation_position_RMSE_A": v.get("position_RMSE_A"),
                "validation_velocity_RMSE_A_fs": v.get("velocity_RMSE_A_fs"),
                "validation_proposal_loss": v.get("proposal_loss"),
                "train_total_loss": rec.get("train_total_loss"),
                "train_seconds": rec.get("train_seconds"), "lr": rec.get("lr"),
                "improved": rec.get("improved"),
            })
    with open(OUT / "training_history_curves.csv", "w", newline="") as f:
        fields = ["seed", "model", "epoch", "optimizer_steps", "validation_selection_loss",
                  "validation_position_RMSE_A", "validation_velocity_RMSE_A_fs",
                  "validation_proposal_loss", "train_total_loss", "train_seconds", "lr", "improved"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(hist_rows)
    # intermediate checkpoint stages
    specs = []
    for seed in ["seed1_20261204", "seed2_20261214", "seed3_20261218"]:
        for model_name in ["base", "B"]:
            run_dir = run_map[(seed, model_name)]
            best_path = run_dir / "best.pt"
            # best metadata
            bp = C.safe_load(str(best_path), map_location="cpu", weights_only=False)
            specs.append(dict(seed=seed, model=model_name, stage="best", path=best_path,
                              epoch=int(bp["epoch"]) + 1, optimizer_steps=int(bp.get("optimizer_steps", -1)),
                              is_selected_best=True))
            for ep in [20, 40, 60, 80]:
                p = run_dir / "checkpoints" / f"epoch_{ep:04d}.pt"
                if p.exists():
                    pp = C.safe_load(str(p), map_location="cpu", weights_only=False)
                    specs.append(dict(seed=seed, model=model_name, stage=f"epoch_{ep:03d}", path=p,
                                      epoch=int(pp["epoch"]) + 1, optimizer_steps=int(pp.get("optimizer_steps", -1)),
                                      is_selected_best=False))
    # map history recorded values by (seed, model, epoch)
    hist_by = {(r["seed"], r["model"], int(r["epoch"])): r for r in hist_rows}
    rows = []
    for sp in specs:
        print(f"[intermediate] {sp['seed']} {sp['model']} {sp['stage']} ep={sp['epoch']} steps={sp['optimizer_steps']}", flush=True)
        model, payload, cfg = C.load_dsrt_model(sp["path"], device=device, dtype="fp32")
        has_col = model.collective is not None
        met = eval_checkpoint(model, graphs_d, args.batch_size, device, has_col)
        hr = hist_by.get((sp["seed"], sp["model"], sp["epoch"]), {})
        row = {
            "seed": sp["seed"], "model": sp["model"], "stage": sp["stage"],
            "path": str(sp["path"]), "sha256": C.sha256_file(sp["path"]),
            "epoch": sp["epoch"], "optimizer_steps": sp["optimizer_steps"],
            "is_selected_best": sp["is_selected_best"],
            "recorded_val_selection_loss": hr.get("validation_selection_loss"),
            "recorded_val_position_RMSE_A": hr.get("validation_position_RMSE_A"),
            "recorded_val_velocity_RMSE_A_fs": hr.get("validation_velocity_RMSE_A_fs"),
            "collective_context": cfg["model"].get("collective_context", "off"),
            **met,
        }
        rows.append(row)
        del model, payload
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(OUT / "intermediate_checkpoint_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    C.write_json(OUT / "intermediate_checkpoint_metrics.json", rows)
    print("INTERMEDIATE DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
