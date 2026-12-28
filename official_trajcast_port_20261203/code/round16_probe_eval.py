"""Fixed TRAIN/VAL probe diagnostics for Round-16B checkpoints (pre/post).

Evaluates any list of checkpoints with identical diagnostics:
  - time-reversal cycle consistency error for K=1/2/4/8 (pos/vel RMSE + loss)
  - single-step position/velocity RMSE (overall and H/O split)
  - O-H bond-length and H-O-H bond-angle endpoint RMSE (pred vs true endpoint)
  - translation/rotation/internal/total kinetic-energy endpoint errors
Uses only fixed probe graphs (first 8 TRAIN + first 8 VAL from
results/phase_space_diagnostics/probe_graphs.pt); no TEST, no optimizer.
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
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import phase_space_diagnostics as PSD
import train_relational as TR
from physics.water_motion import motion_partition


def load_model_for_eval(payload):
    cfg = payload["config"]
    m = PSD.RelationalTransition(cfg["model"], rms_targets=tuple(cfg["normalization"]["rms_targets"]))
    m.load_state_dict(payload["model"], strict=True)
    m.eval()
    return m, cfg


def _mic(dr, cell):
    inv = np.linalg.inv(cell)
    frac = dr @ inv
    frac -= np.rint(frac)
    return frac @ cell


def geometry_errors(graphs, pred_q_list, pred_v_list, device="cpu"):
    bond_errs, angle_errs = [], []
    bond_ref_all, angle_ref_all = [], []
    pos_sq = vel_sq = 0.0
    hq_sq = vq_sq = oq_sq = ov_sq = 0.0
    hc = oc = 0
    n_comp = 0
    for g, qp, vp in zip(graphs, pred_q_list, pred_v_list):
        qp = np.asarray(qp, dtype=np.float64)
        q0 = g.pos.detach().cpu().numpy().astype(np.float64)
        dq_ref = g.displacements.detach().cpu().numpy().astype(np.float64)
        qr = q0 + dq_ref
        z = g.atomic_numbers.detach().cpu().numpy().reshape(-1)
        H = z == 1
        O = z == 8
        dq = (torch.tensor(qp, dtype=torch.float32) - g.pos).detach().numpy()
        eq = qp - qr
        ev = np.asarray(vp, dtype=np.float64) - g.update_velocities.detach().cpu().numpy().astype(np.float64)
        pos_sq += float((eq ** 2).sum()); vel_sq += float((ev ** 2).sum()); n_comp += eq.size
        hq_sq += float((eq[H] ** 2).sum()); vq_sq += float((ev[H] ** 2).sum()); hc += int(H.sum())
        oq_sq += float((eq[O] ** 2).sum()); ov_sq += float((ev[O] ** 2).sum()); oc += int(O.sum())
        cell = g.cell.reshape(3, 3).detach().cpu().numpy().astype(np.float64)
        if len(z) >= 3 and z[0] == 8 and z[1] == 1 and z[2] == 1:
            def geom(q):
                # O,H,H ordering (verified for official water cache)
                o = q[0::3]; h1 = q[1::3]; h2 = q[2::3]
                r1 = _mic(h1 - o, cell); r2 = _mic(h2 - o, cell)
                b1 = np.linalg.norm(r1, axis=1); b2 = np.linalg.norm(r2, axis=1)
                cos = np.sum(r1 * r2, axis=1) / np.maximum(b1 * b2, 1e-12)
                ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
                return np.concatenate([b1, b2]), ang
            bp, ap = geom(qp); br, ar = geom(qr)
            bond_errs.append(bp - br); angle_errs.append(ap - ar)
            bond_ref_all.append(br); angle_ref_all.append(ar)
    n_vcomp = n_comp
    out = {
        "position_RMSE_A": math.sqrt(pos_sq / max(n_comp, 1)),
        "velocity_RMSE_A_fs": math.sqrt(vel_sq / max(n_comp, 1)),
        "H_position_RMSE_A": math.sqrt(hq_sq / max(hc * 3, 1)),
        "H_velocity_RMSE_A_fs": math.sqrt(vq_sq / max(hc * 3, 1)),
        "O_position_RMSE_A": math.sqrt(oq_sq / max(oc * 3, 1)),
        "O_velocity_RMSE_A_fs": math.sqrt(ov_sq / max(oc * 3, 1)),
    }
    if bond_errs:
        be = np.concatenate([x.reshape(-1) for x in bond_errs])
        ae = np.concatenate([x.reshape(-1) for x in angle_errs])
        out.update({
            "OH_bond_length_RMSE_A": float(np.sqrt(np.mean(be ** 2))),
            "OH_bond_length_MAE_A": float(np.mean(np.abs(be))),
            "HOH_angle_RMSE_deg": float(np.sqrt(np.mean(ae ** 2))),
            "HOH_angle_MAE_deg": float(np.mean(np.abs(ae))),
            "OH_bond_ref_mean_A": float(np.mean(np.concatenate([x.reshape(-1) for x in bond_ref_all]))),
            "HOH_angle_ref_mean_deg": float(np.mean(np.concatenate([x.reshape(-1) for x in angle_ref_all]))),
        })
    return out


def kinetic_mode_errors(model, graphs, device="cpu"):
    acc = {k: [] for k in ("translation_eV", "rotation_eV", "internal_eV", "total_KE_eV")}
    err = {k: [] for k in ("translation_eV", "rotation_eV", "internal_eV", "total_KE_eV")}
    with torch.no_grad():
        for g in graphs:
            b = Batch.from_data_list([g]).to(device)
            out = model(b)
            N = g.pos.shape[0]
            z = np.where(np.arange(N) % 3 == 0, 8, 1)
            masses = np.where(z == 1, 1.008, 15.999)
            mol = np.repeat(np.arange(N // 3), 3)
            cell = g.cell.detach().cpu().numpy().reshape(3, 3)
            q_pred = (b.pos + out["displacements"]).detach().cpu().numpy().astype(np.float64)
            v_pred = out["velocities"].detach().cpu().numpy().astype(np.float64)
            q_ref = (b.pos + b.displacements).detach().cpu().numpy().astype(np.float64)
            v_ref = b.update_velocities.detach().cpu().numpy().astype(np.float64)
            mp = motion_partition(q_pred, v_pred, cell, z, masses.astype(np.float64), mol)
            mr = motion_partition(q_ref, v_ref, cell, z, masses.astype(np.float64), mol)
            for k in acc:
                acc[k].append(float(np.mean(mp[k]) - np.mean(mr[k])))
                err[k].append(float(np.mean(np.abs(np.asarray(mp[k]) - np.asarray(mr[k])))))
    return {
        "mode_bias_mean_eV": {k: float(np.mean(v)) for k, v in acc.items()},
        "mode_abs_error_mean_eV": {k: float(np.mean(v)) for k, v in err.items()},
    }


@torch.no_grad()
def cycle_metrics(model, graphs, mass_scales, cutoff, k_steps=(1, 2, 4, 8), device="cpu"):
    from round16_trev_train import differentiable_trev_cycle_loss
    out = {}
    for k in k_steps:
        vals = []
        for sub in (graphs[:8], graphs[8:16]):
            if not sub:
                continue
            b = Batch.from_data_list(sub).to(device)
            loss, met = differentiable_trev_cycle_loss(
                model, b, k_steps=k, mass_scales=mass_scales, cutoff=cutoff,
                use_checkpointing=False)
            vals.append({"loss": float(loss.detach()), **met})
        out[f"K{k}"] = {
            "loss_mean": float(np.mean([v["loss"] for v in vals])),
            "rev_pos_rmse_A_mean": float(np.mean([v["rev_pos_rmse_A"] for v in vals])),
            "rev_vel_rmse_A_fs_mean": float(np.mean([v["rev_vel_rmse_A_fs"] for v in vals])),
            "n_batches": len(vals),
        }
    return out


@torch.no_grad()
def single_step_metrics(model, graphs, device="cpu"):
    pred_q, pred_v = [], []
    for start in range(0, len(graphs), 8):
        b = Batch.from_data_list(graphs[start:start + 8]).to(device)
        o = model(b)
        dq = o["displacements"].detach().cpu()
        vn = o["velocities"].detach().cpu()
        off = 0
        for g in graphs[start:start + 8]:
            n = g.pos.shape[0]
            pred_q.append((g.pos + dq[off:off + n]).numpy())
            pred_v.append(vn[off:off + n].numpy())
            off += n
    geo = geometry_errors(graphs, pred_q, pred_v, device=device)
    kin = kinetic_mode_errors(model, graphs, device=device)
    return {**geo, **kin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True,
                    help="label=path tuples")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    device = torch.device(args.device)
    train_g, val_g = PSD.load_probe_graphs()
    probe = train_g[:8] + val_g[:8]
    rows = []
    for spec in args.checkpoints:
        label, path = spec.split("=", 1)
        path = Path(path)
        if not path.is_file():
            print(json.dumps({"event": "missing_checkpoint", "label": label, "path": str(path)}), flush=True)
            continue
        t0 = time.time()
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model, cfg = load_model_for_eval(payload)
        model.to(device)
        mass_scales = tuple(cfg["normalization"]["mass_weighted"]["rms_targets"])
        cutoff = float(cfg["model"]["cutoff_angstrom"])
        rec = {
            "label": label,
            "checkpoint": str(path),
            "checkpoint_sha256": R.sha256_file(path),
            "n_probe_frames": len(probe),
            "probe_train_frames": 8, "probe_val_frames": 8,
            "test_split_used": False,
            "single_step": single_step_metrics(model, probe, device=device),
            "time_reversal": cycle_metrics(model, probe, mass_scales, cutoff, device=device),
            "elapsed_s": time.time() - t0,
        }
        rows.append(rec)
        print(json.dumps({"event": "probe_done", "label": label, "elapsed_s": rec["elapsed_s"],
                          "pos_rmse": rec["single_step"]["position_RMSE_A"],
                          "K1_rev_pos": rec["time_reversal"]["K1"]["rev_pos_rmse_A_mean"],
                          "K4_rev_pos": rec["time_reversal"]["K4"]["rev_pos_rmse_A_mean"]}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"probe_protocol": "fixed first 8 TRAIN + first 8 VAL graphs from results/phase_space_diagnostics/probe_graphs.pt",
                                    "training_updates": 0, "test_split_used": False, "records": rows},
                                   indent=2, default=str) + "\n")
    if rows:
        keys = ["label", "checkpoint", "checkpoint_sha256", "n_probe_frames"]
        flat = []
        for r in rows:
            fr = {k: r[k] for k in keys}
            for k, v in r["single_step"].items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        fr[f"single_step_{k}_{kk}"] = vv
                else:
                    fr[f"single_step_{k}"] = v
            for kk, v in r["time_reversal"].items():
                for m in ("loss_mean", "rev_pos_rmse_A_mean", "rev_vel_rmse_A_fs_mean"):
                    fr[f"trev_{kk}_{m}"] = v[m]
            flat.append(fr)
        allk = []
        for fr in flat:
            for k in fr:
                if k not in allk:
                    allk.append(k)
        with open(args.out.with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=allk); w.writeheader(); w.writerows(flat)
    print(json.dumps({"event": "probe_eval_done", "n": len(rows), "out": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
