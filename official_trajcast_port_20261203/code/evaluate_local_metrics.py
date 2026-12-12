"""Endpoint, per-element and local relative-motion metrics on Water VAL."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

from relational_transition import RelationalTransition  # noqa: E402
from relative_motion import local_edge_index  # noqa: E402
from train_relational import read_graphs  # noqa: E402
from physics.water_motion import molecular_geometry  # noqa: E402


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)), "max": float(values.max())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", default="val", choices=["val", "train"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    payload = _ORIGINAL_LOAD(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model = model.to(args.device).eval()
    graphs = read_graphs(ROOT.parent / "cache_6p0", args.split, cfg)
    if args.limit:
        graphs = graphs[:args.limit]
    loader = DataLoader(graphs, batch_size=8, shuffle=False, num_workers=0)
    rms = json.loads((ROOT.parent / "results/relative_motion_rms.json").read_text())

    pos_sq, vel_sq = [], []
    by_element = {"H": [[], []], "O": [[], []]}
    rel_q, rel_v = [], []
    bond_err, angle_err = [], []
    n_edges = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(args.device)
            out = model(batch)
            dq = out["displacements"] - batch.displacements
            dv = out["velocities"] - batch.update_velocities
            pos_sq.append(dq.square().sum(-1).cpu())
            vel_sq.append(dv.square().sum(-1).cpu())
            z = batch.atomic_numbers.reshape(-1).cpu().numpy()
            for name, number in [("H", 1), ("O", 8)]:
                mask = torch.tensor(z == number)
                by_element[name][0].append(dq[mask].square().sum(-1).cpu())
                by_element[name][1].append(dv[mask].square().sum(-1).cpu())

            edges = local_edge_index(batch.pos, batch.atomic_numbers.reshape(-1),
                                     batch.cell, batch.batch, 8, 1, 1.35)
            i, j = edges
            n_edges += int(edges.shape[1])
            pred_q = out["displacements"][i] - out["displacements"][j]
            true_q = batch.displacements[i] - batch.displacements[j]
            pred_v = out["velocities"][i] - out["velocities"][j]
            true_v = batch.update_velocities[i] - batch.update_velocities[j]
            rel_q.append(torch.linalg.norm(pred_q - true_q, dim=-1).cpu().numpy())
            rel_v.append(torch.linalg.norm(pred_v - true_v, dim=-1).cpu().numpy())

            # Per-graph bond/angle errors from predicted and true endpoint
            # geometries (PBC-consistent molecular_geometry).
            pred_pos = (batch.pos + out["displacements"]).cpu().numpy()
            true_pos = (batch.pos + batch.displacements).cpu().numpy()
            cell = batch.cell.cpu().numpy()
            numbers = batch.atomic_numbers.reshape(-1).cpu().numpy()
            batch_id = batch.batch.cpu().numpy()
            mol = np.repeat(np.arange(64), 3)
            for g in range(int(batch_id.max()) + 1):
                idx = np.where(batch_id == g)[0]
                if len(idx) != 192:
                    continue
                c = cell[g] if cell.ndim == 3 else cell[g * 3:(g + 1) * 3]
                _, _, p_len, p_ang = molecular_geometry(
                    pred_pos[idx][None], c, numbers[idx], mol)
                _, _, t_len, t_ang = molecular_geometry(
                    true_pos[idx][None], c, numbers[idx], mol)
                bond_err.append(np.abs(p_len - t_len).reshape(-1))
                angle_err.append(np.abs(p_ang - t_ang).reshape(-1))

    pos_sq = torch.cat(pos_sq).numpy()
    vel_sq = torch.cat(vel_sq).numpy()
    rel_q = np.concatenate(rel_q)
    rel_v = np.concatenate(rel_v)
    bond_err = np.concatenate(bond_err)
    angle_err = np.concatenate(angle_err)

    result = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "samples": len(graphs),
        "position_RMSE_A": float(np.sqrt(pos_sq.mean())),
        "velocity_RMSE_A_per_fs": float(np.sqrt(vel_sq.mean())),
        "per_element": {},
        "local_relative": {
            "edges": n_edges,
            "dq_error_A": stats(rel_q),
            "dv_error_A_per_fs": stats(rel_v),
            "normalized_dq_error": stats(rel_q / rms["rms_position_A"]),
            "normalized_dv_error": stats(rel_v / rms["rms_velocity_A_per_fs"]),
        },
        "local_geometry": {
            "bond_length_MAE_A": float(bond_err.mean()),
            "bond_length_error_A": stats(bond_err),
            "angle_MAE_deg": float(angle_err.mean()),
            "angle_error_deg": stats(angle_err),
        },
    }
    for name in ["H", "O"]:
        result["per_element"][name] = {
            "position_RMSE_A": float(torch.cat(by_element[name][0]).mean().sqrt()),
            "velocity_RMSE_A_per_fs": float(torch.cat(by_element[name][1]).mean().sqrt()),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
