"""Round 10 task 3: VAL single-step diagnostics across training stages.

Uses official VAL cache (never TEST) for original vs independent Water B
checkpoints.  Computes endpoint/per-species errors, molecular translation /
rotation / internal velocity decomposition, predicted kinetic partition bias,
proposal/refinement gains, and spectral residual strength.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(ROOT / "code"))

from relational_transition import RelationalTransition  # noqa: E402
from motion_loss import decompose_batch  # noqa: E402
from train_relational import read_graphs  # noqa: E402

KINETIC_TO_EV = 103.6427
MASS_RMS_POS = 0.07221529632806778
MASS_RMS_VEL = 0.015784917399287224

STAGES = [
    ("epoch_0020", "checkpoints/epoch_0020.pt", 20, 12500),
    ("epoch_0040", "checkpoints/epoch_0040.pt", 40, 25000),
    ("epoch_0060", "checkpoints/epoch_0060.pt", 60, 37500),
    ("best", "best.pt", None, None),
    ("last", "last.pt", 80, 50000),
]
RUNS = {
    "original": "runs/dsrt_c_v2_water_B_50k",
    "independent": "runs/dsrt_independent_water_B_50k",
}


def load_model(path, device):
    payload = _ORIGINAL_LOAD(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).float().eval(), cfg


def add_mol_ids(graphs):
    for g in graphs:
        if not hasattr(g, "molecule_ids") or g.molecule_ids is None:
            n = g.pos.shape[0]
            g.molecule_ids = torch.repeat_interleave(
                torch.arange(n // 3, dtype=torch.long), 3)


def ke_per_graph(parts, masses, batch):
    out = {}
    for key in ("translation", "rotation", "internal", "total"):
        v = parts[key]
        e_atom = (0.5 * KINETIC_TO_EV *
                  masses.to(device=v.device, dtype=torch.float64) *
                  v.double().square().sum(-1))
        n_graph = int(batch.max()) + 1
        e = torch.zeros(n_graph, device=v.device, dtype=torch.float64)
        e.index_add_(0, batch, e_atom)
        out[key] = e.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["original", "independent"], required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device(args.device)
    run_dir = ROOT / RUNS[args.run]
    graphs = read_graphs(ROOT / "cache_6p0", "val",
                         json.load(open(run_dir / "config.json")))
    if args.limit:
        graphs = graphs[:args.limit]
    add_mol_ids(graphs)
    print("graphs", len(graphs), flush=True)
    results = {}
    for label, rel, epoch_hint, steps_hint in STAGES:
        ckpt = run_dir / rel
        if not ckpt.exists():
            print("missing", ckpt, flush=True)
            continue
        t0 = time.time()
        model, cfg = load_model(ckpt, device)
        rms = [float(x) for x in cfg["normalization"]["rms_targets"]]
        loader = DataLoader(graphs, batch_size=8, shuffle=False, num_workers=0)
        sums = {k: 0.0 for k in [
            "n_atoms", "n_graphs", "d_sq", "v_sq", "dm_sq", "vm_sq",
            "H_d_sq", "H_v_sq", "O_d_sq", "O_v_sq",
            "prop_d_sq", "prop_v_sq", "corr_d_sq", "corr_v_sq",
            "mode_tr_sq", "mode_rot_sq", "mode_int_sq",
            "mode_tr_mass_sq", "mode_rot_mass_sq", "mode_int_mass_sq",
        ]}
        mode_pred = {k: [] for k in ("translation", "rotation", "internal", "total")}
        mode_ref = {k: [] for k in ("translation", "rotation", "internal", "total")}
        corr_norm_d = []
        corr_norm_v = []
        prop_norm_d = []
        prop_norm_v = []
        coll_stats = []
        coll = getattr(model, "collective", None)
        hook = None
        if coll is not None:
            def _hook(mod, inp, out):
                ds, dv = out
                s, v = inp[0], inp[1]
                coll_stats.append([
                    float(ds.double().square().mean().sqrt()),
                    float(dv.double().square().mean().sqrt()),
                    float(ds.double().square().mean().sqrt() /
                          max(float(s.double().square().mean().sqrt()), 1e-12)),
                    float(dv.double().square().mean().sqrt() /
                          max(float(v.double().square().mean().sqrt()), 1e-12)),
                ])
            hook = coll.register_forward_hook(_hook)
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                out = model(batch)
                ref_d = batch.displacements
                ref_v = batch.update_velocities
                pred_d = out["displacements"]
                pred_v = out["velocities"]
                prop_d = out["proposal_displacements"]
                prop_v = out["proposal_velocities"]
                corr_d = out["correction_displacements"]
                corr_v = out["correction_velocities"]
                masses = batch.atomic_masses.reshape(-1).to(torch.float64)
                species = batch.atomic_numbers.reshape(-1)
                de = pred_d - ref_d
                ve = pred_v - ref_v
                pde = prop_d - ref_d
                pve = prop_v - ref_v
                na = de.numel()
                ng = int(batch.num_graphs)
                sums["n_atoms"] += na
                sums["n_graphs"] += ng
                sums["d_sq"] += float(de.double().square().sum())
                sums["v_sq"] += float(ve.double().square().sum())
                sums["dm_sq"] += float((masses.sqrt()[:, None] * de.double()).square().sum())
                sums["vm_sq"] += float((masses.sqrt()[:, None] * ve.double()).square().sum())
                for name, z in (("H", 1), ("O", 8)):
                    m = species == z
                    sums[f"{name}_d_sq"] += float(de[m].double().square().sum())
                    sums[f"{name}_v_sq"] += float(ve[m].double().square().sum())
                sums["prop_d_sq"] += float(pde.double().square().sum())
                sums["prop_v_sq"] += float(pve.double().square().sum())
                sums["corr_d_sq"] += float(corr_d.double().square().sum())
                sums["corr_v_sq"] += float(corr_v.double().square().sum())
                corr_norm_d.append(float(corr_d.double().square().mean().sqrt()))
                corr_norm_v.append(float(corr_v.double().square().mean().sqrt()))
                prop_norm_d.append(float(prop_d.double().square().mean().sqrt()))
                prop_norm_v.append(float(prop_v.double().square().mean().sqrt()))
                pred_pos = batch.pos + pred_d
                ref_pos = batch.pos + ref_d
                mass = batch.atomic_masses.reshape(-1).to(torch.float32)
                cell = batch.cell
                mol = batch.molecule_ids
                pred_parts = decompose_batch(
                    pred_pos, pred_v, mass, mol, cell, batch.batch)
                ref_parts = decompose_batch(
                    ref_pos, ref_v, mass, mol, cell, batch.batch)
                for key, skey in (("translation", "mode_tr_sq"),
                                  ("rotation", "mode_rot_sq"),
                                  ("internal", "mode_int_sq")):
                    err = pred_parts[key] - ref_parts[key]
                    sums[skey] += float(err.double().square().sum())
                    sums[skey.replace("_sq", "_mass_sq")] += float(
                        (masses.sqrt()[:, None] * err.double()).square().sum())
                kp = ke_per_graph(pred_parts, masses, batch.batch)
                kr = ke_per_graph(ref_parts, masses, batch.batch)
                for key in mode_pred:
                    mode_pred[key].append(kp[key])
                    mode_ref[key].append(kr[key])
        if hook is not None:
            hook.remove()
        na = sums["n_atoms"]
        n_mode_elems = sums["n_graphs"] * 64 * 3  # 64 molecules * 3 atoms? revised below
        # mode velocity errors are per atom component: 3N values per batch
        # n_atoms already = 3 * N_atoms; all modes share the same count.
        rec = {
            "run": args.run, "stage": label, "checkpoint": str(ckpt),
            "epoch": epoch_hint, "optimizer_steps_hint": steps_hint,
            "samples": sums["n_graphs"],
            "position_RMSE_A": (sums["d_sq"] / na) ** 0.5,
            "velocity_RMSE_A_fs": (sums["v_sq"] / na) ** 0.5,
            "mass_weighted_position_RMSE": (sums["dm_sq"] / na) ** 0.5,
            "mass_weighted_velocity_RMSE": (sums["vm_sq"] / na) ** 0.5,
            "normalized_position_MSE": (sums["d_sq"] / na) / rms[0] ** 2,
            "normalized_velocity_MSE": (sums["v_sq"] / na) / rms[1] ** 2,
            "selection_loss_unweighted": 0.5 * ((sums["d_sq"] / na) / rms[0] ** 2 +
                                                  (sums["v_sq"] / na) / rms[1] ** 2),
            "mass_weighted_selection_loss": 0.5 * ((sums["dm_sq"] / na) / MASS_RMS_POS ** 2 +
                                                     (sums["vm_sq"] / na) / MASS_RMS_VEL ** 2),
            "per_species": {
                name: {
                    "position_RMSE_A": (sums[f"{name}_d_sq"] /
                                        (na * (2/3 if name == "H" else 1/3))) ** 0.5,
                    "velocity_RMSE_A_fs": (sums[f"{name}_v_sq"] /
                                           (na * (2/3 if name == "H" else 1/3))) ** 0.5,
                } for name in ("H", "O")},
            "proposal": {
                "position_RMSE_A": (sums["prop_d_sq"] / na) ** 0.5,
                "velocity_RMSE_A_fs": (sums["prop_v_sq"] / na) ** 0.5,
                "rms_displacement_A": float(np.mean(prop_norm_d)),
                "rms_velocity_A_fs": float(np.mean(prop_norm_v)),
            },
            "refinement": {
                "correction_position_RMSE_A": (sums["corr_d_sq"] / na) ** 0.5,
                "correction_velocity_RMSE_A_fs": (sums["corr_v_sq"] / na) ** 0.5,
                "correction_rms_displacement_A": float(np.mean(corr_norm_d)),
                "correction_rms_velocity_A_fs": float(np.mean(corr_norm_v)),
                "position_gain_fraction": 1.0 - (sums["d_sq"] / sums["prop_d_sq"]) ** 0.5,
                "velocity_gain_fraction": 1.0 - (sums["v_sq"] / sums["prop_v_sq"]) ** 0.5,
            },
            "molecular_mode_velocity_RMSE_A_fs": {
                "translation": (sums["mode_tr_sq"] / na) ** 0.5,
                "rotation": (sums["mode_rot_sq"] / na) ** 0.5,
                "internal": (sums["mode_int_sq"] / na) ** 0.5,
            },
            "molecular_mode_mass_weighted_velocity_RMSE": {
                "translation": (sums["mode_tr_mass_sq"] / na) ** 0.5,
                "rotation": (sums["mode_rot_mass_sq"] / na) ** 0.5,
                "internal": (sums["mode_int_mass_sq"] / na) ** 0.5,
            },
            "kinetic_partition_eV": {},
            "spectral_residual": None if not coll_stats else {
                "state_scalar_RMS": float(np.mean([x[0] for x in coll_stats])),
                "state_vector_RMS": float(np.mean([x[1] for x in coll_stats])),
                "relative_scalar_residual": float(np.mean([x[2] for x in coll_stats])),
                "relative_vector_residual": float(np.mean([x[3] for x in coll_stats])),
            },
            "wall_seconds": time.time() - t0,
        }
        for key in mode_pred:
            p = np.concatenate(mode_pred[key])
            r = np.concatenate(mode_ref[key])
            rec["kinetic_partition_eV"][key] = {
                "pred_mean": float(p.mean()), "ref_mean": float(r.mean()),
                "bias_pred_minus_ref": float(p.mean() - r.mean()),
                "rmse_across_graphs": float(np.sqrt(np.mean((p - r) ** 2))),
            }
        results[label] = rec
        print(args.run, label, round(rec["position_RMSE_A"], 7),
              round(rec["velocity_RMSE_A_fs"], 7),
              rec["spectral_residual"], round(rec["wall_seconds"], 1), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
