"""Full endpoint benchmark: ordinary/mass-weighted, per-species, COM and
molecular-motion-resolved errors on the official TEST split."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis_v2 import minimum_image, molecule_com  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402
from relational_transition import RelationalTransition  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402

RMS_POS = 0.05754248797893524
RMS_VEL = 0.013043714687228203
MASS_RMS_POS = 0.07221529632806778
MASS_RMS_VEL = 0.015784917399287224


def load_official(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    config["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    model = EfficientTrajCastModel(config=config, rms_targets=payload["rms_targets"],
                                   mean_targets=[0.0, 0.0])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def load_dsrt(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = RelationalTransition(config["model"],
                                 rms_targets=config["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["official", "dsrt"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.kind == "official":
        torch.set_default_dtype(torch.float64)
        model, payload = load_official(args.checkpoint, device)
    else:
        torch.set_default_dtype(torch.float32)
        model, payload = load_dsrt(args.checkpoint, device)

    dataset = AtomicGraphDataset(root=str(args.cache), name="water_test",
                                 cutoff_radius=args.cutoff, files=["test.extxyz"])
    n = len(dataset) if not args.limit else min(args.limit, len(dataset))
    sums = {k: 0.0 for k in [
        "d_abs", "d_sq", "v_abs", "v_sq",
        "d_abs_H", "d_sq_H", "v_abs_H", "v_sq_H",
        "d_abs_O", "d_sq_O", "v_abs_O", "v_sq_O",
        "dm_abs", "dm_sq", "vm_abs", "vm_sq",
        "prop_d_abs", "prop_d_sq", "prop_v_abs", "prop_v_sq",
        "prop_dm_abs", "prop_dm_sq", "prop_vm_abs", "prop_vm_sq",
        "com_d_abs", "com_d_sq", "com_v_abs", "com_v_sq",
        "tr_abs", "tr_sq", "rot_abs", "rot_sq", "int_abs", "int_sq",
        "tot_abs", "tot_sq",
    ]}
    counts = {"atoms": 0, "H": 0, "O": 0, "frames": 0}
    with torch.inference_mode():
        for index in range(n):
            graph = dataset[index]
            ref_d = graph.displacements.clone()
            ref_v = graph.update_velocities.clone()
            if args.kind == "official":
                graph = graph.to(device)
                out = model(graph)
                pred_d = out.target[:, :3] * model.rms_targets[0]
                pred_v = out.target[:, 3:] * model.rms_targets[1]
            else:
                graph = graph.clone().apply(
                    lambda x: x.float() if x.is_floating_point() else x).to(device)
                out = model(graph)
                pred_d, pred_v = out["displacements"], out["velocities"]
                prop_d = out["proposal_displacements"]
                prop_v = out["proposal_velocities"]
            ref_d = ref_d.to(device=device, dtype=pred_d.dtype)
            ref_v = ref_v.to(device=device, dtype=pred_v.dtype)
            de = pred_d - ref_d
            ve = pred_v - ref_v
            masses = graph.atomic_masses.reshape(-1).to(pred_d.dtype)
            species = graph.atom_types.view(-1)
            sums["d_abs"] += de.abs().sum().item()
            sums["d_sq"] += de.square().sum().item()
            sums["v_abs"] += ve.abs().sum().item()
            sums["v_sq"] += ve.square().sum().item()
            sums["dm_abs"] += (masses.sqrt()[:, None] * de).abs().sum().item()
            sums["dm_sq"] += (masses.sqrt()[:, None] * de).square().sum().item()
            sums["vm_abs"] += (masses.sqrt()[:, None] * ve).abs().sum().item()
            sums["vm_sq"] += (masses.sqrt()[:, None] * ve).square().sum().item()
            if args.kind == "dsrt":
                pde = prop_d - ref_d
                pve = prop_v - ref_v
                sums["prop_d_abs"] += pde.abs().sum().item()
                sums["prop_d_sq"] += pde.square().sum().item()
                sums["prop_v_abs"] += pve.abs().sum().item()
                sums["prop_v_sq"] += pve.square().sum().item()
                sums["prop_dm_abs"] += (masses.sqrt()[:, None] * pde).abs().sum().item()
                sums["prop_dm_sq"] += (masses.sqrt()[:, None] * pde).square().sum().item()
                sums["prop_vm_abs"] += (masses.sqrt()[:, None] * pve).abs().sum().item()
                sums["prop_vm_sq"] += (masses.sqrt()[:, None] * pve).square().sum().item()
            for name, mask in [("H", species == 0), ("O", species == 1)]:
                sums[f"d_abs_{name}"] += de[mask].abs().sum().item()
                sums[f"d_sq_{name}"] += de[mask].square().sum().item()
                sums[f"v_abs_{name}"] += ve[mask].abs().sum().item()
                sums[f"v_sq_{name}"] += ve[mask].square().sum().item()
                counts[name] += int(mask.sum().item()) * 3
            counts["atoms"] += de.numel()
            counts["frames"] += 1

            # Robust molecular COM displacement/velocity errors.
            q = graph.pos.detach().cpu().double().numpy()
            cell = graph.cell.detach().cpu().double().reshape(3, 3).numpy()
            mass_np = graph.atomic_masses.detach().cpu().double().numpy().reshape(-1)
            z_np = graph.atomic_numbers.detach().cpu().numpy().reshape(-1)
            mol = np.repeat(np.arange(len(z_np) // 3), 3)
            com_q = molecule_com(q, mass_np, mol, cell)
            com_qp = molecule_com(q + pred_d.detach().cpu().double().numpy(),
                                  mass_np, mol, cell)
            com_qr = molecule_com(q + ref_d.detach().cpu().double().numpy(),
                                  mass_np, mol, cell)
            pred_com_d = minimum_image(com_qp - com_q, cell)
            ref_com_d = minimum_image(com_qr - com_q, cell)
            com_de = pred_com_d - ref_com_d
            pred_v_np = pred_v.detach().cpu().double().numpy()
            ref_v_np = ref_v.detach().cpu().double().numpy()
            pred_com_v = np.zeros((len(z_np) // 3, 3))
            ref_com_v = np.zeros_like(pred_com_v)
            for m in range(len(pred_com_v)):
                mask = mol == m
                pred_com_v[m] = (mass_np[mask, None] * pred_v_np[mask]).sum(0) / mass_np[mask].sum()
                ref_com_v[m] = (mass_np[mask, None] * ref_v_np[mask]).sum(0) / mass_np[mask].sum()
            com_ve = pred_com_v - ref_com_v
            sums["com_d_abs"] += np.abs(com_de).sum()
            sums["com_d_sq"] += np.square(com_de).sum()
            sums["com_v_abs"] += np.abs(com_ve).sum()
            sums["com_v_sq"] += np.square(com_ve).sum()

            # Molecular motion-resolved kinetic energies on predicted vs ref geometry.
            pred_part = motion_partition(
                (q + pred_d.detach().cpu().double().numpy())[None],
                pred_v_np[None], cell, z_np, mass_np, mol)
            ref_part = motion_partition(
                (q + ref_d.detach().cpu().double().numpy())[None],
                ref_v_np[None], cell, z_np, mass_np, mol)
            for key, pre in [("tr", "translation_eV"), ("rot", "rotation_eV"),
                             ("int", "internal_eV"), ("tot", "total_KE_eV")]:
                err = pred_part[pre][0] - ref_part[pre][0]
                sums[f"{key}_abs"] += abs(err)
                sums[f"{key}_sq"] += err * err

    na = counts["atoms"]
    out = {
        "kind": args.kind,
        "checkpoint": str(args.checkpoint),
        "samples": counts["frames"],
        "position_RMSE_A": (sums["d_sq"] / na) ** 0.5,
        "position_MAE_A": sums["d_abs"] / na,
        "velocity_RMSE_A_fs": (sums["v_sq"] / na) ** 0.5,
        "velocity_MAE_A_fs": sums["v_abs"] / na,
        "mass_weighted_position_RMSE": (sums["dm_sq"] / na) ** 0.5,
        "mass_weighted_position_MAE": sums["dm_abs"] / na,
        "mass_weighted_velocity_RMSE": (sums["vm_sq"] / na) ** 0.5,
        "mass_weighted_velocity_MAE": sums["vm_abs"] / na,
        "mass_weighted_normalized_position_MSE": float(
            sums["dm_sq"] / na / MASS_RMS_POS ** 2),
        "mass_weighted_normalized_velocity_MSE": float(
            sums["vm_sq"] / na / MASS_RMS_VEL ** 2),
        "com_displacement_MAE_A": sums["com_d_abs"] / (counts["frames"] * 64 * 3),
        "com_displacement_RMSE_A": (sums["com_d_sq"] / (counts["frames"] * 64 * 3)) ** 0.5,
        "com_velocity_MAE_A_fs": sums["com_v_abs"] / (counts["frames"] * 64 * 3),
        "com_velocity_RMSE_A_fs": (sums["com_v_sq"] / (counts["frames"] * 64 * 3)) ** 0.5,
        "motion_KE_MAE_eV": {
            "translation": sums["tr_abs"] / counts["frames"],
            "rotation": sums["rot_abs"] / counts["frames"],
            "internal": sums["int_abs"] / counts["frames"],
            "total": sums["tot_abs"] / counts["frames"],
        },
        "motion_KE_RMSE_eV": {
            "translation": (sums["tr_sq"] / counts["frames"]) ** 0.5,
            "rotation": (sums["rot_sq"] / counts["frames"]) ** 0.5,
            "internal": (sums["int_sq"] / counts["frames"]) ** 0.5,
            "total": (sums["tot_sq"] / counts["frames"]) ** 0.5,
        },
        "proposal": ({
            "position_RMSE_A": (sums["prop_d_sq"] / counts["atoms"]) ** 0.5,
            "position_MAE_A": sums["prop_d_abs"] / counts["atoms"],
            "velocity_RMSE_A_fs": (sums["prop_v_sq"] / counts["atoms"]) ** 0.5,
            "velocity_MAE_A_fs": sums["prop_v_abs"] / counts["atoms"],
            "mass_weighted_position_RMSE": (sums["prop_dm_sq"] / counts["atoms"]) ** 0.5,
            "mass_weighted_velocity_RMSE": (sums["prop_vm_sq"] / counts["atoms"]) ** 0.5,
        } if args.kind == "dsrt" else None),
        "per_species": {
            name: {
                "position_MAE_A": sums[f"d_abs_{name}"] / counts[name],
                "position_RMSE_A": (sums[f"d_sq_{name}"] / counts[name]) ** 0.5,
                "velocity_MAE_A_fs": sums[f"v_abs_{name}"] / counts[name],
                "velocity_RMSE_A_fs": (sums[f"v_sq_{name}"] / counts[name]) ** 0.5,
            } for name in ("H", "O")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
