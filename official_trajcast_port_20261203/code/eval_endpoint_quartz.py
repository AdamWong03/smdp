"""Official Quartz endpoint evaluation for the published and DSRT models."""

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

from relational_transition import RelationalTransition  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402


def load_official(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    config["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    model = EfficientTrajCastModel(config=config, rms_targets=payload["rms_targets"],
                                   mean_targets=[0.0, 0.0])
    model.load_state_dict(payload["model"])
    return model.to(device).eval()


def load_dsrt(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = RelationalTransition(config["model"],
                                 rms_targets=config["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["official", "dsrt"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.kind == "official":
        torch.set_default_dtype(torch.float64)
        model = load_official(args.checkpoint, device)
    else:
        torch.set_default_dtype(torch.float32)
        model = load_dsrt(args.checkpoint, device)

    dataset = AtomicGraphDataset(
        root=str(args.cache), name="quartz_test", cutoff_radius=4.5,
        files=["test.extxyz"], atom_type_mapper={8: 0, 14: 1})
    sums = {k: 0.0 for k in [
        "d_abs", "d_sq", "v_abs", "v_sq",
        "dm_abs", "dm_sq", "vm_abs", "vm_sq",
        "d_abs_O", "d_sq_O", "v_abs_O", "v_sq_O",
        "d_abs_Si", "d_sq_Si", "v_abs_Si", "v_sq_Si"]}
    counts = {"atoms": 0, "O": 0, "Si": 0, "frames": 0}
    with torch.inference_mode():
        for index in range(len(dataset)):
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
            ref_d = ref_d.to(device=device, dtype=pred_d.dtype)
            ref_v = ref_v.to(device=device, dtype=pred_v.dtype)
            de = pred_d - ref_d
            ve = pred_v - ref_v
            masses = graph.atomic_masses.reshape(-1).to(pred_d.dtype)
            z = graph.atomic_numbers.view(-1)
            for name, mask in [("O", z == 8), ("Si", z == 14)]:
                sums[f"d_abs_{name}"] += de[mask].abs().sum().item()
                sums[f"d_sq_{name}"] += de[mask].square().sum().item()
                sums[f"v_abs_{name}"] += ve[mask].abs().sum().item()
                sums[f"v_sq_{name}"] += ve[mask].square().sum().item()
                counts[name] += int(mask.sum().item()) * 3
            sums["d_abs"] += de.abs().sum().item()
            sums["d_sq"] += de.square().sum().item()
            sums["v_abs"] += ve.abs().sum().item()
            sums["v_sq"] += ve.square().sum().item()
            sums["dm_abs"] += (masses.sqrt()[:, None] * de).abs().sum().item()
            sums["dm_sq"] += (masses.sqrt()[:, None] * de).square().sum().item()
            sums["vm_abs"] += (masses.sqrt()[:, None] * ve).abs().sum().item()
            sums["vm_sq"] += (masses.sqrt()[:, None] * ve).square().sum().item()
            counts["atoms"] += de.numel()
            counts["frames"] += 1

    def rmse(sq, n):
        return float(np.sqrt(sq / n))

    result = {
        "kind": args.kind,
        "checkpoint": str(args.checkpoint),
        "samples": counts["frames"],
        "position_RMSE_A": rmse(sums["d_sq"], counts["atoms"]),
        "position_MAE_A": sums["d_abs"] / counts["atoms"],
        "velocity_RMSE_A_fs": rmse(sums["v_sq"], counts["atoms"]),
        "velocity_MAE_A_fs": sums["v_abs"] / counts["atoms"],
        "mass_weighted_position_RMSE": rmse(sums["dm_sq"], counts["atoms"]),
        "mass_weighted_position_MAE": sums["dm_abs"] / counts["atoms"],
        "mass_weighted_velocity_RMSE": rmse(sums["vm_sq"], counts["atoms"]),
        "mass_weighted_velocity_MAE": sums["vm_abs"] / counts["atoms"],
        "per_species": {
            name: {
                "position_RMSE_A": rmse(sums[f"d_sq_{name}"], counts[name]),
                "position_MAE_A": sums[f"d_abs_{name}"] / counts[name],
                "velocity_RMSE_A_fs": rmse(sums[f"v_sq_{name}"], counts[name]),
                "velocity_MAE_A_fs": sums[f"v_abs_{name}"] / counts[name],
            } for name in ["O", "Si"]
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
