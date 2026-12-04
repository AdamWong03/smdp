"""Evaluate the published TrajCast Water 5 fs checkpoint on the official test set.

This uses the pinned official implementation (c52f107) and its AtomicGraphDataset.
Run with the torch>=2.9 environment for Blackwell support, e.g.:

  PYTHONPATH=/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107 \
  CUDA_VISIBLE_DEVICES=5 /data1/wyd/envs/mlip/bin/python eval_official_checkpoint.py \
      --dataset-root .../dataset --checkpoint .../published_checkpoint.pt \
      --output .../published_endpoint_test.json

The model mutates input target fields in-place via its NormalizationLayer, so raw
references must be cloned before the forward pass.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

# e3nn 0.4.x loads its constants.pt with pickle; torch>=2.6 defaults to weights_only=True.
torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

from torch_geometric.loader import DataLoader  # noqa: E402

from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402


SPECIES = {0: "H", 1: "O"}


def build_model(checkpoint_path: Path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    state = payload["model"]
    config["avg_num_neighbors"] = float(state["avg_num_neighbors"])
    model = EfficientTrajCastModel(
        config=config,
        rms_targets=payload["rms_targets"],
        mean_targets=[0.0, 0.0],
    )
    model.load_state_dict(state, strict=True)
    return model, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-name", default="water_test")
    parser.add_argument("--files", default="water_test.extxyz")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, payload = build_model(args.checkpoint)
    model = model.to(device).eval()

    dataset = AtomicGraphDataset(
        root=str(args.dataset_root),
        name=args.dataset_name,
        cutoff_radius=float(payload["resolved_native_model_config"]["edge_cutoff"]),
        files=args.files,
    )
    n_frames = len(dataset) if not args.limit else min(args.limit, len(dataset))
    loader = DataLoader(dataset[:n_frames], batch_size=args.batch_size, shuffle=False)

    sums = {
        "disp_abs": 0.0,
        "disp_sq": 0.0,
        "vel_abs": 0.0,
        "vel_sq": 0.0,
        "disp_abs_H": 0.0,
        "disp_sq_H": 0.0,
        "vel_abs_H": 0.0,
        "vel_sq_H": 0.0,
        "disp_abs_O": 0.0,
        "disp_sq_O": 0.0,
        "vel_abs_O": 0.0,
        "vel_sq_O": 0.0,
        "n_atoms": 0,
        "n_H": 0,
        "n_O": 0,
        "pred_disp_norm": 0.0,
        "ref_disp_norm": 0.0,
        "pred_vel_norm": 0.0,
        "ref_vel_norm": 0.0,
    }

    forward_times = []
    started = time.time()
    with torch.no_grad():
        for batch in loader:
            ref_disp = batch.displacements.clone()
            ref_vel = batch.update_velocities.clone()
            species = batch.atom_types.view(-1)
            batch = batch.to(device)
            ref_disp = ref_disp.to(device)
            ref_vel = ref_vel.to(device)
            species = species.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            forward_times.append(time.perf_counter() - t0)

            pred_disp = out.target[:, :3] * model.rms_targets[0]
            pred_vel = out.target[:, 3:] * model.rms_targets[1]
            d_err = pred_disp - ref_disp
            v_err = pred_vel - ref_vel

            sums["disp_abs"] += d_err.abs().sum().item()
            sums["disp_sq"] += d_err.square().sum().item()
            sums["vel_abs"] += v_err.abs().sum().item()
            sums["vel_sq"] += v_err.square().sum().item()

            for name, mask in (("H", species == 0), ("O", species == 1)):
                sums[f"disp_abs_{name}"] += d_err[mask].abs().sum().item()
                sums[f"disp_sq_{name}"] += d_err[mask].square().sum().item()
                sums[f"vel_abs_{name}"] += v_err[mask].abs().sum().item()
                sums[f"vel_sq_{name}"] += v_err[mask].square().sum().item()
                sums[f"n_{name}"] += int(mask.sum().item()) * 3

            sums["n_atoms"] += d_err.numel()
            sums["pred_disp_norm"] += pred_disp.norm(dim=1).sum().item()
            sums["ref_disp_norm"] += ref_disp.norm(dim=1).sum().item()
            sums["pred_vel_norm"] += pred_vel.norm(dim=1).sum().item()
            sums["ref_vel_norm"] += ref_vel.norm(dim=1).sum().item()

    elapsed = time.time() - started
    n = sums["n_atoms"]
    metrics = {
        "n_frames": n_frames,
        "n_atoms": n,
        "disp_mae_A": sums["disp_abs"] / n,
        "disp_rmse_A": (sums["disp_sq"] / n) ** 0.5,
        "vel_mae_A_fs": sums["vel_abs"] / n,
        "vel_rmse_A_fs": (sums["vel_sq"] / n) ** 0.5,
        "mean_pred_disp_norm_A": sums["pred_disp_norm"] / n,
        "mean_ref_disp_norm_A": sums["ref_disp_norm"] / n,
        "mean_pred_vel_norm_A_fs": sums["pred_vel_norm"] / n,
        "mean_ref_vel_norm_A_fs": sums["ref_vel_norm"] / n,
        "per_species": {},
        "elapsed_s": elapsed,
        "mean_forward_s": sum(forward_times) / len(forward_times),
        "frames_per_s": n_frames / elapsed,
        "batch_size": args.batch_size,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    }
    for name in ("H", "O"):
        m = sums[f"n_{name}"]
        metrics["per_species"][name] = {
            "n_atoms": m,
            "disp_mae_A": sums[f"disp_abs_{name}"] / m,
            "disp_rmse_A": (sums[f"disp_sq_{name}"] / m) ** 0.5,
            "vel_mae_A_fs": sums[f"vel_abs_{name}"] / m,
            "vel_rmse_A_fs": (sums[f"vel_sq_{name}"] / m) ** 0.5,
        }

    payload_out = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": None,
        "dataset": {
            "root": str(args.dataset_root),
            "name": args.dataset_name,
            "files": args.files,
        },
        "model": {
            "type": "EfficientTrajCastModel",
            "config": payload["resolved_native_model_config"],
            "rms_targets": [float(x) for x in payload["rms_targets"]],
            "parameter_count": sum(p.numel() for p in model.parameters()),
        },
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload_out, indent=2) + "\n")
    print(json.dumps(payload_out, indent=2))


if __name__ == "__main__":
    main()
