"""Zero-shot single-step evaluation of frozen DSRT checkpoints on 2x2x2 cells."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from torch_geometric.loader import DataLoader  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from relational_transition import RelationalTransition  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["water", "quartz"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pairs-file", default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-name", default=None)
    ap.add_argument("--fixed-physical", action="store_true",
                    help="use spectral_fixed_physical operator with original "
                         "checkpoint weights")
    ap.add_argument("--spectral-phase", choices=["future", "current"],
                    default="future")
    ap.add_argument("--spectral-config", type=Path, default=None)
    args = ap.parse_args()

    torch.set_default_dtype(torch.float32)
    device = torch.device(args.device if torch.cuda.is_available()
                          else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu",
                         weights_only=False)
    config = payload["config"]
    if args.fixed_physical:
        from spectral_fixed_physical_utils import (
            DEFAULT_CONFIG, fixed_physical_model_config)
        cfg_path = args.spectral_config or DEFAULT_CONFIG
        model_cfg = fixed_physical_model_config(
            config["model"], args.system, phase=args.spectral_phase,
            config_path=cfg_path)
    else:
        model_cfg = config["model"]
    model = RelationalTransition(
        model_cfg, rms_targets=config["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model.to(device).eval()

    pairs_file = args.pairs_file or f"{args.system}_super_pairs_eval.extxyz"
    cache_name = args.cache_name or pairs_file.replace(".extxyz", "")
    dataset = AtomicGraphDataset(
        root=str(SG), name=cache_name,
        cutoff_radius=float(config["model"]["cutoff_angstrom"]),
        files=[pairs_file],
        atom_type_mapper={int(k): int(v) for k, v in
                          config["atom_type_mapper"].items()})
    n = min(len(dataset), args.limit) if args.limit else len(dataset)
    graphs = [dataset[i].clone().apply(
        lambda x: x.float() if x.is_floating_point() else x)
        for i in range(n)]
    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=False)
    sums = {k: 0.0 for k in
            ["disp_sq", "disp_abs", "vel_sq", "vel_abs",
             "pred_disp_sq", "ref_disp_sq", "pred_vel_sq", "ref_vel_sq"]}
    counts = {"all": 0}
    species_counts = {}
    species_sums = {}
    t0 = time.time()
    n_batches = 0
    with torch.inference_mode():
        for batch in loader:
            ref_d = batch.displacements.clone().to(device)
            ref_v = batch.update_velocities.clone().to(device)
            species = batch.atom_types.view(-1).to(device)
            z = batch.atomic_numbers.view(-1).to(device)
            batch = batch.to(device)
            out = model(batch)
            de = out["displacements"] - ref_d
            ve = out["velocities"] - ref_v
            sums["disp_sq"] += float(de.square().sum())
            sums["disp_abs"] += float(de.abs().sum())
            sums["vel_sq"] += float(ve.square().sum())
            sums["vel_abs"] += float(ve.abs().sum())
            sums["pred_disp_sq"] += float(out["displacements"].square().sum())
            sums["ref_disp_sq"] += float(ref_d.square().sum())
            sums["pred_vel_sq"] += float(out["velocities"].square().sum())
            sums["ref_vel_sq"] += float(ref_v.square().sum())
            counts["all"] += de.numel()
            for zval, name in ([(8, "O"), (1, "H")] if args.system == "water"
                               else [(14, "Si"), (8, "O")]):
                mask = z == zval
                if name not in species_counts:
                    species_counts[name] = 0
                    species_sums[name] = {"disp_sq": 0.0, "vel_sq": 0.0,
                                          "disp_abs": 0.0, "vel_abs": 0.0}
                species_counts[name] += int(mask.sum()) * 3
                species_sums[name]["disp_sq"] += float(
                    de[mask].square().sum())
                species_sums[name]["disp_abs"] += float(de[mask].abs().sum())
                species_sums[name]["vel_sq"] += float(
                    ve[mask].square().sum())
                species_sums[name]["vel_abs"] += float(ve[mask].abs().sum())
            n_batches += 1
    elapsed = time.time() - t0
    nvals = counts["all"]
    result = {
        "system": args.system, "model": args.model,
        "spectral_variant": ("spectral_fixed_physical"
                             if args.fixed_physical else "original_relative"),
        "spectral_phase": args.spectral_phase if args.fixed_physical else None,
        "pairs_file": pairs_file,
        "checkpoint": str(args.checkpoint),
        "atoms": int(graphs[0].num_nodes), "frames_evaluated": n,
        "position_RMSE_A": (sums["disp_sq"] / nvals) ** 0.5,
        "position_MAE_A": sums["disp_abs"] / nvals,
        "velocity_RMSE_A_fs": (sums["vel_sq"] / nvals) ** 0.5,
        "velocity_MAE_A_fs": sums["vel_abs"] / nvals,
        "pred_disp_RMS_A": (sums["pred_disp_sq"] / nvals) ** 0.5,
        "ref_disp_RMS_A": (sums["ref_disp_sq"] / nvals) ** 0.5,
        "pred_vel_RMS_A_fs": (sums["pred_vel_sq"] / nvals) ** 0.5,
        "ref_vel_RMS_A_fs": (sums["ref_vel_sq"] / nvals) ** 0.5,
        "per_species": {
            name: {
                "position_RMSE_A": (species_sums[name]["disp_sq"] /
                                    species_counts[name]) ** 0.5,
                "position_MAE_A": species_sums[name]["disp_abs"] /
                species_counts[name],
                "velocity_RMSE_A_fs": (species_sums[name]["vel_sq"] /
                                       species_counts[name]) ** 0.5,
                "velocity_MAE_A_fs": species_sums[name]["vel_abs"] /
                species_counts[name],
            } for name in species_counts
        },
        "wall_seconds": elapsed,
        "seconds_per_frame": elapsed / max(1, n),
        "selected_epoch": int(payload["epoch"]) + 1,
        "selected_optimizer_steps": int(payload.get("optimizer_steps", -1)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
