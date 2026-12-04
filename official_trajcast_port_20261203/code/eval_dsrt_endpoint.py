"""Per-species frozen-TEST endpoint metrics for the DSRT official-data checkpoint."""

import argparse
import json
import sys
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = RelationalTransition(config["model"],
                                 rms_targets=config["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model.to(device).eval()

    dataset = AtomicGraphDataset(root=str(args.cache), name="water_test",
                                 cutoff_radius=float(config["model"]["cutoff_angstrom"]),
                                 files=["test.extxyz"])
    torch.set_default_dtype(torch.float32)
    graphs = [dataset[i].clone().apply(
        lambda x: x.float() if x.is_floating_point() else x)
        for i in range(len(dataset))]
    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=False)

    sums = {key: 0.0 for key in
            ["disp_abs", "disp_sq", "vel_abs", "vel_sq",
             "dH_abs", "dH_sq", "vH_abs", "vH_sq",
             "dO_abs", "dO_sq", "vO_abs", "vO_sq"]}
    counts = {"all": 0, "H": 0, "O": 0}
    with torch.inference_mode():
        for batch in loader:
            ref_d = batch.displacements.clone()
            ref_v = batch.update_velocities.clone()
            species = batch.atom_types.view(-1)
            batch = batch.to(device)
            ref_d, ref_v, species = ref_d.to(device), ref_v.to(device), species.to(device)
            out = model(batch)
            de = out["displacements"] - ref_d
            ve = out["velocities"] - ref_v
            sums["disp_abs"] += de.abs().sum().item()
            sums["disp_sq"] += de.square().sum().item()
            sums["vel_abs"] += ve.abs().sum().item()
            sums["vel_sq"] += ve.square().sum().item()
            counts["all"] += de.numel()
            for name, mask in [("H", species == 0), ("O", species == 1)]:
                sums[f"d{name}_abs"] += de[mask].abs().sum().item()
                sums[f"d{name}_sq"] += de[mask].square().sum().item()
                sums[f"v{name}_abs"] += ve[mask].abs().sum().item()
                sums[f"v{name}_sq"] += ve[mask].square().sum().item()
                counts[name] += int(mask.sum().item()) * 3
    n = counts["all"]
    metrics = {
        "samples": len(dataset),
        "position_RMSE_A": (sums["disp_sq"] / n) ** 0.5,
        "position_MAE_A": sums["disp_abs"] / n,
        "velocity_RMSE_A_fs": (sums["vel_sq"] / n) ** 0.5,
        "velocity_MAE_A_fs": sums["vel_abs"] / n,
        "per_species": {},
        "selected_epoch": int(payload["epoch"]) + 1,
        "selected_optimizer_steps": int(payload.get("optimizer_steps", -1)),
    }
    for name in ("H", "O"):
        m = counts[name]
        metrics["per_species"][name] = {
            "position_MAE_A": sums[f"d{name}_abs"] / m,
            "position_RMSE_A": (sums[f"d{name}_sq"] / m) ** 0.5,
            "velocity_MAE_A_fs": sums[f"v{name}_abs"] / m,
            "velocity_RMSE_A_fs": (sums[f"v{name}_sq"] / m) ** 0.5,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
