"""Choose the Relative Motion Loss weight from TRAIN mini-batch gradients."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

from relational_transition import RelationalTransition  # noqa: E402
from relative_motion import relative_motion_loss  # noqa: E402
from train_relational import mass_weighted_objective, read_graphs, gradient_groups  # noqa: E402


def grad_norm(parameters):
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            total += float(p.grad.detach().float().square().sum())
    return total ** 0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path,
                   default=ROOT.parent / "runs/dsrt_c_v2_water_B_50k/best.pt")
    p.add_argument("--output", type=Path,
                   default=ROOT.parent / "results/relative_motion_lambda.json")
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--target-ratio", type=float, default=0.15)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    payload = _ORIGINAL_LOAD(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model = model.to(args.device).train()
    scales = cfg["normalization"]["mass_weighted"]["rms_targets"]
    rms = json.loads((ROOT.parent / "results/relative_motion_rms.json").read_text())

    train = read_graphs(ROOT.parent / "cache_6p0", "train", cfg)
    loader = DataLoader(train, batch_size=8, shuffle=False, num_workers=0)
    batches = []
    for i, batch in enumerate(loader):
        batches.append(batch.to(args.device))
        if i + 1 >= args.batches:
            break

    old_norms, rel_norms, ratios = [], [], []
    per_group = {}
    for batch in batches:
        model.zero_grad(set_to_none=True)
        out = model(batch)
        old_loss, _ = mass_weighted_objective(
            model, out, batch, scales, proposal_weight=cfg["proposal_weight"])
        old_loss.backward()
        old_norm = grad_norm(model.parameters())
        groups = gradient_groups(model)
        if getattr(model, "collective", None) is not None:
            groups["collective"] = model.collective
        for name, module in groups.items():
            per_group.setdefault(name, []).append(grad_norm(module.parameters()))

        model.zero_grad(set_to_none=True)
        out = model(batch)
        rel_loss, _ = relative_motion_loss(
            out, batch, 8, 1, float(rms["cutoff_angstrom"]),
            float(rms["rms_position_A"]), float(rms["rms_velocity_A_per_fs"]))
        rel_loss.backward()
        rel_norm = grad_norm(model.parameters())
        old_norms.append(old_norm)
        rel_norms.append(rel_norm)
        ratios.append(old_norm / rel_norm)

    lam = args.target_ratio * sum(ratios) / len(ratios)
    result = {
        "checkpoint": str(args.checkpoint),
        "batches": len(batches),
        "target_gradient_ratio": args.target_ratio,
        "old_grad_norm_mean": sum(old_norms) / len(old_norms),
        "relative_grad_norm_mean": sum(rel_norms) / len(rel_norms),
        "old_over_relative_mean": sum(ratios) / len(ratios),
        "lambda": lam,
        "gradient_ratio_at_lambda": args.target_ratio,
        "module_grad_norms_old": {
            k: sum(v) / len(v) for k, v in per_group.items()},
        "relative_motion_rms": rms,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
