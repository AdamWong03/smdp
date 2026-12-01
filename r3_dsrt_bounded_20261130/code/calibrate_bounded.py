"""Calibrate bounded-DSRT saturation thresholds using TRAIN only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from bounded_dsrt import BoundedDSRTUpgrade

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_bounded_20261130'
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
TRAIN = BASE / 'data/train.pt'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path,
                        default=BASE / 'training/random_dynamic/milestone_50000.pt')
    parser.add_argument('--out', type=Path,
                        default=EXP / 'data/train_calibration.json')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_default_dtype(torch.float64)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = BoundedDSRTUpgrade(
        config=saved['config'], rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist(),
        relation_b=[4.0] * 9, delta_b=[[1.0] * 30, [1.0] * 30])
    missing, unexpected = model.load_state_dict(saved['model'], strict=False)
    model.to(device).eval()
    train = torch.load(TRAIN, map_location='cpu', weights_only=False)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=False,
                        num_workers=0)
    rel_max = torch.zeros(9, dtype=torch.float64)
    delta_max = torch.zeros(2, 30, dtype=torch.float64)
    seen = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            std, d3, d4 = model.calibration_activations(batch)
            rel_max = torch.maximum(rel_max, std.abs().max(0).values.cpu())
            delta_max[0] = torch.maximum(
                delta_max[0], d3.abs().amax(dim=(0, 2)).cpu())
            delta_max[1] = torch.maximum(
                delta_max[1], d4.abs().amax(dim=(0, 2)).cpu())
            seen += int(batch.num_graphs)
    relation_b = torch.maximum(torch.full((9,), 4.0), 1.2 * rel_max)
    delta_b = torch.maximum(torch.full((2, 30), 1e-6), 1.2 * delta_max)
    result = dict(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=__import__('hashlib').sha256(
            args.checkpoint.read_bytes()).hexdigest(),
        train_graphs=seen,
        relation=dict(
            max_abs=rel_max.tolist(),
            b=relation_b.tolist(),
            b_over_max=(relation_b / rel_max.clamp_min(1e-12)).tolist(),
        ),
        delta_w=dict(
            max_abs=delta_max.tolist(),
            b=delta_b.tolist(),
            b_over_max=(delta_b / delta_max.clamp_min(1e-12)).tolist(),
            floor=1e-6,
        ),
        missing_keys=missing,
        unexpected_keys=unexpected,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(relation_b=relation_b.tolist(),
                          delta_b_min=float(delta_b.min()),
                          delta_b_median=float(delta_b.median()),
                          delta_b_max=float(delta_b.max()),
                          train_graphs=seen), indent=2))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
