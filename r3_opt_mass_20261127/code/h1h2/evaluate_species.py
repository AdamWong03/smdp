"""Per-species endpoint errors for an R3 checkpoint (validation/reporting only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from train_relational import build_model, read_graphs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads((args.run / 'config.json').read_text())
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    torch.set_default_dtype(torch.float32)
    device = torch.device('cuda')
    model = build_model(cfg, tuple(saved['model']['rms_targets'])).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    graphs = read_graphs(Path(cfg['cache']), args.split, cfg)
    loader = DataLoader(graphs, batch_size=cfg['batch_size'], shuffle=False)
    acc = {}
    total = dict(q2=0.0, v2=0.0, q1=0.0, v1=0.0, n=0)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            qe = (out['displacements'] - batch.displacements).cpu().numpy()
            ve = (out['velocities'] - batch.update_velocities).cpu().numpy()
            z = batch.atomic_numbers.reshape(-1).cpu().numpy().astype(int)
            total['q2'] += float(np.sum(qe ** 2))
            total['v2'] += float(np.sum(ve ** 2))
            total['q1'] += float(np.sum(np.abs(qe)))
            total['v1'] += float(np.sum(np.abs(ve)))
            total['n'] += qe.size
            for s in np.unique(z):
                mask = z == s
                row = acc.setdefault(int(s), dict(q2=0.0, v2=0.0, q1=0.0,
                                                 v1=0.0, n=0))
                row['q2'] += float(np.sum(qe[mask] ** 2))
                row['v2'] += float(np.sum(ve[mask] ** 2))
                row['q1'] += float(np.sum(np.abs(qe[mask])))
                row['v1'] += float(np.sum(np.abs(ve[mask])))
                row['n'] += qe[mask].size
    result = dict(
        checkpoint=str(args.checkpoint), run=str(args.run), split=args.split,
        epoch=int(saved.get('epoch', -1)) + 1,
        overall=dict(
            position_RMSE_A=float(np.sqrt(total['q2'] / total['n'])),
            velocity_RMSE_A_fs=float(np.sqrt(total['v2'] / total['n'])),
            position_MAE_A=float(total['q1'] / total['n']),
            velocity_MAE_A_fs=float(total['v1'] / total['n']),
        ),
        elements={})
    for s, row in sorted(acc.items()):
        result['elements'][str(s)] = dict(
            position_RMSE_A=float(np.sqrt(row['q2'] / row['n'])),
            velocity_RMSE_A_fs=float(np.sqrt(row['v2'] / row['n'])),
            position_MAE_A=float(row['q1'] / row['n']),
            velocity_MAE_A_fs=float(row['v1'] / row['n']),
            values=row['n'],
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
