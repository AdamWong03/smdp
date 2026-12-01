"""Same-state prediction benchmark for a trained DSRT checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch_geometric.data import Batch

from benchmark_initial import (EXP, WATER, bond_metrics, mae_rmse,
                               per_species)
from bounded_dsrt import BoundedDSRTUpgrade

VAL = WATER / 'transitions/5fs/val.h5'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--calibration', type=Path, required=True)
    args = parser.parse_args()
    device = torch.device('cuda')
    with h5py.File(VAL) as handle:
        n = int(handle.attrs['n_samples'])
        if args.limit:
            n = min(n, args.limit)
        molecules = np.asarray(handle['molecule_ids'][:], dtype=np.int64)
        z = np.asarray(handle['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(handle['masses_u'][:], dtype=np.float64)
        cell = np.asarray(handle['cell_A'][0], dtype=np.float64)
        ref_disp = np.asarray(handle['delta_positions_A'][:n], dtype=np.float64)
        ref_vel = np.asarray(handle['velocities_final_A_per_fs'][:n], dtype=np.float64)
        init_vel = np.asarray(handle['velocities_initial_A_per_fs'][:n], dtype=np.float64)
        init_pos = np.asarray(handle['positions_initial_A'][:n], dtype=np.float64)
    graphs = torch.load(EXP / 'data/val.pt')[:n]
    for graph in graphs:
        graph.molecule_ids = torch.as_tensor(molecules, dtype=torch.long)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cal = json.loads(args.calibration.read_text())
    torch.set_default_dtype(torch.float64)
    model = BoundedDSRTUpgrade(
        config=saved['config'], rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist(),
        relation_b=cal['relation']['b'], delta_b=cal['delta_w']['b'])
    model.load_state_dict(saved['model'], strict=False)
    model.mode = saved.get('mode', 'dynamic')
    model.eval().to(device)
    pd, pv = [], []
    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            batch = Batch.from_data_list(
                [g.to(device) for g in graphs[start:start + args.batch_size]])
            out = model(batch)
            pd.append(out.target[:, :3].cpu().numpy() * model.rms_targets[0].item())
            pv.append(out.target[:, 3:].cpu().numpy() * model.rms_targets[1].item())
    pd = np.concatenate(pd).reshape(n, -1, 3)
    pv = np.concatenate(pv).reshape(n, -1, 3)
    result = dict(
        name=args.name, checkpoint=str(args.checkpoint),
        checkpoint_sha256=__import__('hashlib').sha256(args.checkpoint.read_bytes()).hexdigest(),
        validation_states=n, mode=model.mode,
        displacement=mae_rmse(pd - ref_disp, ref_disp),
        velocity=mae_rmse(pv - ref_vel, ref_vel),
        momentum=mae_rmse(masses[None, :, None] * (pv - ref_vel),
                          masses[None, :, None] * ref_vel),
        displacement_per_species=per_species(pd - ref_disp, ref_disp, z),
        velocity_per_species=per_species(pv - ref_vel, ref_vel, z),
        ballistic_displacement=mae_rmse(
            (pd - 5.0 * init_vel) - (ref_disp - 5.0 * init_vel),
            ref_disp - 5.0 * init_vel),
        ballistic_velocity=mae_rmse(
            (pv - init_vel) - (ref_vel - init_vel), ref_vel - init_vel),
        bonds=bond_metrics(init_pos[:n] + pd, init_pos[:n] + ref_disp,
                           init_pos[:n], cell, z, molecules),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
