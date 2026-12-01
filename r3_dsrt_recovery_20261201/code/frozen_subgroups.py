"""Frozen 50k subgroup evaluation for original/new data and orientations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch_geometric.data import Batch

from rollout_dsrt import load_model
from reverse_augment import reverse_graph
from water_mid_data import PeriodicGraphBuilder

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
REC = ROOT / 'experiments/r3_dsrt_recovery_20261201'
BOUND = ROOT / 'experiments/r3_dsrt_bounded_20261130'
DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/'
            'smdp_reference_md_v1/water')
SCALES = json.loads((BASE / 'data/scales.json').read_text())['train']
BUILDER = PeriodicGraphBuilder(6.0)


def load_group(name, limit):
    if name == 'original_cached':
        g = torch.load(BASE / 'data/train.pt', map_location='cpu',
                       weights_only=False)
        idx = list(range(min(limit, len(g))))
        return [g[i] for i in idx], idx
    if name == 'original_genuine':
        g = torch.load(REC / 'data/train_genuine_mid.pt', map_location='cpu',
                       weights_only=False)
        idx = list(range(min(limit, len(g))))
        return [g[i] for i in idx], idx
    extra = torch.load(BOUND / 'data/train_extra.pt', map_location='cpu',
                       weights_only=False)
    man = json.loads((BOUND / 'data/train_extra_manifest.json').read_text())
    reason = 'ordinary' if name == 'extra_ordinary' else 'tail'
    idx = [i for i, r in enumerate(man['records']) if r['reason'] == reason]
    idx = idx[:limit]
    return [extra[i] for i in idx], idx


def component_stats(pred, label, scale):
    e = (pred - label) / scale
    per_sample = e.square().mean(-1)  # mean over xyz per atom
    return dict(
        normalized_mse=float(e.square().mean()),
        physical_mae=float((pred - label).abs().mean()),
        physical_rmse=float(torch.sqrt((pred - label).square().mean())),
        pred_max=float(pred.abs().max()),
        label_max=float(label.abs().max()),
    )


def evaluate(model, graphs, meta, device, orientation):
    rms = model.rms_targets.detach().cpu()
    rows = {k: [] for k in ['final_disp', 'final_vel', 'mid_disp', 'mid_vel']}
    ps_rows = {k: [] for k in rows}
    per_species = {k: {1: [], 8: []} for k in rows}
    meta_rows = []
    with torch.no_grad():
        for start in range(0, len(graphs), 4):
            chunk = graphs[start:start + 4]
            if orientation == 'reverse':
                chunk = [reverse_graph(g, BUILDER) for g in chunk]
            batch = Batch.from_data_list([g.to(device) for g in chunk])
            labels_before = {
                key: batch[key].clone() for key in
                ('displacements', 'update_velocities',
                 'mid_displacements', 'mid_update_velocities')}
            out = model(batch)
            dq = out.target[:, :3] * rms[0]
            dv = out.target[:, 3:] * rms[1]
            mdq = out.mid_displacements
            mdv = out.mid_velocities
            labels = {
                'final_disp': (dq, labels_before['displacements']),
                'final_vel': (dv, labels_before['update_velocities']),
                'mid_disp': (mdq, labels_before['mid_displacements']),
                'mid_vel': (mdv, labels_before['mid_update_velocities']),
            }
            z = batch.atomic_numbers.reshape(-1)
            # Per-atom species error for this batch.
            for key, (pred, lab) in labels.items():
                scale = rms[0] if 'disp' in key else rms[1]
                e = ((pred - lab) / scale).square().mean(-1)
                for zi in (1, 8):
                    mask = z == zi
                    if mask.any():
                        per_species[key][zi].append(
                            float(e[mask].mean()))
                rows[key].append((pred.detach().cpu(), lab.detach().cpu()))
                eb = ((pred - lab) / scale).square().mean(-1)
                for b in range(batch.num_graphs):
                    mask = batch.batch == b
                    ps_rows[key].append(float(eb[mask].mean()))
            for b in range(batch.num_graphs):
                meta_rows.append(dict(meta[start + b], orientation=orientation))
    out = {}
    for key, pairs in rows.items():
        pred = torch.cat([p for p, _ in pairs], 0)
        lab = torch.cat([l for _, l in pairs], 0)
        scale = rms[0] if 'disp' in key else rms[1]
        st = component_stats(pred, lab, scale)
        ps = np.asarray(ps_rows[key])
        order = np.argsort(ps)[::-1]
        out[key] = dict(
            **st,
            per_sample_mse_quantiles={
                q: float(np.quantile(ps, q)) for q in
                [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]},
            largest=[dict(**meta_rows[i], mse=float(ps[i]))
                     for i in order[:10]],
            per_species={str(zi): float(np.mean(per_species[key][zi]))
                         for zi in (1, 8) if per_species[key][zi]},
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path,
                        default=REC / 'results/frozen_subgroups.json')
    args = parser.parse_args()
    device = torch.device(args.device)
    result = dict(limit=args.limit, scales=SCALES, groups={})
    meta = {}
    with h5py.File(DATA / 'transitions/5fs/train.h5') as h:
        traj = np.asarray(h['source_trajectory'][:])
        frame = np.asarray(h['source_frame'][:])
    man = json.loads((BOUND / 'data/train_extra_manifest.json').read_text())
    models = {
        'static_50k': BASE / 'training/random_control/milestone_50000.pt',
        'dynamic_50k': BASE / 'training/random_dynamic/milestone_50000.pt',
    }
    for model_name, ckpt in models.items():
        model, _ = load_model(ckpt, device)
        model.eval()
        result['groups'][model_name] = {}
        for group in ['original_cached', 'original_genuine',
                      'extra_ordinary', 'extra_tail']:
            graphs, idx = load_group(group, args.limit)
            if group.startswith('original'):
                meta_rows = [dict(group=group, index=int(i),
                                  trajectory=int(traj[i]),
                                  frame=int(frame[i])) for i in idx]
            else:
                meta_rows = []
                for i in idx:
                    r = man['records'][i]
                    meta_rows.append(dict(group=group, index=int(i),
                                          trajectory=int(r['trajectory']),
                                          frame=int(r['frame']),
                                          reason=r['reason']))
            for orientation in ['forward', 'reverse']:
                key = f'{group}_{orientation}'
                print(model_name, key, len(graphs), flush=True)
                result['groups'][model_name][key] = evaluate(
                    model, graphs, meta_rows, device, orientation)
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
