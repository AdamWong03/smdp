"""Short controlled recovery arms from the preserved 50k static checkpoint."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from dsrt_upgrade import DSRTUpgrade
from reverse_augment import ReverseAugmentedDataset

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
REC = ROOT / 'experiments/r3_dsrt_recovery_20261201'
BOUND = ROOT / 'experiments/r3_dsrt_bounded_20261130'
SCALES = json.loads((BASE / 'data/scales.json').read_text())['train']
CKPT = BASE / 'training/random_control/milestone_50000.pt'


def build_model():
    saved = torch.load(CKPT, map_location='cpu', weights_only=False)
    torch.set_default_dtype(torch.float64)
    model = DSRTUpgrade(
        config=saved['config'], rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist())
    model.load_state_dict(saved['model'])
    model.mode = 'control'
    return model


def loss_parts(model, batch):
    labels = {k: batch[k].clone() for k in (
        'displacements', 'update_velocities',
        'mid_displacements', 'mid_update_velocities')}
    out = model(batch)
    rms = model.rms_targets
    dq = out.target[:, :3] * rms[0]
    dv = out.target[:, 3:] * rms[1]
    final = 0.5 * (
        ((dq - labels['displacements']) / SCALES['displacement_rms']).square().mean()
        + ((dv - labels['update_velocities']) / SCALES['velocity_rms']).square().mean())
    mid = 0.5 * (
        ((out.mid_displacements - labels['mid_displacements'])
         / SCALES['midpoint_displacement_rms']).square().mean()
        + ((out.mid_velocities - labels['mid_update_velocities'])
           / SCALES['midpoint_velocity_rms']).square().mean())
    return final, mid, dq, dv, out


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total = final_total = mid_total = 0.0
    count = 0
    mae_d = mae_v = 0.0
    nodes = 0
    for batch in loader:
        batch = batch.to(next(model.parameters()).device)
        labels = {k: batch[k].clone() for k in (
            'displacements', 'update_velocities',
            'mid_displacements', 'mid_update_velocities')}
        out = model(batch)
        rms = model.rms_targets
        dq = out.target[:, :3] * rms[0]
        dv = out.target[:, 3:] * rms[1]
        final = 0.5 * (
            ((dq - labels['displacements']) / SCALES['displacement_rms']).square().mean()
            + ((dv - labels['update_velocities']) / SCALES['velocity_rms']).square().mean())
        mid = 0.5 * (
            ((out.mid_displacements - labels['mid_displacements'])
             / SCALES['midpoint_displacement_rms']).square().mean()
            + ((out.mid_velocities - labels['mid_update_velocities'])
               / SCALES['midpoint_velocity_rms']).square().mean())
        total += float(final + 0.1 * mid) * batch.num_graphs
        final_total += float(final) * batch.num_graphs
        mid_total += float(mid) * batch.num_graphs
        count += batch.num_graphs
        mae_d += float((dq - labels['displacements']).abs().mean()) * batch.num_nodes
        mae_v += float((dv - labels['update_velocities']).abs().mean()) * batch.num_nodes
        nodes += batch.num_nodes
    model.train()
    return dict(loss=total / count, final_loss=final_total / count,
                midpoint_loss=mid_total / count,
                position_MAE_A=mae_d / nodes,
                velocity_MAE_A_fs=mae_v / nodes, samples=count)


def run_arm(name, train_graphs, reverse, val_loaders, device, updates=1000,
            lr=1e-3, clip=0.5, seed=20261201):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build_model().to(device)
    if reverse:
        dataset = ReverseAugmentedDataset(train_graphs, seed=seed)
    else:
        dataset = train_graphs
    gen = torch.Generator().manual_seed(seed + 1)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, drop_last=True,
                        num_workers=0, generator=gen)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, amsgrad=True,
                                 weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=20)
    history = []
    model.train()
    it = iter(loader)
    outdir = REC / 'recovery' / name
    outdir.mkdir(parents=True, exist_ok=True)
    for step in range(0, updates + 1):
        if step in (0, 100, 250, 500, 1000, 2500):
            row = dict(update=step, arm=name)
            for vname, vloader in val_loaders.items():
                v = evaluate(model, vloader)
                row[vname] = v
            history.append(row)
            print(json.dumps(row, indent=2), flush=True)
            (outdir / 'history.jsonl').write_text(
                '\n'.join(json.dumps(r) for r in history) + '\n')
        if step == updates:
            break
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        final, mid, _, _, _ = loss_parts(model, batch)
        loss = final + 0.1 * mid
        loss.backward()
        gn = float(torch.sqrt(sum((p.grad ** 2).sum()
                                  for p in model.parameters()
                                  if p.grad is not None)))
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        if step % 100 == 0:
            print(json.dumps(dict(arm=name, update=step, loss=float(loss),
                                  final=float(final), mid=float(mid),
                                  grad_norm=gn)), flush=True)
    torch.save(dict(model=model.state_dict(), arm=name, updates=updates,
                    clip=clip, lr=lr, scale=SCALES), outdir / 'final.pt')
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--clip', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    device = torch.device(args.device)
    corrected = torch.load(REC / 'data/train_genuine_mid.pt',
                           map_location='cpu', weights_only=False)
    extra = torch.load(BOUND / 'data/train_extra.pt', map_location='cpu',
                       weights_only=False)
    expanded = corrected + extra
    val_cached = torch.load(BASE / 'data/val.pt', map_location='cpu',
                            weights_only=False)
    val_genuine = torch.load(REC / 'data/val_genuine_mid.pt',
                             map_location='cpu', weights_only=False)
    val_loaders = {
        'cached_val': DataLoader(val_cached, batch_size=4, shuffle=False,
                                 num_workers=0),
        'genuine_val': DataLoader(val_genuine, batch_size=4, shuffle=False,
                                  num_workers=0),
    }
    result = {}
    # A: corrected original, forward-only.
    result['A_original_forward'] = run_arm(
        'A_original_forward', corrected, False, val_loaders, device,
        args.updates, args.lr, args.clip)
    # B: expanded genuine data, forward-only.
    result['B_expanded_forward'] = run_arm(
        'B_expanded_forward', expanded, False, val_loaders, device,
        args.updates, args.lr, args.clip)
    # C: corrected original, reverse augmentation.
    result['C_original_reverse'] = run_arm(
        'C_original_reverse', corrected, True, val_loaders, device,
        args.updates, args.lr, args.clip)
    (REC / 'results').mkdir(exist_ok=True)
    (REC / 'results/recovery_arms.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print('wrote results/recovery_arms.json')


if __name__ == '__main__':
    main()
