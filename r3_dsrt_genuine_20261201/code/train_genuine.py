"""Genuine-midpoint 10k fine-tune for original unbounded DSRT."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from dsrt_upgrade import DSRTUpgrade

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_genuine_20261201'
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
TRAIN = EXP / 'data/train_genuine_mid.pt'
VAL = EXP / 'data/val_genuine_mid.pt'
SCALES = json.loads((BASE / 'data/scales.json').read_text())['train']
MILESTONES = {1000, 2500, 5000, 7500, 10000}


def load_model(checkpoint, mode, device):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    torch.set_default_dtype(torch.float64)
    model = DSRTUpgrade(
        config=saved['config'], rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist())
    model.load_state_dict(saved['model'])
    model.mode = mode
    model.to(device)
    return model, saved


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
    return final, mid, dq, dv


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total = final_total = mid_total = 0.0
    count = 0
    mae_d = mae_v = 0.0
    nodes = 0
    for batch in loader:
        batch = batch.to(device)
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
        loss = final + 0.1 * mid
        total += float(loss) * batch.num_graphs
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['dynamic', 'control'], required=True)
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=10000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--clip', type=float, default=0.5)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--val-batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261201)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    model, saved = load_model(args.init_checkpoint, args.mode, device)
    train_graphs = torch.load(TRAIN, map_location='cpu', weights_only=False)
    val_graphs = torch.load(VAL, map_location='cpu', weights_only=False)
    loader_generator = torch.Generator().manual_seed(args.seed + 1)
    train_loader = DataLoader(train_graphs, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, num_workers=0,
                              generator=loader_generator)
    val_loader = DataLoader(val_graphs, batch_size=args.val_batch_size,
                            shuffle=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 amsgrad=True, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=20)
    history = []
    best = float('inf')
    start = time.time()

    def save(tag, update, val):
        payload = dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), mode=args.mode, update=update,
            config=saved['config'], rms_targets=model.rms_targets.detach().cpu(),
            mid_scales=[model.mid_disp_scale, model.mid_vel_scale],
            relation_mean=model.relation_mean.detach().cpu(),
            relation_std=model.relation_std.detach().cpu(),
            val=val, best_val=best, elapsed_seconds=time.time() - start,
            init_checkpoint=str(args.init_checkpoint),
            train_data=str(TRAIN), val_data=str(VAL),
            lr=args.lr, clip=args.clip, batch_size=args.batch_size,
        )
        filename = tag if tag.endswith('.pt') else f'{tag}.pt'
        torch.save(payload, args.run / filename)

    model.train()
    val = validate(model, val_loader, device)
    save('init', 0, val)
    history.append(dict(update=0, stage='init', **val,
                        lr=optimizer.param_groups[0]['lr']))
    (args.run / 'history.jsonl').write_text(
        '\n'.join(json.dumps(r) for r in history) + '\n')
    print(json.dumps(dict(event='init', **val)), flush=True)

    it = iter(train_loader)
    for step in range(1, args.updates + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        final, mid, _, _ = loss_parts(model, batch)
        loss = final + 0.1 * mid
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        if step % 50 == 0:
            print(json.dumps(dict(update=step, loss=float(loss),
                                  final=float(final), mid=float(mid),
                                  lr=optimizer.param_groups[0]['lr'],
                                  elapsed_s=time.time() - start)), flush=True)
        if step in MILESTONES or step == args.updates:
            val = validate(model, val_loader, device)
            scheduler.step(val['loss'])
            record = dict(update=step, stage='train', **val,
                          lr=optimizer.param_groups[0]['lr'])
            history.append(record)
            (args.run / 'history.jsonl').write_text(
                '\n'.join(json.dumps(r) for r in history) + '\n')
            if val['loss'] < best:
                best = val['loss']
                save('best', step, val)
            save('last', step, val)
            if step in MILESTONES:
                save(f'milestone_{step:05d}', step, val)
            print(json.dumps(dict(event='validation', **record), indent=2),
                  flush=True)
    final_val = validate(model, val_loader, device)
    save('final', args.updates, final_val)
    (args.run / 'status.json').write_text(json.dumps(dict(
        state='completed', mode=args.mode, updates=args.updates,
        best_val=best, final_val=final_val,
        elapsed_seconds=time.time() - start,
        init_checkpoint=str(args.init_checkpoint),
        train_data=str(TRAIN), val_data=str(VAL),
    ), indent=2) + '\n')
    print('completed', args.run, final_val)


if __name__ == '__main__':
    main()
