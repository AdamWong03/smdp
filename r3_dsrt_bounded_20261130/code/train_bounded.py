"""Fine-tune bounded DSRT from a preserved 50k checkpoint."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from bounded_dsrt import BoundedDSRTUpgrade
from reverse_augment import ReverseAugmentedDataset

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_bounded_20261130'
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'


def capture_rng(loader_generator=None, dataset=None):
    state = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(),
                 python=random.getstate())
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    if loader_generator is not None:
        state['loader'] = loader_generator.get_state()
    if dataset is not None:
        state['dataset'] = dataset.state_dict()
    return state


def restore_rng(state, loader_generator=None, dataset=None):
    if not state:
        return False
    if 'torch' in state: torch.set_rng_state(state['torch'])
    if 'numpy' in state: np.random.set_state(state['numpy'])
    if 'python' in state: random.setstate(state['python'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    if loader_generator is not None and 'loader' in state:
        loader_generator.set_state(state['loader'])
    if dataset is not None and 'dataset' in state:
        dataset.load_state_dict(state['dataset'])
    return True


def loss_step(model, batch, scales):
    labels = {
        key: batch[key].clone()
        for key in ('displacements', 'update_velocities',
                    'mid_displacements', 'mid_update_velocities')
    }
    out = model(batch)
    rms = model.rms_targets
    dq = out.target[:, :3] * rms[0]
    v = out.target[:, 3:] * rms[1]
    tr = scales['train']
    final = 0.5 * (
        ((dq - labels['displacements']) / tr['displacement_rms']).square().mean()
        + ((v - labels['update_velocities']) / tr['velocity_rms']).square().mean()
    )
    mid = 0.5 * (
        ((out.mid_displacements - labels['mid_displacements'])
         / tr['midpoint_displacement_rms']).square().mean()
        + ((out.mid_velocities - labels['mid_update_velocities'])
           / tr['midpoint_velocity_rms']).square().mean()
    )
    loss = final + 0.1 * mid
    return loss, dict(final=float(final.detach()), mid=float(mid.detach()))


@torch.no_grad()
def validate(model, loader, scales, device):
    model.eval()
    total = final_total = mid_total = 0.0
    count = 0
    mae_d = mae_v = 0.0
    nodes = 0
    tr = scales['train']
    for batch in loader:
        batch = batch.to(device)
        labels = {key: batch[key].clone() for key in (
            'displacements', 'update_velocities',
            'mid_displacements', 'mid_update_velocities')}
        out = model(batch)
        rms = model.rms_targets
        dq = out.target[:, :3] * rms[0]
        v = out.target[:, 3:] * rms[1]
        final = 0.5 * (
            ((dq - labels['displacements']) / tr['displacement_rms']).square().mean()
            + ((v - labels['update_velocities']) / tr['velocity_rms']).square().mean())
        mid = 0.5 * (
            ((out.mid_displacements - labels['mid_displacements'])
             / tr['midpoint_displacement_rms']).square().mean()
            + ((out.mid_velocities - labels['mid_update_velocities'])
               / tr['midpoint_velocity_rms']).square().mean())
        loss = final + 0.1 * mid
        total += float(loss) * batch.num_graphs
        final_total += float(final) * batch.num_graphs
        mid_total += float(mid) * batch.num_graphs
        count += batch.num_graphs
        mae_d += float((dq - labels['displacements']).abs().mean()) * batch.num_nodes
        mae_v += float((v - labels['update_velocities']).abs().mean()) * batch.num_nodes
        nodes += batch.num_nodes
    model.train()
    return dict(loss=total / max(count, 1),
                final_loss=final_total / max(count, 1),
                midpoint_loss=mid_total / max(count, 1),
                position_MAE_A=mae_d / max(nodes, 1),
                velocity_MAE_A_fs=mae_v / max(nodes, 1),
                samples=count)


def merge_validation(fwd, rev):
    return dict(
        loss=0.5 * (fwd['loss'] + rev['loss']),
        final_loss=0.5 * (fwd['final_loss'] + rev['final_loss']),
        midpoint_loss=0.5 * (fwd['midpoint_loss'] + rev['midpoint_loss']),
        position_MAE_A=0.5 * (fwd['position_MAE_A'] + rev['position_MAE_A']),
        velocity_MAE_A_fs=0.5 * (fwd['velocity_MAE_A_fs'] + rev['velocity_MAE_A_fs']),
        forward_loss=fwd['loss'], reverse_loss=rev['loss'],
        forward_position_MAE_A=fwd['position_MAE_A'],
        reverse_position_MAE_A=rev['position_MAE_A'],
        forward_velocity_MAE_A_fs=fwd['velocity_MAE_A_fs'],
        reverse_velocity_MAE_A_fs=rev['velocity_MAE_A_fs'],
        samples=fwd['samples'] + rev['samples'],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['dynamic', 'control'], required=True)
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--calibration', type=Path,
                        default=EXP / 'data/train_calibration.json')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=25000)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--val-batch-size', type=int, default=4)
    parser.add_argument('--val-every', type=int, default=2500)
    parser.add_argument('--milestone-every', type=int, default=5000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--clip', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=20261130)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    scales = json.loads((BASE / 'data/scales.json').read_text())
    device = torch.device(args.device)
    cal = json.loads(args.calibration.read_text())
    saved = torch.load(args.init_checkpoint, map_location='cpu',
                        weights_only=False)
    model = BoundedDSRTUpgrade(
        config=saved['config'], rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist(),
        relation_b=cal['relation']['b'], delta_b=cal['delta_w']['b'])
    report = model.load_state_dict(saved['model'], strict=False)
    model.mode = args.mode
    model.to(device)
    train_graphs = (torch.load(BASE / 'data/train.pt', map_location='cpu',
                               weights_only=False)
                    + torch.load(EXP / 'data/train_extra.pt', map_location='cpu',
                                 weights_only=False))
    val_graphs = torch.load(BASE / 'data/val.pt', map_location='cpu',
                            weights_only=False)
    rev_val = torch.load(EXP / 'data/val_reverse.pt', map_location='cpu',
                         weights_only=False)
    train_dataset = ReverseAugmentedDataset(
        train_graphs, seed=args.seed, reverse_prob=0.5)
    loader_generator = torch.Generator().manual_seed(args.seed + 1)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, num_workers=0,
                              generator=loader_generator)
    val_loader = DataLoader(val_graphs, batch_size=args.val_batch_size,
                            shuffle=False, num_workers=0)
    rev_loader = DataLoader(rev_val, batch_size=args.val_batch_size,
                            shuffle=False, num_workers=0)
    if args.smoke:
        args.updates = min(args.updates, 20)
        args.val_every = 10
        train_graphs = train_graphs[:40]; val_graphs = val_graphs[:20]
        rev_val = rev_val[:20]
        train_dataset = ReverseAugmentedDataset(train_graphs, seed=args.seed)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, drop_last=True, num_workers=0,
                                  generator=loader_generator)
        val_loader = DataLoader(val_graphs, batch_size=args.val_batch_size,
                                shuffle=False, num_workers=0)
        rev_loader = DataLoader(rev_val, batch_size=args.val_batch_size,
                                shuffle=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 amsgrad=True, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=20)
    history = []
    best = float('inf')
    best_endpoint = float('inf')
    start = time.time()
    sat_sum = {}
    sat_count = {}

    def sat_add():
        if not model.last_saturation:
            return
        for key, value in model.last_saturation.items():
            if isinstance(value, list):
                arr = np.asarray(value, dtype=np.float64)
                sat_sum[key] = (sat_sum[key] + arr
                                if key in sat_sum else arr.copy())
            else:
                sat_sum[key] = sat_sum.get(key, 0.0) + float(value)
            sat_count[key] = sat_count.get(key, 0) + 1

    def sat_mean():
        out = {}
        for key, value in sat_sum.items():
            n = max(sat_count[key], 1)
            out[key] = (value / n).tolist() if isinstance(value, np.ndarray) \
                else float(value / n)
        return out

    def save(tag, update, val, stage):
        payload = dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), mode=args.mode, stage=stage,
            update=update, config=saved['config'],
            rms_targets=model.rms_targets.detach().cpu(),
            mid_scales=[model.mid_disp_scale, model.mid_vel_scale],
            relation_mean=model.relation_mean.detach().cpu(),
            relation_std=model.relation_std.detach().cpu(),
            relation_b=model.relation_b.detach().cpu(),
            delta_b=model.delta_b.detach().cpu(),
            val=val, best_val=best, best_endpoint=best_endpoint,
            elapsed_seconds=time.time() - start,
            rng=capture_rng(loader_generator, train_dataset),
            init_checkpoint=str(args.init_checkpoint),
            calibration=str(args.calibration),
        )
        filename = tag if tag.endswith('.pt') else f'{tag}.pt'
        torch.save(payload, args.run / filename)

    # Initial validation and checkpoint.
    fwd = validate(model, val_loader, scales, device)
    rev = validate(model, rev_loader, scales, device)
    init_val = merge_validation(fwd, rev)
    save('init', 0, init_val, 'init')
    history.append(dict(update=0, stage='init', **init_val,
                        lr=optimizer.param_groups[0]['lr'],
                        saturation=sat_mean()))
    (args.run / 'history.jsonl').write_text(
        '\n'.join(json.dumps(row) for row in history) + '\n')
    print(json.dumps(dict(event='init', **init_val), indent=2), flush=True)

    model.collect_saturation = True
    train_iter = iter(train_loader)
    for step in range(1, args.updates + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        batch = batch.to(device)
        if True:
            optimizer.zero_grad(set_to_none=True)
            loss, pieces = loss_step(model, batch, scales)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            sat_add()
        if step % 50 == 0:
            print(json.dumps(dict(update=step, loss=float(loss),
                                  final=pieces['final'], mid=pieces['mid'],
                                  lr=optimizer.param_groups[0]['lr'],
                                  elapsed_s=time.time() - start)), flush=True)
        if step % args.val_every == 0 or step == args.updates:
            fwd = validate(model, val_loader, scales, device)
            rev = validate(model, rev_loader, scales, device)
            val = merge_validation(fwd, rev)
            scheduler.step(val['loss'])
            record = dict(update=step, stage='joint', **val,
                          lr=optimizer.param_groups[0]['lr'],
                          saturation=sat_mean())
            history.append(record)
            (args.run / 'history.jsonl').write_text(
                '\n'.join(json.dumps(row) for row in history) + '\n')
            if val['loss'] < best:
                best = val['loss']
                save('best', step, val, 'joint')
            if val['forward_position_MAE_A'] < best_endpoint:
                best_endpoint = val['forward_position_MAE_A']
                save('best_endpoint', step, val, 'joint')
            save('last', step, val, 'joint')
            if step % args.milestone_every == 0:
                save(f'milestone_{step:05d}', step, val, 'joint')
            print(json.dumps(dict(event='validation', **record), indent=2),
                  flush=True)
            sat_sum.clear(); sat_count.clear()
    final_fwd = validate(model, val_loader, scales, device)
    final_rev = validate(model, rev_loader, scales, device)
    final_val = merge_validation(final_fwd, final_rev)
    save('final', args.updates, final_val, 'joint')
    (args.run / 'status.json').write_text(json.dumps(dict(
        state='completed', mode=args.mode, updates=args.updates,
        best_val=best, best_endpoint=best_endpoint, final_val=final_val,
        elapsed_seconds=time.time() - start,
        checkpoint_missing_keys=report.missing_keys,
        init_checkpoint=str(args.init_checkpoint),
    ), indent=2) + '\n')
    print('completed', args.run, final_val)


if __name__ == '__main__':
    main()
