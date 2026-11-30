"""Development trainer for the DSRT dynamic-relation upgrade.

Two modes:
  dynamic: full upgrade (intermediate readout + dynamic kernels)
  control: intermediate readout + static blocks 3/4 (matched control)
"""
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
EXP = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
PUBLISHED = ROOT / 'reference/trajcast_published_water/published_checkpoint.pt'


def load_model(scales, device, random_init=False):
    state = torch.load(PUBLISHED, map_location='cpu', weights_only=False)
    torch.set_default_dtype(torch.float64)
    if random_init:
        rms = [scales['train']['displacement_rms'],
               scales['train']['velocity_rms']]
    else:
        rms = state['rms_targets'].tolist()
    model = DSRTUpgrade(
        config=state['resolved_native_model_config'],
        rms_targets=rms,
        mean_targets=[0.0, 0.0],
        mid_disp_scale=scales['train']['midpoint_displacement_rms'],
        mid_vel_scale=scales['train']['midpoint_velocity_rms'],
        relation_mean=scales['relation_stats']['mean'],
        relation_std=scales['relation_stats']['std'])
    if random_init:
        report = type('Report', (), {'missing_keys': [], 'unexpected_keys': []})()
    else:
        report = model.load_state_dict(state['model'], strict=False)
        if report.unexpected_keys:
            raise RuntimeError(f'unexpected checkpoint keys: {report.unexpected_keys[:5]}')
    return model.to(device), state, report


def param_groups(model):
    new_prefixes = ('mid_', 'relation_', 'dynamic_')
    existing, new = [], []
    for name, param in model.named_parameters():
        (new if name.startswith(new_prefixes) else existing).append(param)
    return existing, new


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
    total = 0.0
    final_total = 0.0
    mid_total = 0.0
    count = 0
    mae_d = mae_v = 0.0
    nodes = 0
    tr = scales['train']
    for batch in loader:
        batch = batch.to(device)
        labels = {
            key: batch[key].clone()
            for key in ('displacements', 'update_velocities',
                        'mid_displacements', 'mid_update_velocities')
        }
        out = model(batch)
        rms = model.rms_targets
        dq = out.target[:, :3] * rms[0]
        v = out.target[:, 3:] * rms[1]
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


def capture_rng(loader_generator=None):
    state = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(),
                 python=random.getstate())
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    if loader_generator is not None:
        state['loader'] = loader_generator.get_state()
    return state


def restore_rng(state, loader_generator=None):
    if not state:
        return False
    if 'torch' in state: torch.set_rng_state(state['torch'])
    if 'numpy' in state: np.random.set_state(state['numpy'])
    if 'python' in state: random.setstate(state['python'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    if loader_generator is not None and 'loader' in state:
        loader_generator.set_state(state['loader'])
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['dynamic', 'control'], required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--head-updates', type=int, default=5000)
    parser.add_argument('--joint-updates', type=int, default=25000)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--val-batch-size', type=int, default=4)
    parser.add_argument('--val-every', type=int, default=2500)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--random-init', action='store_true')
    parser.add_argument('--lr-existing', type=float, default=1e-4)
    parser.add_argument('--lr-new', type=float, default=1e-3)
    parser.add_argument('--clip', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=20261129)
    parser.add_argument('--milestone-every', type=int, default=5000)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    scales = json.loads((EXP / 'data/scales.json').read_text())
    device = torch.device(args.device)
    model, state, report = load_model(scales, device, args.random_init)
    model.mode = args.mode
    train_graphs = torch.load(EXP / 'data/train.pt')
    val_graphs = torch.load(EXP / 'data/val.pt')
    loader_generator = torch.Generator().manual_seed(args.seed + 1)
    train_loader = DataLoader(train_graphs, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, num_workers=0,
                              generator=loader_generator)
    val_loader = DataLoader(val_graphs, batch_size=args.val_batch_size,
                            shuffle=False, num_workers=0)
    if args.smoke:
        args.head_updates = min(args.head_updates, 20)
        args.joint_updates = min(args.joint_updates, 20)
        args.val_every = 10
        val_loader = DataLoader(val_graphs[:20],
                                batch_size=args.val_batch_size,
                                shuffle=False, num_workers=0)
    existing, new = param_groups(model)
    for param in existing:
        param.requires_grad_(False)
    optimizer = torch.optim.Adam(new, lr=args.lr_new, amsgrad=True, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=20)
    history = []
    best = float('inf')
    start = time.time()

    def save(tag, update, val, stage):
        payload = dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), mode=args.mode, stage=stage,
            update=update, config=state['resolved_native_model_config'],
            rms_targets=model.rms_targets.detach().cpu(),
            mid_scales=[model.mid_disp_scale, model.mid_vel_scale],
            relation_mean=model.relation_mean.detach().cpu(),
            relation_std=model.relation_std.detach().cpu(),
            val=val, best_val=best, elapsed_seconds=time.time() - start,
            rng=capture_rng(loader_generator),
        )
        filename = tag if tag.endswith('.pt') else f'{tag}.pt'
        torch.save(payload, args.run / filename)

    def run_updates(updates, global_update, trainable, stage):
        nonlocal best
        done = 0
        while done < updates:
            for batch in train_loader:
                if done >= updates:
                    break
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss, pieces = loss_step(model, batch, scales)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, args.clip)
                optimizer.step()
                done += 1
                global_update += 1
                if done % 50 == 0:
                    print(json.dumps(dict(
                        stage=stage, update=global_update, loss=float(loss),
                        final=pieces['final'], mid=pieces['mid'],
                        lr=optimizer.param_groups[0]['lr'],
                        elapsed_s=time.time() - start)), flush=True)
                if done % args.val_every == 0 or done == updates:
                    val = validate(model, val_loader, scales, device)
                    scheduler.step(val['loss'])
                    record = dict(update=global_update, stage=stage, **val,
                        lr=optimizer.param_groups[0]['lr'])
                    history.append(record)
                    (args.run / 'history.jsonl').write_text(
                        '\n'.join(json.dumps(row) for row in history) + '\n')
                    if val['loss'] < best:
                        best = val['loss']
                        save('best', global_update, val, stage)
                    save('last', global_update, val, stage)
                    if global_update % args.milestone_every == 0:
                        save(f'milestone_{global_update:05d}', global_update, val, stage)
                    print(json.dumps(dict(event='validation', **record), indent=2),
                          flush=True)
        return global_update

    global_update = 0
    resume_payload = None
    history_path = args.run / 'history.jsonl'
    resume_path = args.run / 'last.pt'
    if not resume_path.exists() and (args.run / 'last.pt.pt').exists():
        resume_path = args.run / 'last.pt.pt'
    if args.resume and resume_path.exists():
        payload = torch.load(resume_path, map_location='cpu', weights_only=False)
        resume_payload = payload
        model.load_state_dict(payload['model'])
        global_update = int(payload['update'])
        if history_path.exists():
            history = [json.loads(line) for line in history_path.read_text().splitlines() if line]
        if history:
            best = min(row['loss'] for row in history)
        elif 'val' in payload:
            best = float(payload['val']['loss'])
        restored = restore_rng(payload.get('rng'), loader_generator)
        print(json.dumps(dict(event='resumed', update=global_update,
                              stage=payload.get('stage'), best_val=best,
                              exact_rng_restored=restored)), flush=True)
    if global_update < args.head_updates:
        if resume_payload is not None:
            try:
                optimizer.load_state_dict(resume_payload['optimizer'])
                scheduler.load_state_dict(resume_payload['scheduler'])
            except Exception as error:
                print(json.dumps(dict(event='resume_state_skipped', error=str(error))), flush=True)
        global_update = run_updates(args.head_updates - global_update, global_update,
                                    new, 'head')
    for param in model.parameters():
        param.requires_grad_(True)
    existing, new = param_groups(model)
    optimizer = torch.optim.Adam([
        dict(params=existing, lr=args.lr_existing),
        dict(params=new, lr=args.lr_new),
    ], amsgrad=True, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=20)
    if resume_payload is not None and global_update >= args.head_updates:
        try:
            optimizer.load_state_dict(resume_payload['optimizer'])
            scheduler.load_state_dict(resume_payload['scheduler'])
        except Exception as error:
            print(json.dumps(dict(event='resume_state_skipped', error=str(error))), flush=True)
    global_update = run_updates(args.joint_updates - max(0, global_update - args.head_updates),
                                global_update, list(model.parameters()), 'joint')
    final_val = validate(model, val_loader, scales, device)
    save('final', global_update, final_val, 'joint')
    (args.run / 'status.json').write_text(json.dumps(dict(
        state='completed', mode=args.mode, updates=global_update,
        best_val=best, final_val=final_val,
        elapsed_seconds=time.time() - start,
        checkpoint_missing_keys=report.missing_keys,
    ), indent=2) + '\n')
    print('completed', args.run, final_val)


if __name__ == '__main__':
    main()
