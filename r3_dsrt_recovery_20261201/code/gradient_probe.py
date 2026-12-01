"""Gradient-norm probe for endpoint and midpoint objectives separately."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch_geometric.data import Batch

from rollout_dsrt import load_model
from reverse_augment import reverse_graph
from water_mid_data import PeriodicGraphBuilder

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
REC = ROOT / 'experiments/r3_dsrt_recovery_20261201'
BOUND = ROOT / 'experiments/r3_dsrt_bounded_20261130'
SCALES = json.loads((BASE / 'data/scales.json').read_text())['train']


def parts(model, batch):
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
    return final, mid


def main():
    device = torch.device('cuda')
    model, _ = load_model(BASE / 'training/random_control/milestone_50000.pt',
                          device)
    model.train()
    corrected = torch.load(REC / 'data/train_genuine_mid.pt', map_location='cpu',
                           weights_only=False)
    extra = torch.load(BOUND / 'data/train_extra.pt', map_location='cpu',
                       weights_only=False)
    man = json.loads((BOUND / 'data/train_extra_manifest.json').read_text())
    ordinary = [extra[i] for i, r in enumerate(man['records'])
                if r['reason'] == 'ordinary'][:2]
    tail = [extra[i] for i, r in enumerate(man['records'])
            if r['reason'] == 'tail'][:2]
    builder = PeriodicGraphBuilder(6.0)
    cases = {
        'corrected_original': corrected[:2],
        'extra_ordinary': ordinary,
        'extra_tail': tail,
        'extra_tail_reverse': [reverse_graph(g, builder) for g in tail],
    }
    out = {}
    for name, graphs in cases.items():
        batch = Batch.from_data_list([g.to(device) for g in graphs])
        model.zero_grad(set_to_none=True)
        final, mid = parts(model, batch)
        final.backward(retain_graph=True)
        g_final = float(torch.sqrt(sum(
            (p.grad.detach() ** 2).sum() for p in model.parameters()
            if p.grad is not None)))
        model.zero_grad(set_to_none=True)
        mid.backward()
        g_mid = float(torch.sqrt(sum(
            (p.grad.detach() ** 2).sum() for p in model.parameters()
            if p.grad is not None)))
        out[name] = dict(final_loss=float(final), mid_loss=float(mid),
                         grad_final_norm=g_final, grad_mid_norm=g_mid,
                         ratio_mid_final=g_mid / max(g_final, 1e-30))
    (REC / 'results').mkdir(parents=True, exist_ok=True)
    (REC / 'results/gradient_probe.json').write_text(
        json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
