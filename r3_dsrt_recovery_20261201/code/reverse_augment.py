"""Reverse-time augmentation from genuine 5 fs water transitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from water_mid_data import PeriodicGraphBuilder, _graph

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_bounded_20261130'
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
CUTOFF = 6.0


def reverse_graph(graph, builder):
    """(q0,v0)->(qm,vm)->(qh,vh)  ==>  (qh,-vh)->(qm,-vm)->(q0,-v0)."""
    q0 = graph.pos.cpu().numpy()
    dq = graph.displacements.cpu().numpy()
    mdq = graph.mid_displacements.cpu().numpy()
    v0 = graph.velocities.cpu().numpy()
    vh = graph.update_velocities.cpu().numpy()
    vm = graph.mid_update_velocities.cpu().numpy()
    cell = graph.cell.cpu().numpy()
    z = graph.atomic_numbers.reshape(-1).cpu().numpy()
    masses = graph.atomic_masses.reshape(-1).cpu().numpy()
    return _graph(q0 + dq, -vh, -dq, -v0, mdq - dq, -vm,
                  cell, z, masses, builder)


class ReverseAugmentedDataset(Dataset):
    def __init__(self, graphs, seed=20261130, reverse_prob=0.5):
        self.graphs = graphs
        self.builder = PeriodicGraphBuilder(CUTOFF)
        self.rng = __import__('random').Random(seed)
        self.reverse_prob = float(reverse_prob)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        graph = self.graphs[index]
        if self.rng.random() < self.reverse_prob:
            return reverse_graph(graph, self.builder)
        return graph

    def state_dict(self):
        return dict(rng=self.rng.getstate(), reverse_prob=self.reverse_prob)

    def load_state_dict(self, state):
        self.rng.setstate(state['rng'])
        self.reverse_prob = state['reverse_prob']


def build_reverse_list(graphs):
    builder = PeriodicGraphBuilder(CUTOFF)
    return [reverse_graph(g, builder) for g in graphs]


def verify_labels(graphs, reverse_graphs):
    fields = ['pos', 'velocities', 'displacements', 'update_velocities',
              'mid_displacements', 'mid_update_velocities']
    report = {}
    for field in fields:
        a = torch.cat([getattr(g, field).reshape(len(g.atomic_numbers), -1)
                       for g in graphs], 0)
        b = torch.cat([getattr(g, field).reshape(len(g.atomic_numbers), -1)
                       for g in reverse_graphs], 0)
        report[field] = float((a - b).abs().max()) if field in ('pos',) else None
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path,
                        default=EXP / 'data/val_reverse.pt')
    parser.add_argument('--report', type=Path,
                        default=EXP / 'data/reverse_verification.json')
    args = parser.parse_args()
    val = torch.load(BASE / 'data/val.pt', map_location='cpu', weights_only=False)
    reverse = build_reverse_list(val)
    torch.save(reverse, args.out)
    # Label consistency on a sample: reverse labels are exact negations and
    # midpoint displacement is qm-qh, not -mid_dq.
    sample = val[:20]; rev = reverse[:20]
    checks = {}
    for i, (g, r) in enumerate(zip(sample, rev)):
        dq = g.displacements
        mdq = g.mid_displacements
        vh = g.update_velocities
        v0 = g.velocities
        vm = g.mid_update_velocities
        checks[str(i)] = dict(
            final_disp_error=float((r.displacements + dq).abs().max()),
            midpoint_disp_error=float(
                (r.mid_displacements - (mdq - dq)).abs().max()),
            final_vel_error=float((r.update_velocities + v0).abs().max()),
            midpoint_vel_error=float((r.mid_update_velocities + vm).abs().max()),
            reverse_initial_vel_error=float((r.velocities + vh).abs().max()),
        )
    report = dict(n=len(val), sample=checks,
                  all_pass=all(
                      max(v.values()) < 1e-12 for v in checks.values()))
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(n=len(val), all_pass=report['all_pass'],
                          first=checks['0']), indent=2))
    print('wrote', args.out, args.report)


if __name__ == '__main__':
    main()
