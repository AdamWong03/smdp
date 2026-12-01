"""Rebuild original TRAIN/VAL transitions with genuine raw 2.5 fs midpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from water_mid_data import PeriodicGraphBuilder, _graph

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
REC = ROOT / 'experiments/r3_dsrt_recovery_20261201'
DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/'
            'smdp_reference_md_v1/water')
TRANS = DATA / 'transitions/5fs'
RAW = DATA / 'raw_nve'
CUTOFF = 6.0


def build(split):
    with h5py.File(TRANS / f'{split}.h5') as h:
        traj = np.asarray(h['source_trajectory'][:], dtype=np.int64)
        frame = np.asarray(h['source_frame'][:], dtype=np.int64)
        z = np.asarray(h['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(h['masses_u'][:], dtype=np.float64)
        cached_q0 = np.asarray(h['positions_initial_A'][:], dtype=np.float64)
        cached_qh = np.asarray(h['positions_final_A'][:], dtype=np.float64)
        cached_mid = np.asarray(h['positions_midpoint_A'][:], dtype=np.float64)
        cached_vmid = np.asarray(h['velocities_midpoint_A_per_fs'][:],
                                 dtype=np.float64)
    paths = [RAW / ('val_04' if split == 'val' else f'train_{i:02d}') /
             'trajectory.h5' for i in sorted(set(traj.tolist()))]
    # Use explicit trajectory map (train_01..03 or val_04).
    traj_paths = ([RAW / f'train_{i:02d}/trajectory.h5' for i in [1, 2, 3]]
                  if split == 'train' else [RAW / 'val_04/trajectory.h5'])
    builder = PeriodicGraphBuilder(CUTOFF)
    graphs = []
    raw_mid = []
    arrays = {}
    for p in traj_paths:
        with h5py.File(p) as h:
            arrays[str(p)] = dict(
                q=np.asarray(h['positions_unwrapped_A'], dtype=np.float64),
                v=np.asarray(h['velocities_A_per_fs'], dtype=np.float64),
                cell=np.asarray(h['cell_A'], dtype=np.float64),
            )
    for i in range(len(frame)):
        ti = int(traj[i]); f = int(frame[i])
        a = arrays[str(traj_paths[ti])]
        q0 = a['q'][f]; qm = a['q'][f + 5]; qh = a['q'][f + 10]
        v0 = a['v'][f]; vm = a['v'][f + 5]; vh = a['v'][f + 10]
        cell = a['cell'][f]
        graphs.append(_graph(q0, v0, qh - q0, vh, qm - q0, vm,
                             cell, z, masses, builder))
        raw_mid.append(qm)
    raw_mid = np.asarray(raw_mid)
    diff_pos = np.abs(raw_mid - cached_mid)
    diff_vel = np.abs(np.asarray([g.mid_update_velocities.numpy()
                                  for g in graphs]) - cached_vmid)
    out = REC / 'data'
    out.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, out / f'{split}_genuine_mid.pt')
    report = dict(
        split=split, n=len(graphs),
        cached_mid_is_average=bool(np.abs(
            cached_mid - 0.5 * (cached_q0 + cached_qh)).max() < 1e-6),
        cached_vs_genuine_mid_pos_max=float(diff_pos.max()),
        cached_vs_genuine_mid_pos_rmse=float(np.sqrt(np.mean(diff_pos ** 2))),
        cached_vs_genuine_mid_vel_max=float(diff_vel.max()),
        cached_vs_genuine_mid_vel_rmse=float(np.sqrt(np.mean(diff_vel ** 2))),
        output=str(out / f'{split}_genuine_mid.pt'),
        output_sha256=hashlib.sha256(
            (out / f'{split}_genuine_mid.pt').read_bytes()).hexdigest(),
    )
    return report


def main():
    reports = {}
    for split in ['train', 'val']:
        reports[split] = build(split)
        print(json.dumps(reports[split], indent=2), flush=True)
    (REC / 'audit/genuine_midpoint_rebuild.json').write_text(
        json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__':
    main()
