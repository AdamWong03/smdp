"""Reconstruct original and expanded TRAIN transitions from raw frames."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from water_mid_data import PeriodicGraphBuilder, _graph

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
BOUND = ROOT / 'experiments/r3_dsrt_bounded_20261130'
REC = ROOT / 'experiments/r3_dsrt_recovery_20261201'
DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/'
            'smdp_reference_md_v1/water')
RAW = DATA / 'raw_nve'
TRAIN_H5 = DATA / 'transitions/5fs/train.h5'
BUILDER = PeriodicGraphBuilder(6.0)


def wrap(q, cell):
    frac = q @ np.linalg.inv(cell)
    return (frac - np.floor(frac)) @ cell


def min_image(a, b, cell):
    d = a - b
    frac = d @ np.linalg.inv(cell)
    frac -= np.rint(frac)
    return frac @ cell


def compare(g, rebuilt, cell):
    fields = ['pos', 'velocities', 'displacements', 'update_velocities',
              'mid_displacements', 'mid_update_velocities', 'edge_index',
              'shifts', 'edge_vectors']
    out = {}
    for field in fields:
        a = getattr(g, field).detach().cpu().double()
        b = getattr(rebuilt, field).detach().cpu().double()
        if field in ('pos', 'velocities', 'displacements',
                     'update_velocities', 'mid_displacements',
                     'mid_update_velocities'):
            if field == 'pos':
                out[field] = float((a - b).abs().max())
            else:
                out[field] = float((a - b).abs().max())
        else:
            out[field] = float((a - b).abs().max())
    out['cell'] = float((g.cell.detach().cpu().double()
                         - rebuilt.cell.detach().cpu().double()).abs().max())
    out['z'] = float((g.atomic_numbers.reshape(-1).double()
                      - rebuilt.atomic_numbers.reshape(-1).double()).abs().max())
    out['masses'] = float((g.atomic_masses.reshape(-1).double()
                           - rebuilt.atomic_masses.reshape(-1).double()).abs().max())
    return out


def raw_states(path, frame):
    with h5py.File(path) as h:
        q0 = np.asarray(h['positions_unwrapped_A'][frame], dtype=np.float64)
        qm = np.asarray(h['positions_unwrapped_A'][frame + 5], dtype=np.float64)
        qh = np.asarray(h['positions_unwrapped_A'][frame + 10], dtype=np.float64)
        v0 = np.asarray(h['velocities_A_per_fs'][frame], dtype=np.float64)
        vm = np.asarray(h['velocities_A_per_fs'][frame + 5], dtype=np.float64)
        vh = np.asarray(h['velocities_A_per_fs'][frame + 10], dtype=np.float64)
        cell = np.asarray(h['cell_A'][frame], dtype=np.float64)
        z = np.asarray(h['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(h['masses_u'][:], dtype=np.float64)
    return q0, qm, qh, v0, vm, vh, cell, z, masses


def main():
    out = dict(original={}, extra={}, source_checks={})
    # Original graphs and their H5 metadata.
    original = torch.load(BASE / 'data/train.pt', map_location='cpu',
                          weights_only=False)
    with h5py.File(TRAIN_H5) as h:
        src_traj = np.asarray(h['source_trajectory'][:], dtype=np.int64)
        src_frame = np.asarray(h['source_frame'][:], dtype=np.int64)
        src_time = np.asarray(h['source_time_fs'][:], dtype=np.float64)
        q0_h5 = np.asarray(h['positions_initial_A'][:], dtype=np.float64)
        qm_h5 = np.asarray(h['positions_midpoint_A'][:], dtype=np.float64)
        qh_h5 = np.asarray(h['positions_final_A'][:], dtype=np.float64)
        dq_h5 = np.asarray(h['delta_positions_A'][:], dtype=np.float64)
        v0_h5 = np.asarray(h['velocities_initial_A_per_fs'][:], dtype=np.float64)
        vm_h5 = np.asarray(h['velocities_midpoint_A_per_fs'][:], dtype=np.float64)
        vh_h5 = np.asarray(h['velocities_final_A_per_fs'][:], dtype=np.float64)
    paths = [RAW / f'train_{i:02d}/trajectory.h5' for i in [1, 2, 3]]
    # Stratified original selection: highest and lower-half max speed per trajectory.
    orig_indices = []
    for ti, path in enumerate(paths):
        idx = np.where(src_traj == ti)[0]
        with h5py.File(path) as h:
            v = np.asarray(h['velocities_A_per_fs'], dtype=np.float64)
        speeds = np.linalg.norm(v, axis=-1).max(1)
        idx = idx[np.argsort(speeds[src_frame[idx]])]
        low = idx[:10]
        high = idx[-10:]
        orig_indices.extend(low.tolist() + high.tolist())
    for i in orig_indices:
        ti = int(src_traj[i]); f = int(src_frame[i])
        q0, qm, qh, v0, vm, vh, cell, z, masses = raw_states(
            paths[ti], f)
        rebuilt = _graph(q0, v0, qh - q0, vh, qm - q0, vm, cell, z, masses,
                         BUILDER)
        cmp = compare(original[i], rebuilt, cell)
        # source array convention checks
        cmp_h5 = dict(
            initial_vs_raw_unwrapped=float(np.abs(q0_h5[i] - q0).max()),
            initial_vs_raw_wrapped=float(np.abs(q0_h5[i] - wrap(q0, cell)).max()),
            midpoint_vs_raw_unwrapped=float(np.abs(qm_h5[i] - qm).max()),
            final_vs_raw_unwrapped=float(np.abs(qh_h5[i] - qh).max()),
            delta_vs_raw=float(np.abs(dq_h5[i] - (qh - q0)).max()),
            delta_min_image_rmse=float(np.sqrt(np.mean(
                min_image(qh_h5[i], q0_h5[i] + dq_h5[i], cell) ** 2))),
            velocity_initial=float(np.abs(v0_h5[i] - v0).max()),
            velocity_midpoint=float(np.abs(vm_h5[i] - vm).max()),
            velocity_final=float(np.abs(vh_h5[i] - vh).max()),
            time_expected=float(f * 0.5), time_stored=float(src_time[i]),
        )
        out['original'][str(i)] = dict(
            trajectory=ti, frame=f, graph_diff=cmp, h5_checks=cmp_h5)
    # Extra graphs: 10 ordinary + 10 tail per trajectory.
    extra = torch.load(BOUND / 'data/train_extra.pt', map_location='cpu',
                       weights_only=False)
    man = json.loads((BOUND / 'data/train_extra_manifest.json').read_text())
    for ti in range(3):
        recs = [r for r in man['records'] if r['trajectory'] == ti]
        for reason in ('ordinary', 'tail'):
            chosen = [j for j, r in enumerate(man['records'])
                      if r['trajectory'] == ti and r['reason'] == reason][:10]
            for j in chosen:
                r = man['records'][j]; f = int(r['frame'])
                q0, qm, qh, v0, vm, vh, cell, z, masses = raw_states(
                    paths[ti], f)
                rebuilt = _graph(q0, v0, qh - q0, vh, qm - q0, vm, cell, z,
                                 masses, BUILDER)
                cmp = compare(extra[j], rebuilt, cell)
                out['extra'][str(j)] = dict(
                    trajectory=ti, frame=f, reason=reason,
                    graph_diff=cmp)
    # Source-level checks on all original rows.
    out['source_checks'] = dict(
        n_original=len(original),
        frame_time_max_error=float(np.abs(src_time - src_frame * 0.5).max()),
        per_trajectory_counts={
            str(t): int((src_traj == t).sum()) for t in range(3)},
        source_frame_min={str(t): int(src_frame[src_traj == t].min())
                          for t in range(3)},
        source_frame_max={str(t): int(src_frame[src_traj == t].max())
                          for t in range(3)},
    )
    REC.joinpath('audit').mkdir(parents=True, exist_ok=True)
    (REC / 'audit/data_consistency.json').write_text(
        json.dumps(out, indent=2) + '\n')
    # Summary maxima.
    def max_diff(rows):
        keys = rows[0]['graph_diff'].keys()
        return {k: max(r['graph_diff'][k] for r in rows.values()) for k in keys}
    print(json.dumps(dict(
        n_original_checked=len(out['original']),
        n_extra_checked=len(out['extra']),
        original_max_graph_diff=max_diff(out['original']),
        extra_max_graph_diff=max_diff(out['extra']),
        source_checks=out['source_checks'],
    ), indent=2))


if __name__ == '__main__':
    main()
