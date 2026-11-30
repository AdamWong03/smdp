"""Lightweight stability instrumentation for the dynamic DSRT kernels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from dsrt_upgrade import DSRTUpgrade
from physics.spcfw import WaterReference
from physics.units import KINETIC_TO_EV
from rollout_dsrt import load_model, make_graph, temperature, wrap_positions
from periodic import PeriodicGraphBuilder

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1')
WATER = DATA / 'water'
CUTOFF = 6.0


def state_stats(q, v, cell, z, masses, builder, model, device):
    graph = make_graph(q, v, cell, z, masses, builder, device)
    with torch.no_grad():
        model(graph)
    stats = dict(model.last_diagnostics or {})
    qw = wrap_positions(q, cell)
    edges, shifts = builder.one(qw, cell)
    stats.update(
        temperature_K=float(temperature(v, masses)),
        min_periodic_A=float(np.linalg.norm(
            qw[edges[0]] + shifts - qw[edges[1]], axis=1).min()),
        max_abs_position_A=float(np.abs(qw).max()),
        max_abs_velocity_A_fs=float(np.abs(v).max()),
        predicted_mid_disp_max=float(stats.get('mid_disp_absmax', np.nan)),
    )
    return stats


def evaluate_energy(q, v, masses, calc):
    try:
        pe = float(calc.evaluate(q)['pe'])
        ke = float(0.5 * KINETIC_TO_EV * np.sum(masses[:, None] * v ** 2))
        return dict(pe=pe, ke=ke, total=pe + ke, error=None)
    except Exception as error:
        return dict(pe=None, ke=None, total=None,
                    error=f'{type(error).__name__}: {error}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path,
                        default=EXP / 'training/random_dynamic/best.pt.pt')
    parser.add_argument('--window', type=int, default=80)
    parser.add_argument('--references', type=int, default=32)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path,
                        default=EXP / 'diagnosis/dynamic_kernel_stability.json')
    parser.add_argument('--failed', action='append', default=None,
                        metavar='TAG=PATH',
                        help='failed trajectory to replay; repeatable')
    args = parser.parse_args()
    device = torch.device(args.device)
    model, saved = load_model(args.checkpoint, device)
    model.collect_diagnostics = True
    builder = PeriodicGraphBuilder(CUTOFF)
    result = dict(checkpoint=str(args.checkpoint),
                  checkpoint_sha256=saved.get('checkpoint_sha256'),
                  failed={}, reference={})
    with h5py.File(WATER / 'transitions/5fs/val.h5') as trans:
        ref_q = np.asarray(trans['positions_initial_A'][:args.references], dtype=np.float64)
        ref_v = np.asarray(trans['velocities_initial_A_per_fs'][:args.references], dtype=np.float64)
        ref_mid_q = np.asarray(trans['positions_midpoint_A'][:args.references], dtype=np.float64)
        ref_mid_v = np.asarray(trans['velocities_midpoint_A_per_fs'][:args.references], dtype=np.float64)
        ref_cell = np.asarray(trans['cell_A'][:args.references], dtype=np.float64)
        z = np.asarray(trans['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(trans['masses_u'][:], dtype=np.float64)
    calc = WaterReference(str(WATER / 'equilibration/snapshots/water_5.data'),
                          ref_cell[0], z)
    try:
        ref_rows = []
        for i in range(args.references):
            stats = state_stats(ref_q[i], ref_v[i], ref_cell[i], z, masses,
                                builder, model, device)
            with torch.no_grad():
                graph = make_graph(ref_q[i], ref_v[i], ref_cell[i], z, masses,
                                   builder, device)
                out = model(graph)
            mid_pred = out.mid_displacements.cpu().numpy()
            mid_true = ref_mid_q[i] - ref_q[i]
            stats['midpoint_disp_rmse_A'] = float(np.sqrt(np.mean(
                (mid_pred - mid_true) ** 2)))
            energy = evaluate_energy(ref_q[i], ref_v[i], masses, calc)
            stats.update(energy=energy)
            ref_rows.append(stats)
        result['reference']['states'] = ref_rows
        result['reference']['summary'] = summarize(ref_rows)
        failed = args.failed or [
            f'f0={EXP / "screens/dynamic_nve20ps_f0/trajectory.h5"}',
            f'f20000={EXP / "screens/dynamic_nve20ps_f20000/trajectory.h5"}']
        for item in failed:
            tag, path = item.split('=', 1)
            path = Path(path)
            with h5py.File(path) as handle:
                n = int(handle.attrs['completed_steps'])
                cell_raw = np.asarray(handle['cell'], dtype=np.float64)
                cell = cell_raw if cell_raw.shape == (3, 3) else cell_raw[0]
                starts = max(0, n - args.window)
                frames = list(range(starts, n + 1))
                rows = []
                for frame in frames:
                    q = np.asarray(handle['positions'][frame], dtype=np.float64)
                    v = np.asarray(handle['velocities'][frame], dtype=np.float64)
                    if not np.isfinite(q).all() or not np.isfinite(v).all():
                        break
                    stats = state_stats(q, v, cell, z, masses, builder, model,
                                        device)
                    stats['frame'] = frame
                    if frame in (starts, n) or frame % 10 == 0:
                        stats['energy'] = evaluate_energy(q, v, masses, calc)
                    rows.append(stats)
            result['failed'][tag] = dict(
                trajectory=str(path), completed_steps=n,
                window=[starts, n], states=rows, summary=summarize(rows))
            print(tag, 'window', starts, n, 'rows', len(rows), flush=True)
    finally:
        calc.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print('wrote', args.out)


def summarize(rows):
    if not rows:
        return {}
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))
            and np.isfinite(rows[0][k])]
    summary = {}
    for key in keys:
        values = np.asarray([r[key] for r in rows
                             if isinstance(r.get(key), (int, float))
                             and np.isfinite(r[key])], dtype=float)
        if len(values):
            summary[key] = dict(
                first=float(values[0]), last=float(values[-1]),
                min=float(values.min()), max=float(values.max()),
                mean=float(values.mean()),
                q95=float(np.quantile(values, 0.95)))
    return summary


if __name__ == '__main__':
    main()
