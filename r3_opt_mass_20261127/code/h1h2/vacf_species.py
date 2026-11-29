"""Species-resolved normalized VACF comparison on matched NVT windows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def species_vacf(candidate, reference, block_ps=12.5, windows=8,
                 max_lag_ps=10.0):
    with h5py.File(candidate) as c, h5py.File(reference) as r:
        dt = float(c.attrs['timestep_fs'])
        completed = int(c.attrs['completed_steps'])
        thermal = int(c.attrs.get('thermalization_steps', 0))
        start = thermal if completed > thermal else 0
        n = completed - start
        ref_dt = float(r.attrs['output_interval_fs'])
        stride = int(round(dt / ref_dt))
        if not np.isclose(stride * ref_dt, dt):
            raise ValueError('candidate cadence must be an integer multiple of reference')
        ref_frames = len(r['velocities_A_per_fs'])
        n = min(n, (ref_frames - 1) // stride)
        block_frames = min(int(block_ps * 1000 / dt), n)
        if block_frames < 2:
            raise ValueError('block too short')
        count = min(windows, max(1, n // block_frames))
        offsets = np.unique(np.linspace(
            0, n - block_frames, count, dtype=int))
        lags = min(int(max_lag_ps * 1000 / dt), block_frames - 1)
        z = c['atomic_numbers'][:].astype(int)
        species = sorted(int(v) for v in np.unique(z))
        curves = {name: {s: [] for s in species}
                  for name in ('candidate', 'reference')}
        for offset in offsets:
            for name, dataset, base, step in [
                    ('candidate', c['velocities'], start + offset, 1),
                    ('reference', r['velocities_A_per_fs'],
                     offset * stride, stride)]:
                values = dataset[base:base + block_frames * step:step].astype(float)
                if len(values) != block_frames:
                    raise ValueError('window shorter than requested')
                for s in species:
                    a = values[:, z == s].reshape(block_frames, -1)
                    transform = np.fft.rfft(a, n=2 * block_frames, axis=0)
                    ac = np.fft.irfft(
                        np.sum(transform.conj() * transform, axis=1),
                        n=2 * block_frames)[:lags + 1]
                    ac /= np.arange(block_frames, block_frames - lags - 1, -1)
                    curves[name][s].append(ac / max(ac[0], np.finfo(float).tiny))
        result = dict(
            candidate=str(candidate), reference=str(reference),
            dt_fs=dt, windows=len(offsets), block_ps=block_frames * dt / 1000,
            max_lag_fs=lags * dt,
            elements={})
        for s in species:
            a = np.mean(curves['candidate'][s], axis=0)
            b = np.mean(curves['reference'][s], axis=0)
            result['elements'][str(s)] = dict(
                normalized_curve_RMSE=float(np.sqrt(np.mean((a - b) ** 2))),
                first_lag_fs=float(dt),
                max_lag_fs=float(lags * dt),
                windows=len(offsets),
            )
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--block-ps', type=float, default=12.5)
    p.add_argument('--windows', type=int, default=8)
    p.add_argument('--max-lag-ps', type=float, default=10.0)
    args = p.parse_args()
    result = species_vacf(
        args.candidate, args.reference, block_ps=args.block_ps,
        windows=args.windows, max_lag_ps=args.max_lag_ps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
