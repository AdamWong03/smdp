"""Autonomous short-horizon error against the reference NVE trajectory.

Propagates the frozen model without forces or thermostat from the same initial
state and compares wrapped positions/velocities with the reference at fixed
times. This is an evaluation only; the reference trajectory is never used to
advance the model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from rollout_dsrt import (CUTOFF, load_model, make_graph, temperature,
                          wrap_positions)
from periodic import PeriodicGraphBuilder

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/'
            'smdp_reference_md_v1/water/raw_nve/val_04/trajectory.h5')
FRAME_INTERVAL_FS = 0.5
DT_FS = 5.0
REPORT_STEPS = [20, 100, 200, 400]


def minimum_image_error(pred, ref, cell):
    diff = pred - ref
    frac = diff @ np.linalg.inv(cell)
    frac -= np.rint(frac)
    return frac @ cell


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-frames', type=int, nargs='+', default=[0, 20000])
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    device = torch.device(args.device)
    model, saved = load_model(args.checkpoint, device)
    builder = PeriodicGraphBuilder(CUTOFF)
    result = dict(name=args.name, checkpoint=str(args.checkpoint),
                  checkpoint_sha256=hashlib.sha256(
                      args.checkpoint.read_bytes()).hexdigest(),
                  steps=args.steps, dt_fs=DT_FS, starts={})
    with h5py.File(DATA) as source:
        z = np.asarray(source['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(source['masses_u'][:], dtype=np.float64)
        for start in args.start_frames:
            q = np.asarray(source['positions_unwrapped_A'][start], dtype=np.float64)
            v = np.asarray(source['velocities_A_per_fs'][start], dtype=np.float64)
            cell = np.asarray(source['cell_A'][start], dtype=np.float64)
            ref_positions = np.asarray(
                source['positions_wrapped_A'][start:start + 10 * args.steps + 1:10],
                dtype=np.float64)
            ref_velocities = np.asarray(
                source['velocities_A_per_fs'][start:start + 10 * args.steps + 1:10],
                dtype=np.float64)
            metrics = {}
            tic = time.perf_counter()
            for step in range(1, args.steps + 1):
                graph = make_graph(q, v, cell, z, masses, builder, device)
                with torch.no_grad():
                    out = model(graph)
                rms = model.rms_targets.detach().cpu().numpy()
                q = q + out.target[:, :3].cpu().numpy() * rms[0]
                v = out.target[:, 3:].cpu().numpy() * rms[1]
                if step in REPORT_STEPS:
                    pred = wrap_positions(q, cell)
                    ref = ref_positions[step]
                    disp = minimum_image_error(pred, ref, cell)
                    vel = v - ref_velocities[step]
                    metrics[f'{step * DT_FS:g}_fs'] = dict(
                        displacement_rmse_A=float(np.sqrt(np.mean(disp ** 2))),
                        displacement_mae_A=float(np.mean(np.abs(disp))),
                        velocity_rmse_A_fs=float(np.sqrt(np.mean(vel ** 2))),
                        velocity_mae_A_fs=float(np.mean(np.abs(vel))),
                        temperature_K=float(temperature(v, masses)),
                        max_displacement_A=float(np.abs(disp).max()),
                    )
            result['starts'][str(start)] = dict(
                initial_temperature_K=float(temperature(
                    np.asarray(source['velocities_A_per_fs'][start],
                               dtype=np.float64), masses)),
                metrics=metrics, elapsed_seconds=time.perf_counter() - tic)
            print(args.name, start, json.dumps(metrics), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print('wrote', args.output)


if __name__ == '__main__':
    main()
