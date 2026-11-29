"""Gate C: short counterfactual mixed-state rollouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from momentum_common import (EXPERIMENT, MODES, WATER_RAW, WATER_TOPOLOGY,
                             load_one_model, load_state, mode_ke, mode_parts,
                             model_step, write_json)
from physics.spcfw import WaterReference
from physics.units import KB_EV_PER_K
from selection_metrics import minimum_image

STEPS = 200
STARTS = (0, 20000)
CHECKPOINTS = (20, 40, 100, 200)
ARMS = ('full_neural', 'neural_q_reference_v', 'reference_q_neural_v')


def reference_step(calc, q, v, interval, horizon_steps):
    return calc.short_trajectory(q, v, dt_fs=interval, steps=horizon_steps)


def partition(q, v, masses, molecules, cell):
    parts = mode_parts(q, v, masses, molecules, cell)
    ke = mode_ke(parts, masses)
    total = ke['total']
    temperature = 2.0 * total / ((3 * len(masses) - 3) * KB_EV_PER_K)
    return dict(
        translation_eV=ke['translation'], rotation_eV=ke['rotation'],
        internal_eV=ke['internal'], total_KE_eV=total,
        temperature_K=float(temperature))


def errors(q, v, q_ref, v_ref, masses, cell):
    q_err = minimum_image(
        torch.as_tensor(q - q_ref, dtype=torch.float64),
        torch.as_tensor(cell, dtype=torch.float64)).numpy()
    return dict(
        position_rms_A=float(np.sqrt(np.mean(q_err ** 2))),
        position_mass_weighted_rms_A=float(np.sqrt(
            np.sum(masses[:, None] * q_err ** 2) / masses.sum())),
        velocity_rms_A_fs=float(np.sqrt(np.mean((v - v_ref) ** 2))),
        velocity_mass_weighted_rms_A_fs=float(np.sqrt(
            np.sum(masses[:, None] * (v - v_ref) ** 2) / masses.sum())),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--models', nargs='+',
                        default=['r3_original', 'mw_best'])
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--out', type=Path,
                        default=EXPERIMENT / 'diagnosis' / 'gate_c_results.json')
    args = parser.parse_args()
    with h5py.File(WATER_RAW) as raw:
        interval = float(raw.attrs['output_interval_fs'])
        horizon_steps = int(round(5.0 / interval))
        cell = np.asarray(raw['cell_A'][0], dtype=np.float64)
        z = np.asarray(raw['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(raw['masses_u'][:], dtype=np.float64)
        molecules = np.asarray(raw['molecule_ids'][:], dtype=np.int64)
        starts = [load_state(raw, frame) for frame in STARTS]
    result = dict(
        definition=dict(
            source=str(WATER_RAW), starts=list(STARTS),
            steps=args.steps, horizon_fs=5.0,
            arms=list(ARMS),
            checkpoints_steps=list(CHECKPOINTS),
            note='mixed arms are interventions, not physical MD trajectories'),
        models={})
    calc = WaterReference(str(WATER_TOPOLOGY), cell, z)
    try:
        reference_trajectories = []
        for start_index, (q, v) in enumerate(starts):
            print('reference trajectory', start_index, flush=True)
            q_cur, v_cur = q.copy(), v.copy()
            frames = []
            for step in range(args.steps + 1):
                frames.append(dict(step=step, q=q_cur.copy(), v=v_cur.copy(),
                                   partition=partition(
                                       q_cur, v_cur, masses, molecules, cell)))
                if step == args.steps:
                    break
                q_cur, v_cur = reference_step(
                    calc, q_cur, v_cur, interval, horizon_steps)
            reference_trajectories.append(frames)
        for model_name in args.models:
            entry = load_one_model(model_name, args.device)
            model_result = dict(
                checkpoint=entry['path'], sha256=entry['sha256'],
                kind=entry['kind'], starts=[])
            for start_index, (q0, v0) in enumerate(starts):
                ref_frames = reference_trajectories[start_index]
                start_record = dict(start=int(STARTS[start_index]), arms={})
                for arm in ARMS:
                    print(model_name, 'start', start_index, arm, flush=True)
                    q_cur, v_cur = q0.copy(), v0.copy()
                    rows = []
                    for step in range(args.steps + 1):
                        ref = ref_frames[step]
                        rows.append(dict(
                            step=step,
                            partition=partition(q_cur, v_cur, masses,
                                                molecules, cell),
                            errors=errors(q_cur, v_cur, ref['q'], ref['v'],
                                          masses, cell)))
                        if step == args.steps:
                            break
                        q_model, v_model = model_step(
                            entry, q_cur, v_cur, cell, z, masses, args.device)
                        if arm == 'full_neural':
                            q_cur, v_cur = q_model, v_model
                        else:
                            q_ref, v_ref = reference_step(
                                calc, q_cur, v_cur, interval, horizon_steps)
                            if arm == 'neural_q_reference_v':
                                q_cur, v_cur = q_model, v_ref
                            elif arm == 'reference_q_neural_v':
                                q_cur, v_cur = q_ref, v_model
                            else:
                                raise ValueError(arm)
                    summary = {str(k): rows[k] for k in CHECKPOINTS
                               if k < len(rows)}
                    start_record['arms'][arm] = dict(
                        rows=rows, summary=summary)
                model_result['starts'].append(start_record)
            result['models'][model_name] = model_result
            del entry
            torch.cuda.empty_cache()
    finally:
        calc.close()
    write_json(args.out, result)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
