"""Gate B reference generation: genuine 5 fs successors of perturbed states."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from momentum_common import (EXPERIMENT, MODES, WATER_RAW, WATER_TOPOLOGY,
                             load_state, perturbation_metrics,
                             random_perturbations, sample_blocks,
                             train_velocity_rms, write_json)
from physics.spcfw import WaterReference

AMPLITUDES = (0.02, 0.05)
SIGNS = (1, -1)


def thermal_rms():
    path = EXPERIMENT / 'diagnosis' / 'thermal_velocity.json'
    if path.exists():
        return json.loads(path.read_text())
    value = train_velocity_rms()
    write_json(path, value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path,
                        default=EXPERIMENT / 'diagnosis' / 'gate_b_reference.npz')
    args = parser.parse_args()
    with h5py.File(WATER_RAW) as raw:
        n_frames = len(raw['positions_unwrapped_A'])
        states = sample_blocks(n_frames, float(raw.attrs['output_interval_fs']),
                               5.0, 8, 8, 100)
        cell = np.asarray(raw['cell_A'][0], dtype=np.float64)
        z = np.asarray(raw['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(raw['masses_u'][:], dtype=np.float64)
        molecules = np.asarray(raw['molecule_ids'][:], dtype=np.int64)
        interval = float(raw.attrs['output_interval_fs'])
        steps = int(round(5.0 / interval))
        central = [load_state(raw, s['frame']) for s in states]
        raw_successor = [load_state(raw, s['frame'] + steps) for s in states]
    velocity = thermal_rms()
    v_rms = float(velocity['mass_weighted_rms_A_fs'])
    n_atoms = len(z)
    n_states = len(states)
    directions = np.zeros((n_states, len(MODES), n_atoms, 3), dtype=np.float64)
    q0 = np.stack([item[0] for item in central])
    v0 = np.stack([item[1] for item in central])
    q1_base = np.zeros_like(q0)
    v1_base = np.zeros_like(v0)
    q1_pert = np.zeros((n_states, len(MODES), len(AMPLITUDES), len(SIGNS),
                        n_atoms, 3), dtype=np.float64)
    v1_pert = np.zeros_like(q1_pert)
    baseline_error = []
    perturbation_rms = []
    calc = WaterReference(str(WATER_TOPOLOGY), cell, z)
    try:
        for si, ((q, v), (q_raw, v_raw)) in enumerate(
                zip(central, raw_successor)):
            directions[si] = np.stack([
                random_perturbations(q, masses, molecules, cell,
                                     seed=2026112900 + si)[mode]
                for mode in MODES])
            q_base, v_base = calc.short_trajectory(q, v, dt_fs=interval,
                                                   steps=steps)
            q1_base[si] = q_base
            v1_base[si] = v_base
            baseline_error.append(dict(
                q_max=float(np.max(np.abs(q_base - q_raw))),
                v_max=float(np.max(np.abs(v_base - v_raw))),
                q_rms=float(np.sqrt(np.mean((q_base - q_raw) ** 2))),
                v_rms=float(np.sqrt(np.mean((v_base - v_raw) ** 2))),
            ))
            for mi, mode in enumerate(MODES):
                for ai, amplitude in enumerate(AMPLITUDES):
                    for gi, sign in enumerate(SIGNS):
                        v_pert = v + sign * amplitude * v_rms * directions[si, mi]
                        com = (masses[:, None] * v_pert).sum(0) / masses.sum()
                        v_pert = v_pert - com
                        metrics = perturbation_metrics(
                            q, v_pert - v, masses, molecules, cell)
                        perturbation_rms.append(dict(
                            state=si, mode=mode, amplitude=amplitude,
                            sign=sign, **metrics))
                        q_out, v_out = calc.short_trajectory(
                            q, v_pert, dt_fs=interval, steps=steps)
                        q1_pert[si, mi, ai, gi] = q_out
                        v1_pert[si, mi, ai, gi] = v_out
            if (si + 1) % 8 == 0:
                print(f'state {si+1}/{n_states}', flush=True)
    finally:
        calc.close()
    np.savez_compressed(
        args.out, frames=np.array([s['frame'] for s in states]),
        blocks=np.array([s['block'] for s in states]), q0=q0, v0=v0,
        q1_base=q1_base, v1_base=v1_base, directions=directions,
        q1_pert=q1_pert, v1_pert=v1_pert,
        amplitudes=np.array(AMPLITUDES), modes=np.array(MODES),
        masses=masses, atomic_numbers=z, molecules=molecules, cell=cell,
        v_rms=np.array([v_rms]))
    metadata = dict(
        source=str(WATER_RAW), states=n_states, blocks=8,
        states_per_block=8, modes=MODES, amplitudes=AMPLITUDES,
        signs=SIGNS, thermal_velocity=velocity,
        baseline_continuation_error=baseline_error,
        perturbation_rms=perturbation_rms,
        note='reference successors are genuine LAMMPS SPC/Fw 5 fs NVE continuations',
    )
    write_json(args.out.with_suffix('.json'), metadata)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
