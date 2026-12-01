"""Autonomous rollout for the DSRT dynamic-relation upgrade.

Raw NVE or standard CSVR NVT. No reference potential or force is evaluated
during propagation. This is the same 5 fs endpoint protocol used for the
project's physical screens, adapted to the 6 A TrajCast-style graph.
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
from torch_geometric.data import Batch

from bounded_dsrt import BoundedDSRTUpgrade
from periodic import PeriodicGraphBuilder
from physics.units import KB_EV_PER_K, KINETIC_TO_EV
from trajcast.data.atomic_graph import AtomicGraph
from rollout_relational import CSVR

CUTOFF = 6.0
SPECIES = {1: 0, 8: 1}


def temperature(velocities, masses):
    return KINETIC_TO_EV * np.sum(masses[:, None] * velocities**2) / (
        (3 * len(masses) - 3) * KB_EV_PER_K)


def wrap_positions(q, cell):
    fractional = q @ np.linalg.inv(cell)
    return (fractional - np.floor(fractional)) @ cell


def make_graph(q, v, cell, z, masses, builder, device):
    qw = wrap_positions(q, cell)
    edges, shifts = builder.one(qw, cell)
    edge_index = np.stack([edges[1], edges[0]])
    graph = AtomicGraph(
        pos=torch.tensor(qw, dtype=torch.float64),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        shifts=torch.tensor(shifts, dtype=torch.float64),
        cell=torch.tensor(cell, dtype=torch.float64),
        pbc=torch.tensor([True, True, True]),
        atomic_numbers=torch.tensor(z, dtype=torch.long).reshape(-1, 1),
        atomic_masses=torch.tensor(masses, dtype=torch.float64).reshape(-1, 1),
        total_mass=torch.tensor(masses.sum(), dtype=torch.float64),
        velocities=torch.tensor(v, dtype=torch.float64),
        atom_types=torch.tensor([SPECIES[int(x)] for x in z], dtype=torch.long).reshape(-1, 1),
        cutoff_radius=CUTOFF,
    ).to(device)
    return graph


def load_model(checkpoint, device, calibration):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cal = json.loads(Path(calibration).read_text())
    torch.set_default_dtype(torch.float64)
    model = BoundedDSRTUpgrade(
        config=saved['config'],
        rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist(),
        relation_b=cal['relation']['b'], delta_b=cal['delta_w']['b'],
    )
    model.load_state_dict(saved['model'], strict=False)
    model.mode = saved.get('mode', 'dynamic')
    model.to(device).eval()
    return model, saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--initial-frame', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ensemble', choices=['nve', 'nvt'], required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--thermalization-steps', type=int, default=0)
    parser.add_argument('--thermostat-metadata', type=Path)
    parser.add_argument('--seed', type=int, default=20261129)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--execution-note', default='bounded DSRT physical screen')
    parser.add_argument('--calibration', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    model, saved = load_model(args.checkpoint, device, args.calibration)
    with h5py.File(args.initial, 'r') as source:
        q = np.asarray(source['positions_unwrapped_A'][args.initial_frame], dtype=np.float64)
        v = np.asarray(source['velocities_A_per_fs'][args.initial_frame], dtype=np.float64)
        cell = np.asarray(source['cell_A'][args.initial_frame], dtype=np.float64)
        z = np.asarray(source['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(source['masses_u'][:], dtype=np.float64)
        molecules = np.asarray(source['molecule_ids'][:], dtype=np.int64)
    dt = 5.0
    thermostat = None
    thermostat_metadata = {}
    if args.ensemble == 'nvt':
        if args.thermostat_metadata is None:
            raise ValueError('NVT requires --thermostat-metadata')
        thermostat_metadata = json.loads(args.thermostat_metadata.read_text())
        if thermostat_metadata['ensemble'] != 'NVT-CSVR':
            raise ValueError('Expected NVT-CSVR')
        thermostat = CSVR(masses, dt, float(thermostat_metadata['thermostat_tau_fs']),
                          args.seed)
    builder = PeriodicGraphBuilder(CUTOFF)
    total = args.thermalization_steps + args.steps
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed, failure = 0, None
    start = time.perf_counter()
    model_seconds = 0.0
    with h5py.File(args.output, 'x') as output:
        output.attrs.update(
            ensemble=args.ensemble, timestep_fs=dt, requested_steps=args.steps,
            thermalization_steps=args.thermalization_steps, completed_steps=0,
            stable=False, failure_reason='', checkpoint=str(args.checkpoint),
            checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            seed=args.seed, initial_trajectory=str(args.initial),
            initial_frame=args.initial_frame,
            reference_forces_used_during_propagation=False,
            execution_note=args.execution_note)
        for key, value in [('cell', cell), ('atomic_numbers', z),
                           ('masses_u', masses), ('molecule_ids', molecules)]:
            output[key] = value
        shape = (total + 1, len(z), 3)
        positions = output.create_dataset('positions', shape, dtype='f8',
                                          chunks=(min(128, total + 1), len(z), 3), compression='lzf')
        velocities = output.create_dataset('velocities', shape, dtype='f8',
                                           chunks=(min(128, total + 1), len(z), 3), compression='lzf')
        scalars = {name: output.create_dataset(name, (total + 1,), dtype='f8')
                   for name in ['time_fs', 'temperature_K',
                                'pre_thermostat_temperature_K',
                                'thermostat_alpha', 'minimum_distance_A']}
        positions[0], velocities[0] = q, v
        scalars['temperature_K'][0] = scalars['pre_thermostat_temperature_K'][0] = temperature(v, masses)
        scalars['thermostat_alpha'][0] = 1.0
        try:
            for index in range(1, total + 1):
                tic = time.perf_counter()
                graph = make_graph(q, v, cell, z, masses, builder, device)
                with torch.no_grad():
                    out = model(graph)
                rms = model.rms_targets.detach().cpu().numpy()
                dq = out.target[:, :3].cpu().numpy() * rms[0]
                vn = out.target[:, 3:].cpu().numpy() * rms[1]
                q = q + dq
                v = vn
                model_seconds += time.perf_counter() - tic
                pre = temperature(v, masses)
                qw = wrap_positions(q, cell)
                edges, shifts = builder.one(qw, cell)
                minimum = float(np.linalg.norm(
                    qw[edges[0]] + shifts - qw[edges[1]], axis=1).min())
                if not np.isfinite(q).all() or not np.isfinite(v).all():
                    raise FloatingPointError('non-finite predicted state')
                if minimum < 0.65 or pre > 3000 or pre < 1:
                    raise RuntimeError(f'physical safety stop: min={minimum}, preT={pre}')
                alpha = 1.0
                if thermostat is not None:
                    v, alpha = thermostat(v)
                post = temperature(v, masses)
                positions[index], velocities[index] = q, v
                scalars['time_fs'][index] = index * dt
                scalars['pre_thermostat_temperature_K'][index] = pre
                scalars['temperature_K'][index] = post
                scalars['thermostat_alpha'][index] = alpha
                scalars['minimum_distance_A'][index] = minimum
                completed = index
                output.attrs['completed_steps'] = index
                if index % 1000 == 0:
                    output.flush()
                    print(json.dumps(dict(step=index, total=total,
                                          temperature_K=post,
                                          minimum_A=minimum,
                                          elapsed_s=time.perf_counter()-start)),
                          flush=True)
        except Exception as error:
            failure = f'{type(error).__name__}: {error}'
        output.attrs.update(stable=failure is None, failure_reason=failure or '')
        output.flush()
    elapsed = time.perf_counter() - start
    result = dict(
        completed_steps=completed, requested_steps=args.steps,
        production_steps=max(0, completed - args.thermalization_steps),
        simulated_ps=completed * dt / 1000,
        simulated_ns=completed * dt / 1e6,
        production_ps=max(0, completed - args.thermalization_steps) * dt / 1000,
        production_ns=max(0, completed - args.thermalization_steps) * dt / 1e6,
        stable=failure is None, failure_reason=failure,
        elapsed_seconds=elapsed, model_and_graph_seconds=model_seconds,
        ns_day_end_to_end=(completed * dt / 1e6) / (elapsed / 86400),
        production_ns_day=((max(0, completed - args.thermalization_steps) * dt / 1e6)
                           / (elapsed / 86400)),
        throughput_units='ns/day; simulated fs converted to ns with 1e6',
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        execution_note=args.execution_note,
    )
    args.output.with_suffix('.summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    if failure:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
