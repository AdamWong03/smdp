"""Mechanism gate A: same-state motion-resolved kinetic-error decomposition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from momentum_common import (EXPERIMENT, MODES, WATER_RAW, block_stats,
                             kinetic_error_terms, load_one_model, load_state,
                             model_step, sample_blocks, write_json)


def aggregate(values, block_ids):
    return block_stats(values, block_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--states', type=int, default=64)
    parser.add_argument('--out', type=Path,
                        default=EXPERIMENT / 'diagnosis' / 'gate_a_results.json')
    args = parser.parse_args()
    if args.states != 64:
        raise ValueError('the gate is defined on 64 states')
    with h5py.File(WATER_RAW) as raw:
        n_frames = len(raw['positions_unwrapped_A'])
        states = sample_blocks(n_frames, float(raw.attrs['output_interval_fs']),
                               5.0, 8, 8, 100)
        cell = np.asarray(raw['cell_A'][0], dtype=np.float64)
        z = np.asarray(raw['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(raw['masses_u'][:], dtype=np.float64)
        molecules = np.asarray(raw['molecule_ids'][:], dtype=np.int64)
        horizon = int(round(5.0 / float(raw.attrs['output_interval_fs'])))
        central = [load_state(raw, s['frame']) for s in states]
        successor = [load_state(raw, s['frame'] + horizon) for s in states]
        block_ids = np.array([s['block'] for s in states])
    result = dict(
        definition=dict(
            source=str(WATER_RAW),
            states=len(states), blocks=8, states_per_block=8,
            horizon_fs=5.0,
            projectors='mass-weighted molecular translation/rotation/internal at reference successor geometry',
            cross_term='KINETIC_TO_EV * sum_i m_i v_ref,i . dv_i',
            quadratic_term='0.5 * KINETIC_TO_EV * sum_i m_i |dv_i|^2',
            primary_geometry='reference successor',
            uncertainty='temporal block means; states within a trajectory are not independent',
        ),
        models={})
    for name in ('r3_original', 'mw_best', 'mw_best_energy', 'trajcast'):
        entry = load_one_model(name, args.device)
        per_state = []
        for index, (state, (q, v), (q1, v1)) in enumerate(
                zip(states, central, successor)):
            qm, vm = model_step(entry, q, v, cell, z, masses, args.device)
            terms_ref = kinetic_error_terms(vm, v1, q1, masses, molecules, cell)
            terms_pred = kinetic_error_terms(vm, v1, qm, masses, molecules, cell)
            geometry = {}
            for mode in MODES + ('total',):
                geometry[mode] = dict(
                    delta_reference_eV=(
                        terms_pred[mode]['reference_eV']
                        - terms_ref[mode]['reference_eV']),
                    delta_model_eV=(
                        terms_pred[mode]['model_eV']
                        - terms_ref[mode]['model_eV']),
                    delta_direct_eV=(
                        terms_pred[mode]['direct_eV']
                        - terms_ref[mode]['direct_eV']),
                    delta_cross_eV=(
                        terms_pred[mode]['cross_eV']
                        - terms_ref[mode]['cross_eV']),
                    delta_quadratic_eV=(
                        terms_pred[mode]['quadratic_eV']
                        - terms_ref[mode]['quadratic_eV']),
                )
            per_state.append(dict(
                frame=int(state['frame']), block=int(state['block']),
                position_rmse_A=float(np.sqrt(np.mean((qm - q1) ** 2))),
                position_mass_weighted_rms_A=float(np.sqrt(
                    np.sum(masses[:, None] * (qm - q1) ** 2)
                    / masses.sum())),
                terms_reference_geometry=terms_ref,
                terms_predicted_geometry=terms_pred,
                geometry_effect=geometry,
            ))
        model_record = dict(
            checkpoint=entry['path'], sha256=entry['sha256'],
            kind=entry['kind'], horizon_fs=entry['horizon_fs'],
            per_state=per_state, summary={}, geometry_summary={},
            position_error=aggregate(
                [row['position_rmse_A'] for row in per_state], block_ids),
            position_mass_weighted_error=aggregate(
                [row['position_mass_weighted_rms_A'] for row in per_state],
                block_ids),
            identity_residual_max_eV=float(max(
                abs(row['terms_reference_geometry']['total']['identity_residual_eV'])
                for row in per_state)),
        )
        for mode in MODES + ('total',):
            model_record['summary'][mode] = {}
            for key in ('cross_eV', 'quadratic_eV', 'direct_eV',
                        'model_eV', 'reference_eV'):
                model_record['summary'][mode][key] = aggregate(
                    [row['terms_reference_geometry'][mode][key]
                     for row in per_state], block_ids)
            model_record['geometry_summary'][mode] = {}
            for key in ('delta_reference_eV', 'delta_model_eV',
                        'delta_direct_eV', 'delta_cross_eV',
                        'delta_quadratic_eV'):
                model_record['geometry_summary'][mode][key] = aggregate(
                    [row['geometry_effect'][mode][key] for row in per_state],
                    block_ids)
        result['models'][name] = model_record
        print(json.dumps(dict(model=name,
                              translation_direct=model_record['summary']['translation']['direct_eV']['block_mean'],
                              rotation_direct=model_record['summary']['rotation']['direct_eV']['block_mean'],
                              internal_direct=model_record['summary']['internal']['direct_eV']['block_mean'],
                              position_rmse=model_record['position_error']['block_mean']),
                         indent=2), flush=True)
        del entry
        torch.cuda.empty_cache()
    write_json(args.out, result)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
