"""Gate B model responses to controlled momentum perturbations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from momentum_common import (EXPERIMENT, MODES, block_stats, load_one_model,
                             mode_parts, model_step, write_json)

AMPLITUDES = (0.02, 0.05)
SIGNS = (1, -1)


def response_metrics(delta, ballistic, dv_ref, dv_model, q_ref, q_model,
                     masses, molecules, cell):
    def components(q_geom, values):
        parts = mode_parts(q_geom, values, masses, molecules, cell)
        total = float(np.sqrt(np.sum(masses[:, None] * values ** 2)
                              / masses.sum()))
        return parts, total

    ref_parts, ref_total = components(q_ref, dv_ref)
    model_parts, model_total = components(q_ref, dv_model)
    model_parts_at_model_geom, _ = components(q_model, dv_model)
    denom = float(np.sum(masses[:, None] * delta ** 2))
    proj_ref = float(np.sum(masses[:, None] * dv_ref * delta) / denom)
    proj_model = float(np.sum(masses[:, None] * dv_model * delta) / denom)
    dev_ref = dv_ref - ballistic
    dev_model = dv_model - ballistic
    dev_ref_norm = float(np.sqrt(np.sum(
        masses[:, None] * dev_ref ** 2) / masses.sum()))
    dev_model_norm = float(np.sqrt(np.sum(
        masses[:, None] * dev_model ** 2) / masses.sum()))
    dev_error = float(np.sqrt(np.sum(
        masses[:, None] * (dev_model - dev_ref) ** 2) / masses.sum()))
    result = dict(
        projection_reference=proj_ref,
        projection_model=proj_model,
        gain=(proj_model / proj_ref if abs(proj_ref) > 1e-14 else None),
        response_norm_reference=ref_total,
        response_norm_model=model_total,
        full_vector_error=(float(np.sqrt(np.sum(
            masses[:, None] * (dv_model - dv_ref) ** 2) / masses.sum())
            / max(ref_total, 1e-14))),
        deviation_norm_reference=dev_ref_norm,
        deviation_norm_model=dev_model_norm,
        deviation_error_ratio=(dev_error / max(dev_ref_norm, 1e-14)),
        components_reference={},
        components_model={},
        transfer_reference={},
        transfer_model={},
        geometry_delta_components={},
    )
    for mode in MODES:
        ref_rms = float(np.sqrt(np.sum(
            masses[:, None] * ref_parts[mode] ** 2) / masses.sum()))
        model_rms = float(np.sqrt(np.sum(
            masses[:, None] * model_parts[mode] ** 2) / masses.sum()))
        model_geom_rms = float(np.sqrt(np.sum(
            masses[:, None] * model_parts_at_model_geom[mode] ** 2)
            / masses.sum()))
        result['components_reference'][mode] = ref_rms
        result['components_model'][mode] = model_rms
        result['transfer_reference'][mode] = ref_rms / max(ref_total, 1e-14)
        result['transfer_model'][mode] = model_rms / max(model_total, 1e-14)
        result['geometry_delta_components'][mode] = model_geom_rms - model_rms
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--models', nargs='+', default=[
        'r3_original', 'mw_best', 'mw_best_energy', 'trajcast'])
    parser.add_argument('--reference', type=Path,
                        default=EXPERIMENT / 'diagnosis' / 'gate_b_reference.npz')
    args = parser.parse_args()
    data = np.load(args.reference)
    q0 = data['q0']; v0 = data['v0']
    q1_base = data['q1_base']; v1_base = data['v1_base']
    directions = data['directions']
    q1_pert = data['q1_pert']; v1_pert = data['v1_pert']
    amplitudes = [float(x) for x in data['amplitudes']]
    modes = [str(x) for x in data['modes']]
    masses = data['masses']; molecules = data['molecules']
    cell = data['cell']; v_rms = float(data['v_rms'][0])
    blocks = data['blocks']
    for model_name in args.models:
        entry = load_one_model(model_name, args.device)
        per_case = []
        for si in range(len(q0)):
            qm_base, vm_base = model_step(
                entry, q0[si], v0[si], cell, data['atomic_numbers'],
                masses, args.device)
            for mi, mode in enumerate(modes):
                for ai, amplitude in enumerate(amplitudes):
                    model_values = []
                    ref_values = []
                    for gi, sign in enumerate(SIGNS):
                        v_pert = v0[si] + sign * amplitude * v_rms * directions[si, mi]
                        v_pert = v_pert - (
                            masses[:, None] * v_pert).sum(0) / masses.sum()
                        qm, vm = model_step(
                            entry, q0[si], v_pert, cell,
                            data['atomic_numbers'], masses, args.device)
                        model_values.append(vm)
                        ref_values.append(v1_pert[si, mi, ai, gi])
                    dv_model = 0.5 * (model_values[0] - model_values[1])
                    dv_ref = 0.5 * (ref_values[0] - ref_values[1])
                    ballistic = amplitude * v_rms * directions[si, mi]
                    metrics = response_metrics(
                        directions[si, mi], ballistic, dv_ref, dv_model,
                        q1_base[si], qm_base, masses, molecules, cell)
                    metrics.update(
                        state=int(si), block=int(blocks[si]), mode=mode,
                        amplitude=amplitude)
                    per_case.append(metrics)
            if (si + 1) % 16 == 0:
                print(model_name, si + 1, '/', len(q0), flush=True)
        result = dict(
            model=model_name, checkpoint=entry['path'],
            sha256=entry['sha256'], kind=entry['kind'],
            amplitudes=amplitudes, modes=modes, cases=per_case,
            summary={})
        for mode in modes:
            result['summary'][mode] = {}
            for amplitude in amplitudes:
                rows = [row for row in per_case
                        if row['mode'] == mode
                        and abs(row['amplitude'] - amplitude) < 1e-12]
                ids = np.array([row['block'] for row in rows])
                result['summary'][mode][f'{amplitude:g}'] = {
                    'gain': block_stats(
                        [row['gain'] for row in rows
                         if row['gain'] is not None], ids),
                    'full_vector_error': block_stats(
                        [row['full_vector_error'] for row in rows], ids),
                    'response_norm_reference': block_stats(
                        [row['response_norm_reference'] for row in rows], ids),
                    'response_norm_model': block_stats(
                        [row['response_norm_model'] for row in rows], ids),
                    'deviation_norm_reference': block_stats(
                        [row['deviation_norm_reference'] for row in rows], ids),
                    'deviation_norm_model': block_stats(
                        [row['deviation_norm_model'] for row in rows], ids),
                    'deviation_error_ratio': block_stats(
                        [row['deviation_error_ratio'] for row in rows], ids),
                }
                for submode in modes:
                    result['summary'][mode][f'{amplitude:g}'][
                        f'transfer_reference_{submode}'] = block_stats(
                            [row['transfer_reference'][submode] for row in rows],
                            ids)
                    result['summary'][mode][f'{amplitude:g}'][
                        f'transfer_model_{submode}'] = block_stats(
                            [row['transfer_model'][submode] for row in rows],
                            ids)
                    result['summary'][mode][f'{amplitude:g}'][
                        f'geometry_delta_{submode}'] = block_stats(
                            [row['geometry_delta_components'][submode]
                             for row in rows], ids)
        # Amplitude dependence per state/mode.
        dependence = []
        for si in range(len(q0)):
            for mode in modes:
                a = next(row for row in per_case if row['state'] == si
                         and row['mode'] == mode
                         and abs(row['amplitude'] - amplitudes[0]) < 1e-12)
                b = next(row for row in per_case if row['state'] == si
                         and row['mode'] == mode
                         and abs(row['amplitude'] - amplitudes[1]) < 1e-12)
                dependence.append(dict(
                    state=si, block=int(blocks[si]), mode=mode,
                    gain_ratio=(b['gain'] / a['gain']
                                if a['gain'] not in (None, 0) else None),
                    response_ratio=(b['response_norm_model']
                                    / max(a['response_norm_model'], 1e-14)),
                ))
        result['amplitude_dependence'] = dependence
        out = EXPERIMENT / 'diagnosis' / f'gate_b_{model_name}.json'
        write_json(out, result)
        print('wrote', out, flush=True)
        del entry
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
