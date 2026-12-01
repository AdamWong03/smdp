"""Replay archived failure states with unbounded, bounded, and static models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from bounded_dsrt import BoundedDSRTUpgrade
from rollout_dsrt import load_model, make_graph, wrap_positions
from dsrt_upgrade import DSRTUpgrade
from periodic import PeriodicGraphBuilder

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_bounded_20261130'
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
VAL = Path('/data1/wyd/research/foundation_mlip_adaptation/data/'
           'smdp_reference_md_v1/water/raw_nve/val_04/trajectory.h5')
CAL = EXP / 'data/train_calibration.json'
CUTOFF = 6.0


def load_bounded(ckpt, device):
    cal = json.loads(CAL.read_text())
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    torch.set_default_dtype(torch.float64)
    model = BoundedDSRTUpgrade(
        config=saved['config'], rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist(),
        relation_b=cal['relation']['b'], delta_b=cal['delta_w']['b'])
    model.load_state_dict(saved['model'], strict=False)
    model.mode = 'dynamic'
    model.to(device).eval()
    return model


def min_image(a, b, cell):
    delta = a - b
    frac = delta @ np.linalg.inv(cell)
    frac -= np.rint(frac)
    return frac @ cell


def evaluate(model, q, v, cell, z, masses, builder, device,
             ref_mid=None, ref_final=None):
    if getattr(model, 'collect_diagnostics', False):
        model.last_diagnostics = {}
    if getattr(model, 'collect_saturation', False):
        model.last_saturation = {}
    graph = make_graph(q, v, cell, z, masses, builder, device)
    with torch.no_grad():
        out = model(graph)
    rms = model.rms_targets.detach().cpu().numpy()
    dq = out.target[:, :3].cpu().numpy() * rms[0]
    dv = out.target[:, 3:].cpu().numpy() * rms[1]
    qw = wrap_positions(q, cell)
    pred = wrap_positions(q + dq, cell)
    result = dict(
        disp_absmax_A=float(np.abs(dq).max()),
        vel_absmax_A_fs=float(np.abs(dv).max()),
        disp_rms_A=float(np.sqrt(np.mean(dq ** 2))),
        vel_rms_A_fs=float(np.sqrt(np.mean(dv ** 2))),
    )
    if model.last_diagnostics:
        for key in [
                'block1_node_rms', 'block2_node_rms', 'block3_node_rms_after',
                'block4_node_rms_after', 'relation_standardized_absmax_pre',
                'relation_standardized_absmax', 'relation_saturation_fraction',
                'mid_disp_absmax', 'mid_vel_absmax',
                'block3_delta_raw_absmax', 'block3_delta_absmax',
                'block4_delta_raw_absmax', 'block4_delta_absmax',
                'output_disp_absmax_A', 'output_vel_absmax_A_fs']:
            if key in model.last_diagnostics:
                result[key] = model.last_diagnostics[key]
        result['saturation'] = getattr(model, 'last_saturation', {})
    if hasattr(out, 'mid_displacements'):
        mid = out.mid_displacements.cpu().numpy()
        result['mid_disp_absmax_A'] = float(np.abs(mid).max())
        if ref_mid is not None:
            predm = wrap_positions(q + mid, cell)
            result['midpoint_pos_rmse_A'] = float(np.sqrt(np.mean(
                min_image(predm, ref_mid, cell) ** 2)))
    if ref_final is not None:
        result['final_pos_rmse_A'] = float(np.sqrt(np.mean(
            min_image(pred, ref_final, cell) ** 2)))
    return result, (qw, pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path,
                        default=EXP / 'diagnosis/failure_replay.json')
    args = parser.parse_args()
    device = torch.device(args.device)
    builder = PeriodicGraphBuilder(CUTOFF)
    cal = json.loads(CAL.read_text())
    cases = [
        dict(tag='dynamic25k_nve_f0',
             ckpt=BASE / 'training/random_dynamic/best_25k.pt',
             traj=BASE / 'screens/dynamic_nve20ps_f0/trajectory.h5',
             ref_start=0, ref_available=True),
        dict(tag='dynamic25k_nve_f20000',
             ckpt=BASE / 'training/random_dynamic/best_25k.pt',
             traj=BASE / 'screens/dynamic_nve20ps_f20000/trajectory.h5',
             ref_start=20000, ref_available=True),
        dict(tag='dynamic50k_nvt_f0',
             ckpt=BASE / 'training/random_dynamic/milestone_50000.pt',
             traj=BASE / 'screens/dynamic50k_nvt100ps_f0/trajectory.h5',
             ref_start=0, ref_available=False),
    ]
    with h5py.File(VAL) as ref:
        ref_pos = np.asarray(ref['positions_wrapped_A'], dtype=np.float64)
        ref_cell = np.asarray(ref['cell_A'][0], dtype=np.float64)
        z = np.asarray(ref['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(ref['masses_u'][:], dtype=np.float64)
    result = dict(calibration=str(CAL),
                  calibration_sha256=hashlib.sha256(CAL.read_bytes()).hexdigest(),
                  relation_b=cal['relation']['b'],
                  delta_b=cal['delta_w']['b'], cases={})
    for case in cases:
        with h5py.File(case['traj']) as handle:
            n = int(handle.attrs['completed_steps'])
            q = np.asarray(handle['positions'][n], dtype=np.float64)
            v = np.asarray(handle['velocities'][n], dtype=np.float64)
            cell_raw = np.asarray(handle['cell'], dtype=np.float64)
            cell = cell_raw if cell_raw.shape == (3, 3) else cell_raw[0]
        ref_mid = ref_final = None
        if case['ref_available']:
            mid_index = case['ref_start'] + n * 10 + 5
            final_index = case['ref_start'] + (n + 1) * 10
            if final_index < len(ref_pos):
                ref_mid = ref_pos[mid_index]
                ref_final = ref_pos[final_index]
        print(case['tag'], 'frame', n, 'T',
              float(np.sum(masses[:, None] * v ** 2)), flush=True)
        unbounded, _ = load_model(case['ckpt'], device)
        unbounded.collect_diagnostics = True
        bounded = load_bounded(case['ckpt'], device)
        bounded.collect_diagnostics = True
        bounded.collect_saturation = True
        with torch.no_grad():
            unbounded.mode = 'dynamic'
            u, _ = evaluate(unbounded, q, v, cell, z, masses, builder, device,
                            ref_mid, ref_final)
            b, _ = evaluate(bounded, q, v, cell, z, masses, builder, device,
                            ref_mid, ref_final)
            bounded.mode = 'reference'
            s, _ = evaluate(bounded, q, v, cell, z, masses, builder, device,
                            ref_mid, ref_final)
        result['cases'][case['tag']] = dict(
            checkpoint=str(case['ckpt']),
            checkpoint_sha256=hashlib.sha256(case['ckpt'].read_bytes()).hexdigest(),
            trajectory=str(case['traj']), frame=n,
            reference_successor=bool(ref_final is not None),
            unbounded=u, bounded=b, dynamic_disabled=s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
