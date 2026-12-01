"""Engineering verification for the bounded DSRT."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from bounded_dsrt import BoundedDSRTUpgrade, smooth_saturate
from dsrt_upgrade import DSRTUpgrade
from water_mid_data import PeriodicGraphBuilder, _graph

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_bounded_20261130'
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
CKPT = BASE / 'training/random_dynamic/milestone_50000.pt'
CAL = EXP / 'data/train_calibration.json'
TRAIN = BASE / 'data/train.pt'
VAL = BASE / 'data/val.pt'


def load_models(device):
    torch.set_default_dtype(torch.float64)
    cal = json.loads(CAL.read_text())
    saved = torch.load(CKPT, map_location='cpu', weights_only=False)
    bounded = BoundedDSRTUpgrade(
        config=saved['config'], rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist(),
        relation_b=cal['relation']['b'], delta_b=cal['delta_w']['b'])
    missing, unexpected = bounded.load_state_dict(saved['model'], strict=False)
    unbounded = DSRTUpgrade(
        config=saved['config'], rms_targets=saved['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(saved['mid_scales'][0]),
        mid_vel_scale=float(saved['mid_scales'][1]),
        relation_mean=saved['relation_mean'].tolist(),
        relation_std=saved['relation_std'].tolist())
    unbounded.load_state_dict(saved['model'])
    bounded.to(device).eval(); unbounded.to(device).eval()
    return bounded, unbounded, saved, cal, missing, unexpected


def rotated(graph, Q, builder):
    q = graph.pos.cpu().numpy(); v = graph.velocities.cpu().numpy()
    dq = graph.displacements.cpu().numpy(); vf = graph.update_velocities.cpu().numpy()
    mdq = graph.mid_displacements.cpu().numpy(); mvf = graph.mid_update_velocities.cpu().numpy()
    cell = graph.cell.cpu().numpy()
    z = graph.atomic_numbers.reshape(-1).cpu().numpy()
    masses = graph.atomic_masses.reshape(-1).cpu().numpy()
    return _graph(q @ Q.T, v @ Q.T, dq @ Q.T, vf @ Q.T, mdq @ Q.T, mvf @ Q.T,
                  cell @ Q.T, z, masses, builder)


def main():
    device = torch.device('cuda')
    bounded, unbounded, saved, cal, missing, unexpected = load_models(device)
    builder = PeriodicGraphBuilder(6.0)
    train = torch.load(TRAIN, map_location='cpu', weights_only=False)[:64]
    val = torch.load(VAL, map_location='cpu', weights_only=False)[:64]
    out = {'bounded_state_missing_keys': missing,
           'bounded_state_unexpected_keys': unexpected}
    rms = saved['rms_targets']

    def max_diff(graphs, model_a, model_b, chunk=4):
        md = 0.0
        with torch.no_grad():
            for i in range(0, len(graphs), chunk):
                batch = Batch.from_data_list(
                    [g.to(device) for g in graphs[i:i + chunk]])
                a = model_a(batch.clone()); b = model_b(batch.clone())
                md = max(md, float((a.target - b.target).abs().max()))
        return md
    out['train_nominal_max_abs_normalized'] = max_diff(
        train, unbounded, bounded)
    out['val_nominal_max_abs_normalized'] = max_diff(
        val, unbounded, bounded)
    out['train_nominal_disp_max_A'] = out['train_nominal_max_abs_normalized'] * float(rms[0])
    out['train_nominal_vel_max_A_fs'] = out['train_nominal_max_abs_normalized'] * float(rms[1])
    # Saturation function properties.
    b = torch.tensor([4.0, 78.0], dtype=torch.float64, device=device)
    x = torch.tensor([-100.0, -4.0, -1.0, 0.0, 1.0, 4.0, 100.0],
                     dtype=torch.float64, device=device)
    sat = smooth_saturate(x, b[0])
    out['saturation_identity_inside'] = float(
        (sat[1:6] - x[1:6]).abs().max())
    out['saturation_bound'] = float(sat.abs().max())
    out['saturation_bound_2b'] = 8.0
    out['saturation_odd'] = float((sat + smooth_saturate(-x, b[0])).abs().max())
    # O(3), translation, PBC, permutation.
    rng = np.random.default_rng(20261130)
    A = rng.normal(size=(3, 3)); Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    Q = Q.T
    graph = train[0]
    with torch.no_grad():
        base = bounded(graph.to(device).clone())
        rot = bounded(rotated(graph, Q, builder).to(device))
    dq = base.target[:, :3].cpu().numpy() * rms[0].item()
    dv = base.target[:, 3:].cpu().numpy() * rms[1].item()
    dqr = rot.target[:, :3].cpu().numpy() * rms[0].item()
    dvr = rot.target[:, 3:].cpu().numpy() * rms[1].item()
    out['o3_disp_rms'] = float(np.sqrt(np.mean((dq @ Q.T - dqr) ** 2)))
    out['o3_vel_rms'] = float(np.sqrt(np.mean((dv @ Q.T - dvr) ** 2)))
    q = graph.pos.cpu().numpy(); v = graph.velocities.cpu().numpy()
    dq0 = graph.displacements.cpu().numpy(); vf0 = graph.update_velocities.cpu().numpy()
    mdq0 = graph.mid_displacements.cpu().numpy(); mvf0 = graph.mid_update_velocities.cpu().numpy()
    cell = graph.cell.cpu().numpy(); z = graph.atomic_numbers.reshape(-1).cpu().numpy()
    masses = graph.atomic_masses.reshape(-1).cpu().numpy()
    shift = np.array([0.13, -0.07, 0.11])
    with torch.no_grad():
        trans = bounded(_graph(q + shift, v, dq0, vf0, mdq0, mvf0, cell, z,
                               masses, builder).to(device))
        reimg = bounded(_graph(q + cell[0], v, dq0, vf0, mdq0, mvf0, cell, z,
                               masses, builder).to(device))
    out['translation_max_abs'] = float((trans.target - base.target).abs().max())
    out['pbc_reimage_max_abs'] = float((reimg.target - base.target).abs().max())
    perm = rng.permutation(len(z))
    with torch.no_grad():
        pg = bounded(_graph(q[perm], v[perm], dq0[perm], vf0[perm],
                            mdq0[perm], mvf0[perm], cell, z[perm],
                            masses[perm], builder).to(device))
    out['permutation_max_abs'] = float(
        (pg.target - base.target[perm]).abs().max())
    # Zero dynamic correction.
    with torch.no_grad():
        for kernel in bounded.dynamic_kernels:
            kernel.delta_w[-1].weight.zero_(); kernel.delta_w[-1].bias.zero_()
            kernel.alpha[-1].weight.zero_(); kernel.alpha[-1].bias.zero_()
        pair = Batch.from_data_list([g.to(device) for g in train[:2]])
        bounded.mode = 'dynamic'
        zero = bounded(pair.clone())
        bounded.mode = 'reference'
        ref = bounded(pair.clone())
    out['zero_correction_max_abs'] = float((zero.target - ref.target).abs().max())
    # Restore and gradient check.
    bounded.load_state_dict(saved['model'], strict=False)
    bounded.mode = 'dynamic'; bounded.train()
    pair = Batch.from_data_list([g.to(device) for g in train[:2]])
    loss = bounded(pair.clone()).target.square().mean()
    loss.backward()
    grads = {}
    for name, p in bounded.named_parameters():
        if name.startswith(('relation_encoder', 'mid_compress', 'mid_readout',
                            'dynamic_kernels')):
            grads[name] = None if p.grad is None else float(p.grad.abs().mean())
    out['gradient_finite'] = all(
        v is None or np.isfinite(v) for v in grads.values())
    out['gradient_nonzero'] = sum(
        1 for v in grads.values() if v not in (None, 0.0))
    # Output physical-unit diagnostics.
    bounded.eval(); bounded.collect_diagnostics = True
    with torch.no_grad():
        bounded(graph.to(device).clone())
    diag = bounded.last_diagnostics
    out['output_disp_absmax_normalized'] = diag['output_disp_absmax_normalized']
    out['output_disp_absmax_A'] = diag['output_disp_absmax_A']
    out['output_vel_absmax_normalized'] = diag['output_vel_absmax_normalized']
    out['output_vel_absmax_A_fs'] = diag['output_vel_absmax_A_fs']
    out['output_disp_scale'] = float(rms[0])
    out['output_vel_scale'] = float(rms[1])
    # Cutoff.
    rr = torch.tensor([0.0, 5.0, 5.99, 6.0, 6.1], dtype=torch.float64)
    out['cutoff_values'] = bounded.cutoff(rr).tolist()
    out['relation_b'] = cal['relation']['b']
    out['delta_b_shape'] = list(bounded.delta_b.shape)
    out['status'] = 'pass' if (
        out['train_nominal_max_abs_normalized'] < 1e-12
        and out['saturation_identity_inside'] < 1e-12
        and out['saturation_odd'] < 1e-12
        and out['o3_disp_rms'] < 1e-6 and out['o3_vel_rms'] < 1e-6
        and out['translation_max_abs'] < 1e-5
        and out['pbc_reimage_max_abs'] < 1e-10
        and out['permutation_max_abs'] < 1e-10
        and out['zero_correction_max_abs'] < 1e-12
        and out['gradient_finite'] and out['gradient_nonzero'] > 0
    ) else 'fail'
    (EXP / 'tests').mkdir(exist_ok=True)
    (EXP / 'tests/results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
