"""Engineering checks for the DSRT dynamic-relation upgrade."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from dsrt_upgrade import DSRTUpgrade
from water_mid_data import PeriodicGraphBuilder, _graph, load_split, relation_stats
from trajcast.model.models import EfficientTrajCastModel

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
CHECKPOINT = ROOT / 'reference/trajcast_published_water/published_checkpoint.pt'


def make_model():
    graphs, scales = load_split('train', max_samples=2)
    stats = relation_stats(graphs, max_graphs=2)
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    torch.set_default_dtype(torch.float64)
    model = DSRTUpgrade(
        config=state['resolved_native_model_config'],
        rms_targets=state['rms_targets'].tolist(), mean_targets=[0.0, 0.0],
        mid_disp_scale=scales['midpoint_displacement_rms'],
        mid_vel_scale=scales['midpoint_velocity_rms'],
        relation_mean=stats['mean'], relation_std=stats['std'])
    report = model.load_state_dict(state['model'], strict=False)
    base = EfficientTrajCastModel(
        config=state['resolved_native_model_config'],
        predicted_fields=['displacements', 'update_velocities'],
        rms_targets=state['rms_targets'].tolist(), mean_targets=[0.0, 0.0])
    base.load_state_dict(state['model'], strict=True)
    return model, base, graphs, scales, report


def rotated_graph(graph, Q, builder):
    q = graph.pos.cpu().numpy(); v = graph.velocities.cpu().numpy()
    dq = graph.displacements.cpu().numpy(); vf = graph.update_velocities.cpu().numpy()
    mdq = graph.mid_displacements.cpu().numpy(); mvf = graph.mid_update_velocities.cpu().numpy()
    cell = graph.cell.cpu().numpy()
    z = graph.atomic_numbers.reshape(-1).cpu().numpy()
    masses = graph.atomic_masses.reshape(-1).cpu().numpy()
    return _graph(q @ Q.T, v @ Q.T, dq @ Q.T, vf @ Q.T, mdq @ Q.T, mvf @ Q.T,
                  cell @ Q.T, z, masses, builder)


def main():
    model, base, graphs, scales, report = make_model()
    device = torch.device('cuda')
    model.eval().to(device); base.eval().to(device)
    batch = Batch.from_data_list([g.to(device) for g in graphs])
    out = {}
    with torch.no_grad():
        model.mode = 'reference'; reference = model(batch.clone())
        model.mode = 'control'; control = model(batch.clone())
        model.mode = 'dynamic'; dynamic = model(batch.clone())
        official = base(batch.clone())
    out['static_equivalence_max_abs'] = float((official.target - reference.target).abs().max())
    out['control_equivalence_max_abs'] = float((official.target - control.target).abs().max())
    out['zero_dynamic_equivalence_max_abs'] = float((official.target - dynamic.target).abs().max())
    out['zero_correction_max_abs'] = float(max(
        max(float(k.delta_w[-1].weight.abs().max()),
            float(k.delta_w[-1].bias.abs().max()),
            float(k.alpha[-1].weight.abs().max()),
            float(k.alpha[-1].bias.abs().max()))
        for k in model.dynamic_kernels))
    # Gradient flow.
    model.mode = 'dynamic'; model.train()
    for kernel in model.dynamic_kernels:
        torch.nn.init.normal_(kernel.delta_w[-1].weight, std=1e-3)
        torch.nn.init.normal_(kernel.alpha[-1].weight, std=0.01)
    loss = model(batch.clone()).target.square().mean()
    loss = loss + 0.1 * model(batch.clone()).mid_displacements.square().mean()
    loss.backward()
    grads = {}
    for name, parameter in model.named_parameters():
        if name.startswith(('relation_encoder', 'mid_compress', 'mid_readout', 'dynamic_kernels')):
            grads[name] = None if parameter.grad is None else float(parameter.grad.abs().mean())
    out['gradient_flow'] = grads
    out['gradients_finite'] = all(v is None or np.isfinite(v) for v in grads.values())
    out['gradients_nonzero'] = sum(1 for v in grads.values() if v not in (None, 0.0))
    model.eval()
    # O(3), translation, PBC.
    rng = np.random.default_rng(20261129)
    A = rng.normal(size=(3, 3)); Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0: Q[:, 0] *= -1
    Q = Q.T
    graph = graphs[0]
    with torch.no_grad():
        base_out = model(graph.to(device).clone())
        rot_out = model(rotated_graph(graph, Q, PeriodicGraphBuilder(6.0)).to(device))
    dq = base_out.target[:, :3].cpu().numpy() * model.rms_targets[0].item()
    dv = base_out.target[:, 3:].cpu().numpy() * model.rms_targets[1].item()
    dq_r = rot_out.target[:, :3].cpu().numpy() * model.rms_targets[0].item()
    dv_r = rot_out.target[:, 3:].cpu().numpy() * model.rms_targets[1].item()
    out['o3_equivariance_disp_rms'] = float(np.sqrt(np.mean((dq @ Q.T - dq_r) ** 2)))
    out['o3_equivariance_vel_rms'] = float(np.sqrt(np.mean((dv @ Q.T - dv_r) ** 2)))
    # translation and cell reimaging
    q = graph.pos.cpu().numpy(); v = graph.velocities.cpu().numpy()
    dq0 = graph.displacements.cpu().numpy(); vf0 = graph.update_velocities.cpu().numpy()
    mdq0 = graph.mid_displacements.cpu().numpy(); mvf0 = graph.mid_update_velocities.cpu().numpy()
    cell = graph.cell.cpu().numpy(); z = graph.atomic_numbers.reshape(-1).cpu().numpy(); masses = graph.atomic_masses.reshape(-1).cpu().numpy()
    shift = np.array([0.13, -0.07, 0.11])
    translated = _graph(q + shift, v, dq0, vf0, mdq0, mvf0, cell, z, masses,
                        PeriodicGraphBuilder(6.0)).to(device)
    reimaged = _graph(q + cell[0], v, dq0, vf0, mdq0, mvf0, cell, z, masses,
                      PeriodicGraphBuilder(6.0)).to(device)
    with torch.no_grad():
        t_out = model(translated); p_out = model(reimaged)
    out['translation_max_abs'] = float((t_out.target - base_out.target).abs().max())
    out['pbc_reimage_max_abs'] = float((p_out.target - base_out.target).abs().max())
    # momentum and finite near-zero velocity.
    v_pred = base_out.target[:, 3:].cpu().numpy() * model.rms_targets[1].item()
    p_in = (masses[:, None] * v).sum(0)
    p_out = (masses[:, None] * v_pred).sum(0)
    out['momentum_in'] = p_in.tolist(); out['momentum_out'] = p_out.tolist()
    zero_v = v * 0.0
    zero_graph = _graph(q, zero_v, dq0, vf0, mdq0, mvf0, cell, z, masses,
                        PeriodicGraphBuilder(6.0)).to(device)
    with torch.no_grad(): zout = model(zero_graph)
    out['zero_velocity_finite'] = bool(torch.isfinite(zout.target).all())
    # cutoff
    r = torch.tensor([0.0, 5.0, 5.99, 6.0, 6.1], dtype=torch.float64)
    out['cutoff_values'] = model.cutoff(r).tolist()
    out['parameter_count'] = sum(p.numel() for p in model.parameters())
    out['new_parameter_count'] = sum(p.numel() for n, p in model.named_parameters()
                                     if n.startswith(('mid_', 'relation_', 'dynamic_')))
    out['missing_keys'] = report.missing_keys
    out['status'] = 'pass' if (
        out['static_equivalence_max_abs'] < 1e-12
        and out['zero_dynamic_equivalence_max_abs'] < 1e-12
        and out['o3_equivariance_disp_rms'] < 1e-6
        and out['o3_equivariance_vel_rms'] < 1e-6
        and out['gradients_finite'] and out['gradients_nonzero'] > 0
        and out['zero_velocity_finite']
    ) else 'fail'
    (EXP / 'tests').mkdir(exist_ok=True)
    (EXP / 'tests/results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
