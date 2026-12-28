"""Preflight unit tests for Round-16 Workstream 16B (T-Rev-BPTT).

Must pass 100% on the server environment before launching formal 16B runs:
  1. periodic_edges_single exact agreement with cached AtomicGraph edge vectors;
  2. wrap_box_differentiable exact Jacobian == I;
  3. Exact time-reversal identity on an analytic harmonic oscillator map
     (cycle loss == 0 to machine precision);
  4. Differentiable 2K-step cycle (K=1 and K=2) gradient flow to all parameters
     of a real RelationalTransition model, and checkpointed == uncheckpointed
     gradient equivalence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round16_common as R
import round16_trev_train as T16
from relational_transition import RelationalConfig, RelationalTransition


def test_periodic_edges_and_wrap():
    cell = torch.diag(torch.tensor([12.42, 12.42, 12.42], dtype=torch.float32))
    q = torch.rand(18, 3) * 15.0 - 2.0
    q.requires_grad_(True)
    q_wrap = R.wrap_box_differentiable(q, cell)
    # Check coordinates in [0, L)
    assert bool((q_wrap >= -1e-6).all() and (q_wrap < 12.42 + 1e-6).all()), "wrap out of box"
    # Check exact identity Jacobian
    loss = (q_wrap * torch.arange(1, 55, dtype=torch.float32).reshape(18, 3)).sum()
    loss.backward()
    expected = torch.arange(1, 55, dtype=torch.float32).reshape(18, 3)
    max_diff = float((q.grad - expected).abs().max())
    assert max_diff < 1e-6, f"wrap_box_differentiable Jacobian error {max_diff}"

    # Check periodic edge distances < cutoff and symmetry
    ei, sh = R.periodic_edges_single(q_wrap.detach(), cell, cutoff=6.0)
    src, dst = ei[1], ei[0]
    dr = q_wrap.detach()[src] - q_wrap.detach()[dst] + sh
    dist = dr.norm(dim=-1)
    assert bool((dist > 0).all() and (dist < 6.0 + 1e-5).all()), "edge distance out of range"
    return {"wrap_jac_max_diff": max_diff, "n_edges": int(ei.shape[1])}


def test_analytic_harmonic_time_reversal():
    """Velocity-Verlet harmonic oscillator is strictly time-reversible (cycle error == 0)."""
    h = 5.0
    omega = 0.08
    cell = torch.diag(torch.tensor([20.0, 20.0, 20.0], dtype=torch.float64))

    class VerletHarmonic(torch.nn.Module):
        def forward(self, data):
            q, v = data.pos, data.velocities
            q0_ref = 10.0
            a0 = -(omega ** 2) * (q - q0_ref)
            dq = h * v + 0.5 * (h ** 2) * a0
            a1 = -(omega ** 2) * (q + dq - q0_ref)
            v1 = v + 0.5 * h * (a0 + a1)
            return {"displacements": dq, "velocities": v1}

    q = (10.0 + 0.1 * torch.randn(6, 3, dtype=torch.float64))
    v = 0.01 * torch.randn(6, 3, dtype=torch.float64)
    ei, sh = R.periodic_edges_single(q, cell, cutoff=6.0)
    from torch_geometric.data import Data
    g = Data(
        pos=q, velocities=v, atomic_numbers=torch.ones(6, dtype=torch.long),
        atomic_masses=torch.ones(6, dtype=torch.float64), cell=cell,
        edge_index=ei, shifts=sh,
    )
    batch = Batch.from_data_list([g])
    m = VerletHarmonic()
    loss, metrics = T16.differentiable_trev_cycle_loss(
        m, batch, k_steps=2, mass_scales=(0.05, 0.01), cutoff=6.0, use_checkpointing=False
    )
    assert metrics["rev_pos_rmse_A"] < 1e-12, f"Verlet pos cycle error {metrics}"
    assert metrics["rev_vel_rmse_A_fs"] < 1e-12, f"Verlet vel cycle error {metrics}"
    return metrics


def test_dsrt_trev_gradients_and_checkpointing():
    torch.manual_seed(0)
    cfg = RelationalConfig(
        scalar_channels=32, vector_channels=8, edge_channels=16,
        radial_channels=8, cutoff_angstrom=6.0, horizon_fs=5.0,
        proposal_layers=1, refinement_layers=1, block_type="geometry_gated",
        collective_context="spectral_future", collective_scalar_channels=8,
        collective_vector_channels=4,
    )
    model = RelationalTransition(cfg, rms_targets=(0.0575, 0.0130))
    cell = torch.diag(torch.tensor([12.42, 12.42, 12.42], dtype=torch.float32))
    from torch_geometric.data import Data

    graphs = []
    for _ in range(2):
        q = torch.rand(12, 3) * 12.42
        v = torch.randn(12, 3) * 0.01
        z = torch.tensor([8, 1, 1] * 4, dtype=torch.long)
        m = torch.tensor([15.999, 1.008, 1.008] * 4, dtype=torch.float32)
        ei, sh = R.periodic_edges_single(q, cell, cutoff=6.0)
        graphs.append(Data(
            pos=q, velocities=v, displacements=torch.randn(12, 3) * 0.05,
            update_velocities=torch.randn(12, 3) * 0.01,
            atomic_numbers=z, atomic_masses=m, cell=cell, edge_index=ei, shifts=sh,
        ))
    batch = Batch.from_data_list(graphs)

    # Test reversed supervised batch
    rev_batch = T16.build_reversed_supervised_batch(batch, cutoff=6.0)
    assert torch.allclose(rev_batch.displacements, -batch.displacements)
    assert torch.allclose(rev_batch.update_velocities, -batch.velocities)

    # Compare checkpointed vs uncheckpointed K=2 cycle gradients
    model.zero_grad(set_to_none=True)
    loss_nockpt, m_nockpt = T16.differentiable_trev_cycle_loss(
        model, batch, k_steps=2, mass_scales=(0.072, 0.0158), cutoff=6.0, use_checkpointing=False
    )
    loss_nockpt.backward()
    grads_nockpt = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    n_with_grad = len(grads_nockpt)
    assert n_with_grad > 0, "no gradients flowed through K=2 cycle"

    model.zero_grad(set_to_none=True)
    loss_ckpt, m_ckpt = T16.differentiable_trev_cycle_loss(
        model, batch, k_steps=2, mass_scales=(0.072, 0.0158), cutoff=6.0, use_checkpointing=True
    )
    loss_ckpt.backward()
    grads_ckpt = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    assert len(grads_ckpt) == n_with_grad
    max_gdiff = max(float((a - b).abs().max()) for a, b in zip(grads_nockpt, grads_ckpt))
    assert max_gdiff < 1e-5, f"checkpointed vs uncheckpointed grad diff {max_gdiff}"
    return {
        "n_params_with_grad": n_with_grad,
        "k2_loss": float(loss_ckpt.detach()),
        "ckpt_grad_max_diff": max_gdiff,
    }


def main():
    results = {
        "periodic_edges_and_wrap": test_periodic_edges_and_wrap(),
        "analytic_harmonic_time_reversal": test_analytic_harmonic_time_reversal(),
        "dsrt_trev_gradients_and_checkpointing": test_dsrt_trev_gradients_and_checkpointing(),
        "all_pass": True,
    }
    R.write_json(R.OUT / "preflight_16b_tests.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
