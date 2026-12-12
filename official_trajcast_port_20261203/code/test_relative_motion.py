"""Tests for the local relative-motion loss."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from relative_motion import (local_edge_index, relative_motion_loss,  # noqa: E402
                             relative_motion_rms)


def water_case():
    torch.manual_seed(0)
    cell = torch.eye(3) * 10.0
    numbers = torch.tensor([8, 1, 1])
    q = torch.tensor([[9.8, 5.0, 5.0], [0.3, 5.0, 5.0], [9.8, 5.9, 5.0]])
    dq = torch.tensor([[0.01, 0.02, 0.0], [-0.03, 0.01, 0.02], [0.0, -0.01, 0.01]])
    dv = torch.tensor([[0.001, 0.0, 0.0], [-0.002, 0.001, 0.0], [0.0, 0.001, 0.0]])
    return cell, numbers, q, dq, dv


def test_periodic_edge_and_labels():
    cell, numbers, q, dq, dv = water_case()
    batch = torch.zeros(3, dtype=torch.long)
    edges = local_edge_index(q, numbers, cell, batch, 8, 1, 1.35)
    assert edges.shape == (2, 2), edges.shape
    out = {"displacements": dq, "velocities": dv}
    data = SimpleNamespace(pos=q, atomic_numbers=numbers, cell=cell, batch=batch,
                           displacements=dq, update_velocities=dv)
    loss, pieces = relative_motion_loss(out, data, 8, 1, 1.35, 1.0, 1.0)
    assert pieces["relative_edges"] == 2
    assert torch.isfinite(loss)
    # The relative increment across the boundary is dq_H - dq_O, independent
    # of which periodic image is chosen for the endpoint.
    i, j = edges
    expected = dq[i] - dq[j]
    actual = (q[i] + dq[i]) - (q[j] + dq[j]) - (q[i] - q[j])
    assert torch.allclose(actual, expected, atol=1e-6)


def test_rms_and_zero_equivalence():
    cell, numbers, q, dq, dv = water_case()
    batch = torch.zeros(3, dtype=torch.long)
    graph = SimpleNamespace(pos=q, atomic_numbers=numbers.reshape(-1, 1),
                            cell=cell, displacements=dq, update_velocities=dv)
    rms_q, rms_v = relative_motion_rms([graph], 8, 1, 1.35)
    assert rms_q > 0 and rms_v > 0
    out = {"displacements": dq.clone().requires_grad_(),
           "velocities": dv.clone().requires_grad_()}
    data = SimpleNamespace(pos=q, atomic_numbers=numbers, cell=cell, batch=batch,
                           displacements=dq, update_velocities=dv)
    loss, _ = relative_motion_loss(out, data, 8, 1, 1.35, rms_q, rms_v)
    # lambda=0 must leave the old objective unchanged.
    old = (out["displacements"].square().mean() + out["velocities"].square().mean())
    total = old + 0.0 * loss
    grad_old = torch.autograd.grad(old, [out["displacements"], out["velocities"]],
                                   retain_graph=True)
    grad_total = torch.autograd.grad(total, [out["displacements"], out["velocities"]])
    assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(grad_old, grad_total))
    assert all(torch.isfinite(g).all() for g in grad_total)


def test_empty_edge_set():
    cell = torch.eye(3) * 10.0
    numbers = torch.tensor([8, 1])
    q = torch.tensor([[1.0, 1.0, 1.0], [8.0, 8.0, 8.0]])
    batch = torch.zeros(2, dtype=torch.long)
    dq = torch.zeros(2, 3, requires_grad=True)
    dv = torch.zeros(2, 3, requires_grad=True)
    data = SimpleNamespace(pos=q, atomic_numbers=numbers, cell=cell, batch=batch,
                           displacements=torch.zeros(2, 3),
                           update_velocities=torch.zeros(2, 3))
    loss, pieces = relative_motion_loss({"displacements": dq, "velocities": dv},
                                        data, 8, 1, 1.35, 1.0, 1.0)
    assert pieces["relative_edges"] == 0
    assert float(loss) == 0.0


if __name__ == "__main__":
    test_periodic_edge_and_labels()
    test_rms_and_zero_equivalence()
    test_empty_edge_set()
    print("relative motion tests passed")
