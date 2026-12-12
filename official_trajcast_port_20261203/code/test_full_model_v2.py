"""Integrated correctness tests for the optimized DSRT-C v2 propagator.

Runs the full RelationalTransition on real official Water/Quartz graphs and
checks translation, rotation, reflection, permutation, batch isolation,
interleaved-batch fallback, cache behavior, mode enumeration, old/new numerical
consistency and collective-module gradients.
"""

import copy
import importlib.util
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

from relational_transition import RelationalTransition  # noqa: E402
from spectral_collective import _modes_for_cell_cpu  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402

WATER_CKPT = ROOT.parent / "runs/dsrt_c_v2_water_B_50k/best.pt"
QUARTZ_CKPT = ROOT.parent / "runs/dsrt_c_v2_quartz_B_50k/best.pt"


def load_model(path):
    payload = _ORIGINAL_LOAD(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    return model.double().eval(), payload


def get_graph(cache, name, cutoff, index=0):
    ds = AtomicGraphDataset(root=str(ROOT.parent / cache), name=name,
                            cutoff_radius=cutoff, files=[])
    g = ds[index].clone()
    g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
    return g.apply(lambda x: x.double() if x.is_floating_point() else x)


def forward(model, graph):
    with torch.no_grad():
        return model(graph)


def rotated(graph, r):
    g = graph.clone()
    g.pos = graph.pos @ r.T
    g.velocities = graph.velocities @ r.T
    g.cell = graph.cell @ r.T
    g.shifts = graph.shifts @ r.T
    return g


def permuted(graph, perm):
    g = graph.clone()
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(len(perm), dtype=perm.dtype)
    g.pos = graph.pos[perm]
    g.velocities = graph.velocities[perm]
    g.atomic_numbers = graph.atomic_numbers[perm]
    g.atomic_masses = graph.atomic_masses[perm]
    g.displacements = graph.displacements[perm]
    g.update_velocities = graph.update_velocities[perm]
    g.edge_index = inv[graph.edge_index]
    g.batch = torch.zeros(len(perm), dtype=torch.long)
    return g


def interleaved_batch(g0, g1):
    n = g0.num_nodes
    g = g0.clone()
    g.pos = torch.stack([g0.pos, g1.pos], dim=1).reshape(-1, 3)
    g.velocities = torch.stack([g0.velocities, g1.velocities], dim=1).reshape(-1, 3)
    g.atomic_numbers = torch.stack(
        [g0.atomic_numbers.reshape(-1), g1.atomic_numbers.reshape(-1)], dim=1).reshape(-1)
    g.atomic_masses = torch.stack(
        [g0.atomic_masses.reshape(-1), g1.atomic_masses.reshape(-1)], dim=1).reshape(-1)
    e0 = torch.stack([2 * g0.edge_index[0], 2 * g0.edge_index[1] + 0])
    e1 = torch.stack([2 * g1.edge_index[0] + 1, 2 * g1.edge_index[1] + 1])
    g.edge_index = torch.cat([e0, e1], dim=1)
    g.shifts = torch.cat([g0.shifts, g1.shifts], dim=0)
    g.batch = torch.arange(2).repeat(n)
    g.cell = torch.cat([g0.cell, g1.cell], dim=0)
    g.displacements = torch.zeros(2 * n, 3, dtype=g0.pos.dtype)
    g.update_velocities = torch.zeros(2 * n, 3, dtype=g0.pos.dtype)
    return g


def test_translation_rotation_reflection(model, graph):
    out = forward(model, graph)
    shift = torch.tensor([1.3, -2.2, 0.7], dtype=graph.pos.dtype)
    g = graph.clone(); g.pos = graph.pos + shift
    out_t = forward(model, g)
    assert torch.allclose(out_t["displacements"], out["displacements"], atol=1e-8)
    assert torch.allclose(out_t["velocities"], out["velocities"], atol=1e-8)

    a = torch.randn(3, 3, dtype=graph.pos.dtype)
    r, _ = torch.linalg.qr(a)
    if torch.det(r) < 0:
        r[0] *= -1
    out_r = forward(model, rotated(graph, r))
    assert torch.allclose(out_r["displacements"], out["displacements"] @ r.T, atol=1e-7)
    assert torch.allclose(out_r["velocities"], out["velocities"] @ r.T, atol=1e-7)

    refl = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=graph.pos.dtype))
    out_f = forward(model, rotated(graph, refl))
    assert torch.allclose(out_f["displacements"], out["displacements"] @ refl.T, atol=1e-7)
    assert torch.allclose(out_f["velocities"], out["velocities"] @ refl.T, atol=1e-7)


def test_permutation(model, graph):
    torch.manual_seed(7)
    perm = torch.randperm(graph.num_nodes)
    out = forward(model, graph)
    out_p = forward(model, permuted(graph, perm))
    assert torch.allclose(out_p["displacements"], out["displacements"][perm], atol=1e-8)
    assert torch.allclose(out_p["velocities"], out["velocities"][perm], atol=1e-8)


def test_batch_and_isolation(model, g0, g1):
    out0 = forward(model, g0)
    out1 = forward(model, g1)
    b = Batch.from_data_list([g0.clone(), g1.clone()])
    outb = forward(model, b)
    n = g0.num_nodes
    assert torch.allclose(outb["displacements"][:n], out0["displacements"], atol=1e-7)
    assert torch.allclose(outb["displacements"][n:], out1["displacements"], atol=1e-7)
    assert torch.allclose(outb["velocities"][:n], out0["velocities"], atol=1e-7)
    assert torch.allclose(outb["velocities"][n:], out1["velocities"], atol=1e-7)

    inter = interleaved_batch(g0, g1)
    model.collective.strict_batch_order = True
    outi = forward(model, inter)
    model.collective.strict_batch_order = False
    assert torch.allclose(outi["displacements"][0::2], out0["displacements"], atol=1e-7)
    assert torch.allclose(outi["displacements"][1::2], out1["displacements"], atol=1e-7)
    assert torch.allclose(outi["velocities"][0::2], out0["velocities"], atol=1e-7)
    assert torch.allclose(outi["velocities"][1::2], out1["velocities"], atol=1e-7)


def test_cache_repeat(model, graph):
    out1 = forward(model, graph)
    out2 = forward(model, graph.clone())
    assert torch.equal(out1["displacements"], out2["displacements"])
    assert torch.equal(out1["velocities"], out2["velocities"])


def test_old_new_consistency(model, graph):
    spec = importlib.util.spec_from_file_location(
        "old_spectral", "/tmp/spectral_collective_old.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old_module = old.SpectralCollective(192, 48, mode="spectral_future")
    old_module.load_state_dict(model.collective.state_dict())
    old_module = old_module.double().eval()
    old_model = copy.deepcopy(model)
    old_model.collective = old_module
    out_new = forward(model, graph)
    out_old = forward(old_model, graph)
    assert torch.allclose(out_new["displacements"], out_old["displacements"], atol=1e-8)
    assert torch.allclose(out_new["velocities"], out_old["velocities"], atol=1e-8)


def test_gradients(model, graph):
    model = copy.deepcopy(model).train()
    graph = graph.clone()
    out = model(graph)
    loss = out["displacements"].square().sum() + out["velocities"].square().sum()
    loss.backward()
    grads = [p.grad for p in model.collective.parameters() if p.grad is not None]
    assert len(grads) == 18
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max() > 0 for g in grads)


def test_modes():
    water = torch.eye(3, dtype=torch.float64) * 12.4172
    quartz = torch.tensor([[14.7402, 0.0, 0.0],
                           [-4.9134, 8.510258, 0.0],
                           [0.0, 0.0, 16.2156]], dtype=torch.float64)
    for cell, expected in [(water, 32), (quartz, 18)]:
        sets = [_modes_for_cell_cpu(cell, m) for m in (4, 5, 6)]
        assert all(len(s) == expected for s in sets)
        assert all(torch.allclose(sets[0], s) for s in sets[1:])


def main():
    model, _ = load_model(WATER_CKPT)
    g0 = get_graph("cache_6p0", "water_test", 6.0, 0)
    g1 = get_graph("cache_6p0", "water_test", 6.0, 1)
    test_translation_rotation_reflection(model, g0)
    test_permutation(model, g0)
    test_batch_and_isolation(model, g0, g1)
    test_cache_repeat(model, g0)
    test_old_new_consistency(model, g0)
    test_gradients(model, g0)
    test_modes()

    qmodel, _ = load_model(QUARTZ_CKPT)
    q0 = get_graph("cache_quartz30", "quartz_test", 4.5, 0)
    q1 = get_graph("cache_quartz30", "quartz_test", 4.5, 1)
    test_translation_rotation_reflection(qmodel, q0)
    test_permutation(qmodel, q0)
    test_batch_and_isolation(qmodel, q0, q1)
    print("full model v2 tests passed")


if __name__ == "__main__":
    main()
