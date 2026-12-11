import torch
torch.set_default_dtype(torch.float64)
import math
import torch
from spectral_collective import SpectralCollective, reciprocal_modes


def make(n=6, ds=16, dv=4, cell=None, seed=0):
    torch.manual_seed(seed)
    s = torch.randn(n, ds, dtype=torch.float64)
    v = torch.randn(n, dv, 3, dtype=torch.float64)
    q = torch.rand(n, 3, dtype=torch.float64) * 8.0
    vel = torch.randn(n, 3, dtype=torch.float64) * 0.01
    masses = torch.ones(n, dtype=torch.float64)
    batch = torch.zeros(n, dtype=torch.long)
    if cell is None:
        cell = torch.eye(3, dtype=torch.float64) * 10.0
    return s, v, q, vel, masses, batch, cell


def test_zero_init_and_shapes():
    s, v, q, vel, m, b, c = make()
    mod = SpectralCollective(16, 4, mode="spectral_future")
    ds, dv = mod(s, v, q, vel, q, vel, m, b, c)
    assert ds.shape == s.shape and dv.shape == v.shape, (ds.shape, dv.shape)
    assert torch.allclose(ds, torch.zeros_like(ds), atol=1e-12)
    assert torch.allclose(dv, torch.zeros_like(dv), atol=1e-12)


def test_translation_invariance():
    s, v, q, vel, m, b, c = make()
    mod = SpectralCollective(16, 4, mode="spectral_future")
    mod.s_out.weight.data.normal_(); mod.s_out.bias.data.normal_()
    mod.v_out.weight.data.normal_(); 
    ds, dv = mod(s, v, q, vel, q, vel, m, b, c)
    shift = torch.tensor([3.1, -2.2, 1.7], dtype=torch.float64)
    ds2, dv2 = mod(s, v, q + shift, vel, q + shift, vel, m, b, c)
    assert torch.allclose(ds, ds2, atol=1e-9), (ds - ds2).abs().max()
    assert torch.allclose(dv, dv2, atol=1e-9), (dv - dv2).abs().max()


def test_rotation_equivariance():
    s, v, q, vel, m, b, c = make()
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.1)
    ds, dv = mod(s, v, q, vel, q, vel, m, b, c)
    a = torch.randn(3, 3, dtype=torch.float64)
    r, _ = torch.linalg.qr(a)
    if torch.det(r) < 0:
        r[0] *= -1
    ds2, dv2 = mod(s, v @ r.T, q @ r.T, vel @ r.T, q @ r.T, vel @ r.T, m, b, c @ r.T)
    assert torch.allclose(ds, ds2, atol=1e-7), (ds - ds2).abs().max()
    expected = torch.einsum("ij,ncj->nci", r, dv)
    assert torch.allclose(dv2, expected, atol=1e-7), (dv2 - expected).abs().max()


def test_reflection_equivariance():
    s, v, q, vel, m, b, c = make()
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.1)
    ds, dv = mod(s, v, q, vel, q, vel, m, b, c)
    r = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    ds2, dv2 = mod(s, v @ r.T, q @ r.T, vel @ r.T, q @ r.T, vel @ r.T, m, b, c @ r.T)
    assert torch.allclose(ds, ds2, atol=1e-7)
    assert torch.allclose(dv2, torch.einsum("ij,ncj->nci", r, dv), atol=1e-7)


def test_periodic_image_invariance():
    s, v, q, vel, m, b, c = make()
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.1)
    ds, dv = mod(s, v, q, vel, q, vel, m, b, c)
    q2 = q.clone()
    q2[0] += torch.tensor([10.0, 0.0, 0.0], dtype=torch.float64)
    ds2, dv2 = mod(s, v, q2, vel, q2, vel, m, b, c)
    assert torch.allclose(ds, ds2, atol=1e-8), (ds - ds2).abs().max()
    assert torch.allclose(dv, dv2, atol=1e-8), (dv - dv2).abs().max()


def test_permutation_and_batch_isolation():
    s, v, q, vel, m, b, c = make(n=8)
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.1)
    ds, dv = mod(s, v, q, vel, q, vel, m, b, c)
    perm = torch.tensor([3, 0, 7, 2, 5, 1, 6, 4])
    ds2, dv2 = mod(s[perm], v[perm], q[perm], vel[perm], q[perm], vel[perm], m[perm], b[perm], c)
    assert torch.allclose(ds2, ds[perm], atol=1e-8)
    assert torch.allclose(dv2, dv[perm], atol=1e-8)
    # batch isolation: graph 0 unchanged when graph 1 changes
    s_base = s.clone()
    v_base = v.clone()
    q_base = q.clone()
    vel_base = vel.clone()
    m2 = torch.ones(8, dtype=torch.float64)
    b2 = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    c2 = torch.stack([c, torch.eye(3, dtype=torch.float64) * 12.0])
    base_s, base_v = mod(s_base, v_base, q_base, vel_base, q_base, vel_base, m2, b2, c2)
    s2 = torch.cat([s[:4], torch.randn(4, 16, dtype=torch.float64)])
    v2 = torch.cat([v[:4], torch.randn(4, 4, 3, dtype=torch.float64)])
    q2 = torch.cat([q[:4], torch.rand(4, 3, dtype=torch.float64) * 8])
    vel2 = torch.cat([vel[:4], torch.randn(4, 3, dtype=torch.float64) * 0.01])
    out_s, out_v = mod(s2, v2, q2, vel2, q2, vel2, m2, b2, c2)
    out_s_flat, _ = mod(s2, v2, q2, vel2, q2, vel2, m2, b2, c2.reshape(6, 3))
    assert torch.allclose(out_s_flat, out_s, atol=1e-8)
    assert torch.allclose(out_s[:4], base_s[:4], atol=1e-7)
    assert torch.allclose(out_v[:4], base_v[:4], atol=1e-7)


def test_reciprocal_nonorthogonal():
    cell = torch.tensor([[14.7402, 0.0, 0.0],
                         [-4.9134, 8.510258, 0.0],
                         [0.0, 0.0, 16.2156]], dtype=torch.float64)
    k = reciprocal_modes(cell)
    assert k.shape[1] == 3 and k.shape[0] > 0
    kmag = torch.linalg.norm(k, dim=-1)
    assert torch.allclose(kmag.min(), kmag[kmag > 0].min())
    assert kmag.max() <= 2 * kmag.min() + 1e-8
    # complete +/- pairs
    for vec in k:
        assert torch.any(torch.all(torch.isclose(k, -vec, atol=1e-8), dim=1))


def test_gradients():
    s, v, q, vel, m, b, c = make()
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        p.data.normal_(0, 0.05)
    s.requires_grad_(); v.requires_grad_(); q.requires_grad_(); vel.requires_grad_()
    ds, dv = mod(s, v, q, vel, q, vel, m, b, c)
    (ds.square().sum() + dv.square().sum()).backward()
    for tensor in [s, v, q, vel]:
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_batched_matches_loop():
    torch.manual_seed(11)
    G, n = 3, 6
    s = torch.randn(G * n, 16, dtype=torch.float64)
    v = torch.randn(G * n, 4, 3, dtype=torch.float64)
    q = torch.rand(G * n, 3, dtype=torch.float64) * 7.0
    vel = torch.randn(G * n, 3, dtype=torch.float64) * 0.01
    masses = torch.rand(G * n, dtype=torch.float64) + 1.0
    batch = torch.repeat_interleave(torch.arange(G), n)
    cell = torch.stack([torch.eye(3, dtype=torch.float64) * (8.0 + i)
                        for i in range(G)])
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.1)
    ds_batched, dv_batched = mod(s, v, q, vel, q, vel, masses, batch, cell)
    # Force the mathematically identical per-graph fallback.
    original = mod._forward_batched
    mod._forward_batched = lambda *args, **kwargs: None
    ds_loop, dv_loop = mod(s, v, q, vel, q, vel, masses, batch, cell)
    mod._forward_batched = original
    assert torch.allclose(ds_batched, ds_loop, atol=1e-12), (ds_batched - ds_loop).abs().max()
    assert torch.allclose(dv_batched, dv_loop, atol=1e-12), (dv_batched - dv_loop).abs().max()


def test_smooth_boundary_and_galilean():
    s, v, q, vel, m, b, c = make(n=7)
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.1)
    mod.eval()
    ds, dv = mod(s, v, q, vel, q, vel, m, b, c)
    # Smooth boundary/full-image behavior: an atom just before and just
    # after crossing the cell boundary must give the same residual.
    L = torch.tensor([10.0, 0.0, 0.0], dtype=torch.float64)
    for alpha in [0.0, 0.25, 0.5, 0.75, 0.99]:
        q_before = q.clone(); q_before[0] += alpha * L
        q_after = q.clone(); q_after[0] += (alpha - 1.0) * L
        ds_before, dv_before = mod(s, v, q_before, vel, q_before, vel, m, b, c)
        ds_after, dv_after = mod(s, v, q_after, vel, q_after, vel, m, b, c)
        assert torch.allclose(ds_before, ds_after, atol=1e-8), \
            (alpha, (ds_before - ds_after).abs().max())
        assert torch.allclose(dv_before, dv_after, atol=1e-8), \
            (alpha, (dv_before - dv_after).abs().max())
    # Full lattice translation is exactly equivalent to the baseline.
    q_image = q.clone(); q_image[0] += L
    ds_image, dv_image = mod(s, v, q_image, vel, q_image, vel, m, b, c)
    assert torch.allclose(ds, ds_image, atol=1e-8)
    assert torch.allclose(dv, dv_image, atol=1e-8)
    # Uniform velocity (Galilean) shift is removed by mass centering.
    shift = torch.tensor([0.013, -0.021, 0.007], dtype=torch.float64)
    ds3, dv3 = mod(s, v, q, vel + shift, q, vel + shift, m, b, c)
    assert torch.allclose(ds, ds3, atol=1e-9), (ds - ds3).abs().max()
    assert torch.allclose(dv, dv3, atol=1e-9), (dv - dv3).abs().max()


def test_eval_cache_consistency():
    s, v, q, vel, m, b, c = make(n=6)
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.1)
    mod.eval()
    with torch.no_grad():
        out1 = mod(s, v, q, vel, q, vel, m, b, c)
        out2 = mod(s, v, q, vel, q, vel, m, b, c.clone())
    assert torch.allclose(out1[0], out2[0], atol=0.0)
    assert torch.allclose(out1[1], out2[1], atol=0.0)


def test_cache_invalidation_after_train():
    s, v, q, vel, m, b, c = make(n=6)
    mod = SpectralCollective(16, 4, mode="spectral_future")
    for p in mod.parameters():
        if p.requires_grad:
            p.data.normal_(0, 0.1)
    mod.eval()
    with torch.no_grad():
        before = mod(s, v, q, vel, q, vel, m, b, c)[0].clone()
        mod.s_filter[2].weight.data.add_(0.5)
        mod.train()
        mod.eval()
        after = mod(s, v, q, vel, q, vel, m, b, c)[0]
    assert not torch.allclose(before, after), "stale eval filter cache"


if __name__ == "__main__":
    test_zero_init_and_shapes()
    test_translation_invariance()
    test_rotation_equivariance()
    test_reflection_equivariance()
    test_periodic_image_invariance()
    test_permutation_and_batch_isolation()
    test_reciprocal_nonorthogonal()
    test_gradients()
    test_batched_matches_loop()
    test_smooth_boundary_and_galilean()
    test_eval_cache_consistency()
    test_cache_invalidation_after_train()
    print("spectral collective tests passed")
