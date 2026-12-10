import sys
import torch
sys.path.insert(0, "code")
from collective_context import CollectiveContext

def test_shapes_and_equivariance():
    torch.manual_seed(0)
    ds, dv, n = 16, 4, 6
    model = CollectiveContext(ds, dv, bins_per_dim=2, hidden_channels=32)
    scalar = torch.randn(n, ds)
    vector = torch.randn(n, 3, dv)
    pos = torch.rand(n, 3) * 8.0
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    cell = torch.eye(3).repeat(2, 1, 1) * 10.0
    ds_out, dv_out = model(scalar, vector, pos, batch, cell)
    assert ds_out.shape == (n, ds)
    assert dv_out.shape == (n, 3, dv)
    # random rotation
    a = torch.randn(3, 3)
    q, _ = torch.linalg.qr(a)
    if torch.det(q) < 0:
        q[0] *= -1
    pos_r = pos @ q.T
    cell_r = cell @ q.T
    vec_r = torch.einsum("ij,njd->nid", q, vector)
    ds_r, dv_r = model(scalar, vec_r, pos_r, batch, cell_r)
    assert torch.allclose(ds_out, ds_r, atol=1e-5), (ds_out - ds_r).abs().max()
    expected = torch.einsum("ij,njd->nid", q, dv_out)
    assert torch.allclose(dv_r, expected, atol=1e-5), (dv_r - expected).abs().max()

if __name__ == "__main__":
    test_shapes_and_equivariance()
    print("collective context tests passed")
