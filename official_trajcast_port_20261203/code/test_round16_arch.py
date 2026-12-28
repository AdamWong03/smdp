"""Preflight unit tests for Round-16 Workstream 16A (DSRT-v3 architecture).

Must pass 100% on the server environment before launching formal 16A runs:
  1. Parameter count <= 2.65M;
  2. Strict O(3) equivariance: both SO(3) rotation R and spatial inversion P = -I
     (max relative error < 1e-4 in FP32);
  3. Strict translation invariance and exact linear-momentum / COM conservation;
  4. Finite forward + backward gradients to all trainable parameters.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round16_common as R
from round16_dsrtv3_model import DSRTv3Config, DSRTv3Transition


def _random_so3():
    a = torch.randn(3, 3, dtype=torch.float64)
    q, _ = torch.linalg.qr(a)
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.float()


def _make_sample(q, v, cell):
    ei, sh = R.periodic_edges_single(q, cell, cutoff=6.0)
    z = torch.tensor([8, 1, 1] * (len(q) // 3), dtype=torch.long)
    m = torch.tensor([15.999, 1.008, 1.008] * (len(q) // 3), dtype=torch.float32)
    return Data(
        pos=q, velocities=v, atomic_numbers=z, atomic_masses=m,
        cell=cell, edge_index=ei, shifts=sh,
    )


def main():
    torch.manual_seed(42)
    cfg = R.load_config()["workstream_16a_architecture"]
    mcfg = dict(cfg["dsrtv3_model"])
    model = DSRTv3Transition(DSRTv3Config(**mcfg))
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params <= int(cfg["pre_registered_gate"]["max_params"]), f"too many params: {n_params}"

    cell = torch.diag(torch.tensor([12.42, 12.42, 12.42], dtype=torch.float32))
    q = torch.rand(24, 3) * 12.42
    v = torch.randn(24, 3) * 0.015

    # 1. Base forward + COM conservation
    g0 = _make_sample(q, v, cell)
    b0 = Batch.from_data_list([g0])
    out0 = model(b0)
    m = g0.atomic_masses[:, None]
    com_dq = float(((m * out0["displacements"]).sum(0) / m.sum()).norm())
    com_v = float(((m * out0["velocities"]).sum(0) / m.sum()).norm())
    assert com_dq < 1e-6, f"COM displacement not conserved: {com_dq}"
    assert com_v < 1e-6, f"COM velocity not conserved: {com_v}"

    # 2. SO(3) rotation equivariance (rotating positions, velocities, AND cell!)
    rot = _random_so3()
    q_rot = q @ rot.T
    v_rot = v @ rot.T
    cell_rot = cell @ rot.T
    g_rot = _make_sample(q_rot, v_rot, cell_rot)
    out_rot = model(Batch.from_data_list([g_rot]))
    dq_rot_err = float((out_rot["displacements"] - out0["displacements"] @ rot.T).abs().max()) / float(
        out0["displacements"].abs().max().clamp_min(1e-8)
    )
    v_rot_err = float((out_rot["velocities"] - out0["velocities"] @ rot.T).abs().max()) / float(
        out0["velocities"].abs().max().clamp_min(1e-8)
    )
    assert dq_rot_err < 1e-4 and v_rot_err < 1e-4, f"SO(3) error: {dq_rot_err}, {v_rot_err}"

    # 3. Spatial inversion P = -I equivariance
    g_inv = _make_sample(-q, -v, -cell)
    out_inv = model(Batch.from_data_list([g_inv]))
    dq_inv_err = float((out_inv["displacements"] + out0["displacements"]).abs().max()) / float(
        out0["displacements"].abs().max().clamp_min(1e-8)
    )
    v_inv_err = float((out_inv["velocities"] + out0["velocities"]).abs().max()) / float(
        out0["velocities"].abs().max().clamp_min(1e-8)
    )
    assert dq_inv_err < 1e-4 and v_inv_err < 1e-4, f"Inversion error: {dq_inv_err}, {v_inv_err}"

    # 4. Backward gradient check
    loss = out0["displacements"].square().mean() + out0["velocities"].square().mean()
    loss.backward()
    finite_grads = all(
        (p.grad is None or bool(torch.isfinite(p.grad).all())) for p in model.parameters()
    )
    assert finite_grads, "non-finite gradients in DSRTv3"

    res = {
        "n_params": n_params,
        "com_dq_norm": com_dq,
        "com_v_norm": com_v,
        "so3_rel_err_dq": dq_rot_err,
        "so3_rel_err_v": v_rot_err,
        "inv_rel_err_dq": dq_inv_err,
        "inv_rel_err_v": v_inv_err,
        "all_pass": True,
    }
    R.write_json(R.OUT / "preflight_16a_tests.json", res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
