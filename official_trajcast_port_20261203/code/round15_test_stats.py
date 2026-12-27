"""Preflight single-batch tests for Round-15 P1 statistics and gradient rules.

Loads only the saved 8-frame official TRAIN test batch and the frozen TRAIN
reference built from the complete official TRAIN split.  No VAL/TEST data are
used.  All checks must pass before any formal P1 training arm is started.
"""
from __future__ import annotations
import copy, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round15_stats as S
from relational_transition import RelationalTransition
from trajcast.utils.atomic_computes import wrap_positions_back_to_box_torch
from physics.units import KINETIC_TO_EV

OUT = R.OUT / "p1_training"
TESTS = {}

def load_test_graphs(device="cpu"):
    raw = torch.load(OUT / "test_graphs8.pt", map_location="cpu", weights_only=False)
    graphs = []
    for d in raw:
        g = torch_geometric_data(d)
        graphs.append(g.to(device))
    return graphs

def torch_geometric_data(d):
    from trajcast.data.atomic_graph import AtomicGraph
    g = AtomicGraph()
    for k, v in d.items():
        setattr(g, k, v)
    return g

def build_model_from_ckpt(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=tuple(cfg["normalization"]["rms_targets"]))
    missing, unexpected = model.load_state_dict(payload["model"], strict=True)
    assert not missing and not unexpected
    model.to(device)
    return model, payload

def total_ke(v, masses):
    return 0.5 * KINETIC_TO_EV * (masses.reshape(-1).double()[:, None] * v.double().square()).sum()

def test_decomposition_and_invariance(g):
    dev = g.pos.device
    q0 = g.pos.double(); v0 = g.velocities.double()
    q1 = (g.pos + g.displacements).double(); v1 = g.update_velocities.double()
    m = g.atomic_masses.reshape(-1).double(); cell = torch.as_tensor(g.cell).double().reshape(3, 3)
    z = g.atomic_numbers.reshape(-1).long()
    mol = S._molecule_ids(len(q0), dev)
    st = S.pair_statistics_single(q0, v0, q1, v1, m, mol, cell, z=z)
    assert st.shape == (6,) and bool(torch.isfinite(st).all())
    # Direct component projection identity for K at both states and J definition.
    q0w = S.unwrap_water_geometry(q0, m, mol, cell, z=z)
    q1w = S.unwrap_water_geometry(q1, m, mol, cell, z=z)
    p0 = S.decompose_modes(q0w, v0, m, mol, cell)
    p1 = S.decompose_modes(q1w, v1, m, mol, cell)
    nm = mol.max() + 1
    k0 = [0.5 * KINETIC_TO_EV * (m[:, None] * p0[k].reshape(len(m), 3).square()).sum() / nm
          for k in S.KEYS]
    k1 = [0.5 * KINETIC_TO_EV * (m[:, None] * p1[k].reshape(len(m), 3).square()).sum() / nm
          for k in S.KEYS]
    j = [0.5 * KINETIC_TO_EV * (m[:, None] * (p1[k].double() - p0[k].double()).reshape(len(m), 3).square()).sum() / nm
         for k in S.KEYS]
    ref = torch.stack(k1 + j).to(st.dtype)
    direct_err = float(torch.max(torch.abs(st - ref)).item())
    ke0_err = abs(float(sum(k0)) - float(total_ke(v0, m)) / nm)
    ke1_err = abs(float(sum(k1)) - float(total_ke(v1, m)) / nm)
    # st K sum equals end-state total kinetic energy per molecule
    st_k_sum_err = abs(float(st[:3].double().sum()) - float(total_ke(v1, m)) / nm)
    assert direct_err < 1e-10, direct_err
    assert ke0_err < 1e-8 and ke1_err < 1e-8, (ke0_err, ke1_err)
    assert st_k_sum_err < 1e-8, st_k_sum_err
    assert bool((st >= -1e-10).all())
    # Rigid translation invariance (physical coordinates translated by arbitrary vector)
    shift = torch.tensor([1.23, -4.56, 7.89], dtype=q0.dtype, device=dev)
    st_t = S.pair_statistics_single(q0 + shift, v0, q1 + shift, v1, m, mol, cell, z=z)
    trans_err = float(torch.max(torch.abs(st_t - st)).item())
    assert trans_err < 1e-9, trans_err
    # Rigid rotation of positions/velocities together with the cell (periodic system)
    rng = np.random.default_rng(20261227)
    A = torch.tensor(rng.normal(size=(3, 3)), dtype=torch.float64, device=dev)
    Q, _ = torch.linalg.qr(A)
    if torch.det(Q) < 0:
        Q[:, 0] *= -1
    rot_errs = []
    for QQ in [Q, torch.eye(3, dtype=torch.float64, device=dev)]:
        q0r = q0 @ QQ.T; v0r = v0 @ QQ.T; q1r = q1 @ QQ.T; v1r = v1 @ QQ.T
        cellr = cell @ QQ.T
        st_r = S.pair_statistics_single(q0r, v0r, q1r, v1r, m, mol, cellr, z=z)
        rot_errs.append(float(torch.max(torch.abs(st_r - st)).item()))
    assert max(rot_errs) < 1e-8, rot_errs
    # Arbitrary per-atom periodic re-imaging by lattice vectors leaves stats invariant.
    q0p = q0.clone(); q1p = q1.clone()
    shifts_int = torch.tensor(rng.integers(-3, 4, size=(len(q0), 3)),
                              dtype=torch.float64, device=dev)
    lat = shifts_int @ cell
    q0p = q0p + lat; q1p = q1p + lat
    st_p = S.pair_statistics_single(q0p, v0, q1p, v1, m, mol, cell, z=z)
    periodic_err = float(torch.max(torch.abs(st_p - st)).item())
    assert periodic_err < 1e-8, periodic_err
    return {"direct_formula_max_err": direct_err, "K_sum_state0_err": ke0_err,
            "K_sum_state1_err": ke1_err, "K_sum_vs_total_KE_per_mol_err": st_k_sum_err,
            "translation_max_err": trans_err, "rotation_cell_max_err": max(rot_errs),
            "periodic_reimage_max_err": periodic_err,
            "stats_eV_per_mol": st.detach().cpu().tolist(), "pass": True}

def test_finite_difference(g):
    dev = g.pos.device
    q0 = g.pos.double(); v0 = g.velocities.double()
    q1 = (g.pos + g.displacements).double().clone().requires_grad_(True)
    v1 = g.update_velocities.double().clone().requires_grad_(True)
    m = g.atomic_masses.reshape(-1).double(); cell = torch.as_tensor(g.cell).double().reshape(3, 3)
    z = g.atomic_numbers.reshape(-1).long(); mol = S._molecule_ids(len(q0), dev)
    st = S.pair_statistics_single(q0, v0, q1, v1, m, mol, cell, z=z)
    loss = st.square().mean()
    loss.backward()
    gv = v1.grad.detach().clone(); gq = q1.grad.detach().clone()
    eps = 1e-6
    max_rel = 0.0; max_abs = 0.0
    for tensor, grad, idxs in [(v1, gv, [(0, 0), (1, 1), (3, 2), (20, 0), (191, 1)]),
                               (q1, gq, [(0, 0), (1, 1), (4, 2), (40, 1), (150, 0)])]:
        for idx in idxs:
            with torch.no_grad():
                orig = tensor[idx].item()
                tensor[idx] = orig + eps
                lp = float(S.pair_statistics_single(q0, v0, q1, v1, m, mol, cell, z=z).square().mean().item())
                tensor[idx] = orig - eps
                lm = float(S.pair_statistics_single(q0, v0, q1, v1, m, mol, cell, z=z).square().mean().item())
                tensor[idx] = orig
            fd = (lp - lm) / (2 * eps)
            an = float(grad[idx].item())
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-12)
            max_rel = max(max_rel, rel); max_abs = max(max_abs, abs(fd - an))
    assert max_rel < 1e-5, max_rel
    return {"eps": eps, "max_rel_err": max_rel, "max_abs_err": max_abs,
            "checked_v1_q1_entries": 10, "pass": True}

def test_split_half_and_gradient_scaling():
    # Negative single-batch loss allowed and never clamped.
    x = torch.tensor([[-2.0] * 6, [-2.0] * 6, [2.0] * 6, [2.0] * 6])
    neg_found = False; neg_example = None
    for seed in range(100):
        gen = torch.Generator().manual_seed(seed)
        loss, diag = S.split_half_stat_loss(x, [0.0] * 6, [1.0] * 6, generator=gen)
        assert math.isfinite(float(loss))
        # no clamp: returned loss must equal mean standardized products exactly
        raw = sum(diag["standardized_products"]) / 6.0
        assert abs(float(loss) - raw) < 1e-12
        if float(loss) < 0:
            neg_found = True; neg_example = {"seed": seed, "loss": float(loss),
                                             "products": diag["standardized_products"]}
            break
    assert neg_found, "failed to observe allowed negative single-batch loss"
    # Monte Carlo unbiasedness: E[(mean_A-ref)(mean_B-ref)] = (mu-ref)^2.
    g = torch.Generator().manual_seed(1234)
    mu = 0.75; vals = []
    for _ in range(4000):
        batch = torch.randn(8, 1, generator=g) + mu
        l, _ = S.split_half_stat_loss(batch.repeat(1, 6), [0.0] * 6, [1.0] * 6,
                                       generator=torch.Generator().manual_seed(int(torch.randint(0, 10**6, (1,), generator=g))))
        vals.append(float(l))
    mean_est = float(np.mean(vals)); se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
    assert abs(mean_est - mu * mu) < max(0.03, 4 * se), (mean_est, mu * mu, se)
    # Grad norm scaling rule including zero threshold.
    p = [nn.Parameter(torch.zeros(3)), nn.Parameter(torch.zeros(2))]
    base = [torch.tensor([3.0, 0.0, 4.0]), torch.tensor([0.0, 0.0])]
    bn = math.sqrt(sum(float(x.square().sum()) for x in base))
    p[0].grad = torch.tensor([6.0, 8.0, 0.0]); p[1].grad = torch.tensor([0.0, 0.0])
    info = S.random_grad_scale_norm(base, p, fraction=0.25, zero_threshold=1e-10)
    sn = p[0].grad.norm().item()
    assert abs(info["base_norm"] - bn) < 1e-12
    assert abs(info["stats_norm"] - sn) < 1e-12
    assert abs(info["scale"] * sn - 0.25 * bn) < 1e-12
    # <1e-10 stats norm treated as zero
    p[0].grad = torch.tensor([1e-12, 0.0, 0.0]); p[1].grad = torch.zeros(2)
    info0 = S.random_grad_scale_norm(base, p, fraction=0.25, zero_threshold=1e-10)
    assert info0["stats_treated_zero"] and info0["scale"] == 0.0
    return {"negative_single_batch_example": neg_example,
            "unbiased_mean_estimate": mean_est, "target_squared_bias": mu * mu,
            "mc_se": se, "base_norm": bn, "stats_norm": sn,
            "scaled_to": info["scale"] * sn, "zero_threshold_handled": True,
            "pass": True}

def test_forward_backward_graph_rebuild(g, model, device, ref):
    graphs = [g] * 8  # will replace by actual test batch outside; this routine uses single g for rebuild
    b = Batch.from_data_list([copy.deepcopy(g)]).to(device)
    model.train()
    out = model(b)
    loss = out["displacements"].square().mean() + out["velocities"].square().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(x is not None and bool(torch.isfinite(x).all()) for x in grads)
    gnorm = math.sqrt(sum(float(x.double().square().sum()) for x in grads))
    assert gnorm > 0 and math.isfinite(gnorm)
    missing = sum(p.numel() for p in model.parameters() if p.grad is None)
    model.zero_grad(set_to_none=True)
    # Periodic wrapping + graph rebuild with shifted molecules crossing boundaries
    g2 = copy.deepcopy(g).to(device)
    g2.batch = torch.zeros(g2.pos.shape[0], dtype=torch.long, device=device)
    cell = torch.as_tensor(g2.cell, dtype=g2.pos.dtype, device=device).reshape(3, 3)
    shift_lat = torch.tensor([2.0, -3.0, 1.0], dtype=g2.pos.dtype, device=device) * torch.diag(cell)
    g2.pos = wrap_positions_back_to_box_torch(g2.pos + shift_lat, cell)
    g2.update_edge_index()
    assert g2.edge_index.shape[1] > 0
    assert bool(torch.isfinite(g2.pos).all())
    b2 = Batch.from_data_list([g2]).to(device)
    model.eval()
    with torch.no_grad():
        out1 = model(b); out2 = model(b2)
    # Same physical state shifted by a lattice vector -> theta=0 equivariance of velocities and displacements
    disp_err = float(torch.max(torch.abs(out2["displacements"] - out1["displacements"])).item())
    vel_err = float(torch.max(torch.abs(out2["velocities"] - out1["velocities"])).item())
    assert disp_err < 2e-5 and vel_err < 2e-5, (disp_err, vel_err)
    # Cross-graph isolation: two copies in one batch must give same per-graph outputs
    b_batch = Batch.from_data_list([copy.deepcopy(g), copy.deepcopy(g2)]).to(device)
    with torch.no_grad():
        outb = model(b_batch)
    n = g.pos.shape[0]
    e0 = float(torch.max(torch.abs(outb["velocities"][:n] - out1["velocities"])).item())
    e1 = float(torch.max(torch.abs(outb["velocities"][n:] - out2["velocities"])).item())
    assert e0 < 2e-5 and e1 < 2e-5, (e0, e1)
    return {"grad_norm": gnorm, "missing_grad_elements": missing,
            "rebuilt_edges": int(g2.edge_index.shape[1]),
            "lattice_shift_disp_max_err": disp_err,
            "lattice_shift_vel_max_err": vel_err,
            "cross_graph_isolated_max_err": max(e0, e1), "pass": True}

def collect_grads(model):
    out = []
    for p in model.parameters():
        out.append(None if p.grad is None else p.grad.detach().clone())
    return out

def test_T1_stopgrad_split_and_rescale(model, graphs, device, ref):
    batch = Batch.from_data_list([copy.deepcopy(g) for g in graphs]).to(device)
    ref_mean = ref["mean"]; ref_std = ref["std_floor"]
    # T1 base loss/backward
    model.train(); model.zero_grad(set_to_none=True)
    out_base = model(batch)
    payload_cfg = None
    # use production scales from B payload loaded in caller via attribute
    loss_base, pieces = __import__("train_relational").mass_weighted_objective(
        model, out_base, batch, model._round15_mass_scales, 0.02)
    assert math.isfinite(float(loss_base))
    loss_base.backward()
    base_grads = collect_grads(model)
    base_missing = sum(p.numel() for p, gg in zip(model.parameters(), base_grads) if gg is None)
    assert all(gg is not None and bool(torch.isfinite(gg).all()) for gg in base_grads)
    bn = math.sqrt(sum(float(gg.double().square().sum()) for gg in base_grads))
    model.zero_grad(set_to_none=True)
    # Independent T1 stats forward/backward
    out_stats = model(batch)
    q0 = batch.pos.detach(); v0 = batch.velocities.detach()
    q1 = batch.pos + out_stats["displacements"]; v1 = out_stats["velocities"]
    st = S.pair_statistics_batch(q0, v0, q1, v1, batch.atomic_masses.reshape(-1),
                                 batch.cell, batch.batch, batch.atomic_numbers)
    assert st.shape == (8, 6) and bool(torch.isfinite(st).all())
    gen = torch.Generator().manual_seed(123)
    split_loss, diag = S.split_half_stat_loss(st, ref_mean, ref_std, generator=gen)
    assert math.isfinite(float(split_loss))
    split_loss.backward()
    stats_grads = collect_grads(model)
    sn = math.sqrt(sum(float(gg.double().square().sum()) for gg in stats_grads if gg is not None))
    assert sn > 0 and math.isfinite(sn)
    info = S.random_grad_scale_norm(base_grads, list(model.parameters()), fraction=0.25,
                                    zero_threshold=1e-10)
    assert not info["stats_treated_zero"]
    assert abs(info["scale"] * sn - 0.25 * bn) < 1e-8 * max(1.0, bn)
    # Combine and verify combined stats component norm exactly 25% base.
    scaled_sq = 0.0
    for p, bg in zip(model.parameters(), base_grads):
        sg = p.grad
        comb = bg + info["scale"] * sg if sg is not None else bg
        p.grad = comb
        scaled_sq += float((info["scale"] * sg).double().square().sum()) if sg is not None else 0.0
    assert abs(math.sqrt(scaled_sq) - 0.25 * bn) < 1e-8 * max(1.0, bn)
    total_pre = math.sqrt(sum(float(p.grad.double().square().sum()) for p in model.parameters()))
    # clip rule
    clipped = torch.nn.utils.clip_grad_norm_(list(model.parameters()), 10.0, error_if_nonfinite=True)
    model.zero_grad(set_to_none=True)
    return {"base_loss": float(loss_base.detach()), "split_stat_loss": float(split_loss.detach()),
            "base_grad_norm": bn, "stats_grad_norm": sn,
            "scale": info["scale"], "scaled_stats_norm": info["scale"] * sn,
            "total_grad_norm_before_clip": total_pre,
            "clip_return": float(clipped.detach() if torch.is_tensor(clipped) else clipped),
            "base_missing_grad_elements": int(base_missing),
            "split_diag_keys": sorted(diag.keys()),
            "full_mean_minus_ref": diag["full_mean_minus_ref"],
            "variance_ratio": diag["variance_ratio_full_over_ref"],
            "pass": True}

def test_T2_replicas(model, graphs, device, ref):
    # Clone model state for isolated test? use same model; zero grads first.
    model.zero_grad(set_to_none=True)
    mgr = S.ReplicaManager(graphs, seed=20261227, device=device,
                           t2_start_update=200, advance_steps=8, reset_age=1000)
    ids0 = list(mgr.start_ids)
    assert len(ids0) == 8 and len(set(ids0)) == 8
    assert mgr.sample_and_maybe_reset(model, update=5) is None  # before start update 200
    assert all(a == 0 for a in mgr.ages)
    passed = mgr.sample_and_maybe_reset(model, update=200)
    assert passed is not None and len(passed) == 8
    assert all(a == 200 * 0 + 8 for a in mgr.ages)
    assert all(not g.pos.requires_grad and not g.velocities.requires_grad for g in passed)
    assert all(g.pos.grad_fn is None and g.velocities.grad_fn is None for g in passed)
    # Verify graph rebuild/periodic wrapping after no-grad propagation
    for g in passed:
        cell = torch.as_tensor(g.cell).reshape(3, 3)
        assert bool(torch.isfinite(g.pos).all()) and bool(torch.isfinite(g.velocities).all())
        assert g.edge_index.shape[1] > 0
        # positions are wrapped into [0,L) for cubic cell
    # instrument forward count for one sampling event: 8 no-grad + 1 grad
    calls = {"n": 0}
    hook = model.register_forward_hook(lambda *args, **kwargs: calls.__setitem__("n", calls["n"] + 1))
    passed2 = mgr.sample_and_maybe_reset(model, update=205)
    assert len(passed2) == 8 and all(a == 16 for a in mgr.ages)
    assert calls["n"] == 8, calls
    st, out, batch_s = S.predicted_end_state_batch(model, passed2)
    assert calls["n"] == 9, calls
    hook.remove()
    assert st.shape == (8, 6) and bool(torch.isfinite(st).all())
    assert all(not g.pos.requires_grad for g in passed2)
    # detached sampled state: no gradients on graph tensors or leaf states
    # (only model weights get gradients)
    gen = torch.Generator().manual_seed(456)
    loss, diag = S.split_half_stat_loss(st, ref["mean"], ref["std_floor"], generator=gen)
    loss.backward()
    sgrads = collect_grads(model)
    sn = math.sqrt(sum(float(gg.double().square().sum()) for gg in sgrads if gg is not None))
    assert sn > 0 and math.isfinite(sn)
    missing = sum(p.numel() for p, gg in zip(model.parameters(), sgrads) if gg is None)
    assert missing == 0
    model.zero_grad(set_to_none=True)
    # Explicit reset rule test with shorter age; exercise reset after age 16.
    mgr2 = S.ReplicaManager(graphs, seed=99, device=device, t2_start_update=0,
                            advance_steps=8, reset_age=16)
    ids_a = list(mgr2.start_ids)
    g1 = mgr2.sample_and_maybe_reset(model, update=5); assert list(mgr2.ages) == [8] * 8
    assert not mgr2.post_sample_reset_if_due(update=5)
    g2 = mgr2.sample_and_maybe_reset(model, update=10); assert list(mgr2.ages) == [16] * 8
    assert mgr2.post_sample_reset_if_due(update=10) and mgr2.reset_count == 1
    assert list(mgr2.ages) == [0] * 8
    ids_b = list(mgr2.start_ids)
    assert len(set(ids_b)) == 8 and ids_b != ids_a
    g3 = mgr2.sample_and_maybe_reset(model, update=15); assert list(mgr2.ages) == [8] * 8
    model.zero_grad(set_to_none=True)
    return {"initial_start_ids": ids0, "forward_calls_8_no_grad": 8,
            "plus_1_grad_prediction": 9, "stats_loss": float(loss.detach()),
            "stats_grad_norm": sn, "missing_grad_elements": missing,
            "ages_event0": 8, "ages_event1": 16,
            "short_reset_age": 16, "short_reset_count": mgr2.reset_count,
            "short_reset_new_ids_distinct": len(set(ids_b)) == 8,
            "reset_events": mgr2.reset_events, "pass": True}

def main():
    torch.set_default_dtype(torch.float32)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    ref = R.read_json(OUT / "train_stat_reference.json")
    assert ref["n_frames"] == 5000 and ref["source"] == "official Water 5 fs TRAIN split only"
    graphs = load_test_graphs(device=device)
    assert len(graphs) == 8
    checkpoint = R.ROOT / "runs/dsrt_c_v2_water_B_50k/best.pt"
    model, payload = build_model_from_ckpt(checkpoint, device)
    model._round15_mass_scales = tuple(payload["config"]["normalization"]["mass_weighted"]["rms_targets"])
    n_params = sum(p.numel() for p in model.parameters())
    # single-batch forward check with all 8 graphs
    model.train(); model.zero_grad(set_to_none=True)
    batch = Batch.from_data_list([copy.deepcopy(g) for g in graphs]).to(device)
    out = model(batch)
    assert out["displacements"].shape == (8 * 192, 3)
    assert bool(torch.isfinite(out["displacements"]).all() and
                torch.isfinite(out["velocities"]).all())
    loss_base, pieces = __import__("train_relational").mass_weighted_objective(
        model, out, batch, model._round15_mass_scales, 0.02)
    loss_base.backward()
    all_grads = collect_grads(model)
    all_params_covered = all(gg is not None for gg in all_grads)
    fwd_grad_norm = math.sqrt(sum(float(gg.double().square().sum()) for gg in all_grads))
    assert math.isfinite(fwd_grad_norm) and fwd_grad_norm > 0
    model.zero_grad(set_to_none=True)
    TESTS["single_batch_forward_and_base_backward"] = {
        "device": str(device), "n_graphs": 8, "params": n_params,
        "base_loss": float(loss_base.detach()),
        "base_grad_norm": fwd_grad_norm,
        "all_parameter_tensors_have_grad": bool(all_params_covered),
        "out_shapes": {k: list(out[k].shape) for k in ("displacements", "velocities")},
        "pass": True}
    TESTS["decomposition_and_invariance"] = test_decomposition_and_invariance(graphs[0])
    TESTS["finite_difference"] = test_finite_difference(graphs[0])
    TESTS["split_half_and_gradient_scaling"] = test_split_half_and_gradient_scaling()
    TESTS["forward_backward_graph_rebuild_periodic_boundary"] = test_forward_backward_graph_rebuild(
        graphs[0], model, device, ref)
    TESTS["T1_stopgrad_split_and_independent_gradient_rescale"] = test_T1_stopgrad_split_and_rescale(
        model, graphs, device, ref)
    TESTS["T2_replicas_ages_reset_stopgrad_truncated_gradient"] = test_T2_replicas(
        model, graphs, device, ref)
    out = {
        "round": 15, "purpose": "P1 preflight single-batch tests before formal training",
        "all_pass": bool(all(v.get("pass") for v in TESTS.values())),
        "tests": TESTS,
        "tested_code_sha256": {
            "code/round15_stats.py": R.sha256_file(R.CODE / "round15_stats.py"),
            "code/round15_common.py": R.sha256_file(R.CODE / "round15_common.py"),
        },
        "reference_sha256": R.sha256_file(OUT / "train_stat_reference.json"),
        "test_graphs_sha256": R.sha256_file(OUT / "test_graphs8.pt"),
        "n_params_expected": 2365642,
        "elapsed_s": time.time() - t0,
    }
    R.write_json(OUT / "p1_stats_tests.json", out)
    print(json.dumps(out, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), flush=True)
    if not out["all_pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
