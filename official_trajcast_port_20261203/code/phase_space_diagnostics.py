"""Frozen-weight phase-space diagnostics for DSRT cross-seed dynamics (NO training).

Implements the post-Round-15 hypothesis test:
  1. single-step loss / mode-energy bias and parameter-space flatness
     (B -> T0 continuation path vs equal-norm random perturbation);
  2. finite-time phase-space structure defect
     E_k = A_k^T Omega A_k - Omega on local-internal, local-rotation,
     long-wave collective and local-collective-mixed probe directions;
  3. short thermostat-free NVE kinetic-partition drift;
  4. correlation of these frozen-weight diagnostics with existing frozen
     Round-15 500 ps behavior metrics (no new rollouts).

No optimizer step, no gradient update, no TEST split use.
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round15_stats as S
import train_relational as TR
from relational_transition import RelationalTransition
from motion_loss import decompose_modes
from trajcast.data.atomic_graph import AtomicGraph
from trajcast.utils.atomic_computes import wrap_positions_back_to_box_torch
from physics.water_motion import motion_partition
from physics.units import KINETIC_TO_EV

OUT = R.OUT.parent / "phase_space_diagnostics"
CONFIG = R.ROOT / "configs/phase_space_diagnostics.json"
H_FS = 5.0
SEED_NAMES = ["seed1", "seed2", "seed3"]
ARM_ORDER = ["A", "B", "T0", "T1", "T2"]


def torch_geometric_graph(d):
    g = AtomicGraph()
    for k, v in d.items():
        setattr(g, k, v)
    return g


def load_probe_graphs():
    payload = torch.load(OUT / "probe_graphs.pt", map_location="cpu", weights_only=False)
    train = [torch_geometric_graph(d) for d in payload["train"]]
    val = [torch_geometric_graph(d) for d in payload["val"]]
    return train, val


def checkpoint_table(cfg):
    items = []
    for seed in SEED_NAMES:
        for arm in ["A", "B", "T0", "T1", "T2"]:
            rel = cfg["checkpoints"].get(f"{arm}_{seed}")
            if rel is None:
                continue
            p = R.ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(p)
            items.append({"id": f"{arm}_{seed}", "arm": arm, "seed": seed,
                          "path": str(p), "relpath": rel,
                          "sha256": R.sha256_file(p)})
    return items


def load_model_from_payload(payload):
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=tuple(cfg["normalization"]["rms_targets"]))
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model, cfg


def mass_weighted_loss_on_graphs(model, payload_cfg, graphs, batch_size=8):
    scales = tuple(payload_cfg["normalization"]["mass_weighted"]["rms_targets"])
    pw = float(payload_cfg.get("proposal_weight", 0.02))
    # payload config for B has no proposal_weight at top? check both places
    if "proposal_weight" not in payload_cfg:
        pw = 0.02
    total_loss = 0.0; total_final = 0.0; total_prop = 0.0
    pos_sq = vel_sq = 0.0; n_atoms = 0; n_graphs = 0
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            b = Batch.from_data_list(graphs[start:start + batch_size])
            out = model(b)
            loss, pieces = TR.mass_weighted_objective(model, out, b, scales, pw)
            ng = int(b.num_graphs)
            total_loss += float(loss.detach()) * ng
            total_final += float(pieces["final"].detach()) * ng
            total_prop += float(pieces["proposal"].detach()) * ng
            eq = out["displacements"] - b.displacements
            ev = out["velocities"] - b.update_velocities
            pos_sq += float(eq.square().sum()); vel_sq += float(ev.square().sum())
            n_atoms += int(eq.numel()); n_graphs += ng
    return {
        "mass_weighted_loss": total_loss / n_graphs,
        "mass_weighted_final": total_final / n_graphs,
        "mass_weighted_proposal": total_prop / n_graphs,
        "position_RMSE_A": math.sqrt(pos_sq / n_atoms),
        "velocity_RMSE_A_fs": math.sqrt(vel_sq / n_atoms),
        "n_graphs": n_graphs,
        "n_atoms": n_atoms,
    }


def state_vector_from_payload(payload):
    """Flatten all floating state_dict entries in sorted key order (float64 CPU)."""
    keys = sorted(k for k, v in payload["model"].items()
                  if torch.is_tensor(v) and v.is_floating_point())
    vec = torch.cat([payload["model"][k].detach().cpu().double().reshape(-1) for k in keys])
    return vec, keys


def state_dict_from_vector(base_payload, keys, vec):
    """Inverse of state_vector_from_payload (keys MUST be in sorted order)."""
    if list(keys) != sorted(keys):
        raise ValueError("state_dict_from_vector requires sorted keys")
    model_sd = base_payload["model"]
    new_parts = {}
    off = 0
    for k in keys:
        t = model_sd[k]
        num = t.numel()
        new_parts[k] = vec[off:off + num].reshape(t.shape).to(dtype=t.dtype).clone()
        off += num
    if off != vec.numel():
        raise ValueError(f"vector length mismatch: consumed {off}, got {vec.numel()}")
    sd = {}
    for k, v in model_sd.items():
        if k in new_parts:
            sd[k] = new_parts[k]
        else:
            sd[k] = v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)
    return sd


def evaluate_state_dict_loss(base_model, base_payload, sd_new, probe_graphs):
    model, cfg = load_model_from_payload(base_payload)
    model.load_state_dict(sd_new, strict=True)
    model.eval()
    res = mass_weighted_loss_on_graphs(model, cfg, probe_graphs)
    return res


def parameter_flatness(model_info, probe_graphs):
    """B -> T0 path and equal-norm random direction in parameter space."""
    out = {}
    payload_cache = {}
    vec_cache = {}
    for item in model_info:
        p = torch.load(item["path"], map_location="cpu", weights_only=False)
        payload_cache[item["id"]] = p
        vec_cache[item["id"]] = state_vector_from_payload(p)
    # relative distances to same-seed B
    for item in model_info:
        iid = item["id"]
        if item["arm"] == "B":
            item["parameter_distance_to_same_seed_B_rel"] = 0.0
            item["parameter_cosine_to_same_seed_B"] = 1.0
            continue
        bid = f"B_{item['seed']}"
        if bid not in vec_cache:
            continue
        vb, kb = vec_cache[bid]
        vi, ki = vec_cache[iid]
        if kb != ki:
            # Historical A checkpoints have a different parameter set (no collective module keys)
            item["parameter_distance_to_same_seed_B_abs"] = None
            item["parameter_distance_to_same_seed_B_rel"] = None
            item["parameter_cosine_to_same_seed_B"] = None
            item["parameter_geometry_note"] = "different parameter key set vs B; skipped"
            continue
        diff = vi - vb
        norm_b = float(vb.norm())
        item["parameter_distance_to_same_seed_B_abs"] = float(diff.norm())
        item["parameter_distance_to_same_seed_B_rel"] = float(diff.norm() / max(norm_b, 1e-30))
        item["parameter_cosine_to_same_seed_B"] = float(torch.dot(vb, vi) / max(float(vb.norm() * vi.norm()), 1e-30))
    # path interpolation for T0 vs B
    for seed in SEED_NAMES:
        bid, tid = f"B_{seed}", f"T0_{seed}"
        if bid not in payload_cache or tid not in payload_cache:
            continue
        base_payload = payload_cache[bid]
        vb, keys = vec_cache[bid]
        vt, _ = vec_cache[tid]
        base_model, cfg = load_model_from_payload(base_payload)
        # baseline loss and path losses
        path = {}
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            if alpha == 0.0:
                sd = base_payload["model"]
            elif alpha == 1.0:
                sd = payload_cache[tid]["model"]
            else:
                sd = state_dict_from_vector(base_payload, keys, vb * (1.0 - alpha) + vt * alpha)
            res = evaluate_state_dict_loss(base_model, base_payload, sd, probe_graphs)
            path[str(alpha)] = res["mass_weighted_loss"]
        # equal-norm random directions at B, deterministic by seed name and replicate
        delta = vt - vb
        norm = float(delta.norm())
        random_dirs = []
        for rep in range(5):
            h = hashlib.sha256(f"phase_flat|{seed}|{rep}".encode()).digest()
            gen = torch.Generator().manual_seed(int.from_bytes(h[:8], "little") % (2 ** 31 - 1))
            rnd = torch.randn(vb.shape, generator=gen, dtype=vb.dtype)
            rnd = rnd * (norm / max(float(rnd.norm()), 1e-30))
            sd_rnd = state_dict_from_vector(base_payload, keys, vb + rnd)
            res_rnd = evaluate_state_dict_loss(base_model, base_payload, sd_rnd, probe_graphs)
            sd_rnd_mid = state_dict_from_vector(base_payload, keys, vb + 0.5 * rnd)
            res_rnd_mid = evaluate_state_dict_loss(base_model, base_payload, sd_rnd_mid, probe_graphs)
            l0 = path["0.0"]
            l1 = res_rnd["mass_weighted_loss"]
            lmid = res_rnd_mid["mass_weighted_loss"]
            random_dirs.append({
                "replicate": rep,
                "endpoint_loss": l1,
                "delta_minus_B": l1 - l0,
                "relative_change": (l1 - l0) / max(abs(l0), 1e-30),
                "midpoint_deviation_from_linear": lmid - 0.5 * (l0 + l1),
            })
        # curvature deviation from linear path for T0
        path_dev_by_alpha = {
            str(a): path[str(a)] - ((1 - a) * path["0.0"] + a * path["1.0"])
            for a in [0.25, 0.5, 0.75]
        }
        path_dev = max(abs(v) for v in path_dev_by_alpha.values())
        rand_deltas = [d["delta_minus_B"] for d in random_dirs]
        rand_abs_deltas = [abs(v) for v in rand_deltas]
        rand_mid_devs = [abs(d["midpoint_deviation_from_linear"]) for d in random_dirs]
        t0_delta = path["1.0"] - path["0.0"]
        out[seed] = {
            "B_to_T0_relative_parameter_distance": float(norm / max(float(vb.norm()), 1e-30)),
            "B_to_T0_parameter_distance_abs": norm,
            "single_step_loss_B": path["0.0"],
            "single_step_loss_T0": path["1.0"],
            "single_step_loss_delta_T0_minus_B": t0_delta,
            "single_step_loss_relative_change": t0_delta / max(abs(path["0.0"]), 1e-30),
            "path_loss_alpha": path,
            "path_deviation_from_linear_by_alpha": path_dev_by_alpha,
            "path_max_deviation_from_linear": float(path_dev),
            "random_same_norm_directions": random_dirs,
            "random_mean_abs_delta": float(np.mean(rand_abs_deltas)),
            "random_max_abs_delta": float(np.max(rand_abs_deltas)),
            "random_mean_abs_midpoint_deviation": float(np.mean(rand_mid_devs)),
            "abs_T0_delta_over_random_mean_abs_delta": (
                abs(t0_delta) / max(float(np.mean(rand_abs_deltas)), 1e-30)),
            "T0_delta_over_random_mean_abs_delta_signed": (
                t0_delta / max(float(np.mean(rand_abs_deltas)), 1e-30)),
            "T0_midpoint_dev_over_random_mean_abs_mid_dev": (
                abs(path_dev_by_alpha["0.5"]) / max(float(np.mean(rand_mid_devs)), 1e-30)),
        }
    return out, payload_cache


def one_step_mode_energy_bias(model, cfg, graphs):
    """Predicted minus reference kinetic mode partition on probe graphs."""
    scales = tuple(cfg["normalization"]["mass_weighted"]["rms_targets"])
    acc = {k: [] for k in ("translation_eV", "rotation_eV", "internal_eV", "total_KE_eV")}
    acc["pred_internal_eV"] = []; acc["pred_total_KE_eV"] = []
    with torch.no_grad():
        for g in graphs:
            b = Batch.from_data_list([copy.deepcopy(g)])
            out = model(b)
            N = g.pos.shape[0]
            z = np.where(np.arange(N) % 3 == 0, 8, 1)
            masses = np.where(z == 1, 1.008, 15.999)
            mol = np.repeat(np.arange(N // 3), 3)
            cell = g.cell.detach().cpu().numpy().reshape(3, 3)
            q_pred = g.pos + out["displacements"]
            v_pred = out["velocities"]
            q_ref = g.pos + g.displacements
            v_ref = g.update_velocities
            mp_pred = motion_partition(q_pred.detach().cpu().numpy().astype(np.float64),
                                       v_pred.detach().cpu().numpy().astype(np.float64),
                                       cell.astype(np.float64), z, masses.astype(np.float64), mol)
            mp_ref = motion_partition(q_ref.detach().cpu().numpy().astype(np.float64),
                                      v_ref.detach().cpu().numpy().astype(np.float64),
                                      cell.astype(np.float64), z, masses.astype(np.float64), mol)
            for k in ("translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"):
                acc[k].append(float(np.mean(mp_pred[k]) - np.mean(mp_ref[k])))
            acc["pred_internal_eV"].append(float(np.mean(mp_pred["internal_eV"])))
            acc["pred_total_KE_eV"].append(float(np.mean(mp_pred["total_KE_eV"])))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def build_probe_patterns(ref_graph, seed=20261228):
    """Orthonormal atomic patterns in mass-weighted x_q space (N*3)."""
    q0 = ref_graph.pos.detach().cpu().double().numpy()
    masses = ref_graph.atomic_masses.detach().cpu().double().numpy().reshape(-1)
    cell = ref_graph.cell.detach().cpu().double().numpy().reshape(3, 3)
    N = q0.shape[0]
    mol = torch.arange(N // 3, dtype=torch.long).repeat_interleave(3)
    m_t = torch.tensor(masses, dtype=torch.float64)
    q_t = torch.tensor(q0, dtype=torch.float64)
    cell_t = torch.tensor(cell, dtype=torch.float64)
    rng = np.random.default_rng(seed)
    rand_v = torch.tensor(rng.normal(size=(N, 3)), dtype=torch.float64) * 0.01
    p = decompose_modes(q_t, rand_v, m_t, mol, cell_t)
    def to_pattern(u):
        u = np.asarray(u, dtype=np.float64)
        mw = masses[:, None]
        u = u - (mw * u).sum(0) / mw.sum()
        pat = np.sqrt(masses)[:, None] * u
        pat = pat.reshape(-1)
        return pat / max(np.linalg.norm(pat), 1e-30)
    pats = {}
    pats["local_internal"] = to_pattern(p["internal"].cpu().numpy())
    pats["local_rotation"] = to_pattern(p["rotation"].cpu().numpy())
    # long-wave collective: smooth sinusoidal displacement along one low-k mode
    x = q0[:, 0] / cell[0, 0]
    ph = 2.0 * np.pi * x + 0.37
    u_col = np.stack([0.30 * np.sin(ph + 0.2),
                      1.00 * np.sin(ph),
                      0.45 * np.cos(ph + 0.1)], axis=1)
    pats["long_wave_collective"] = to_pattern(u_col)
    pats["local_collective_mixed"] = pats["local_internal"] + 0.85 * pats["long_wave_collective"]
    # Gram-Schmidt orthonormalization in mass-weighted x_q space
    ordered = ["local_internal", "local_rotation", "long_wave_collective", "local_collective_mixed"]
    basis = []
    for name in ordered:
        v = pats[name].copy()
        for b in basis:
            v = v - np.dot(v, b) * b
        v = v / max(np.linalg.norm(v), 1e-30)
        basis.append(v)
        pats[name] = v
    return ordered, np.stack([pats[n] for n in ordered], axis=0)  # [P, 3N]


def symplectic_probe_one_checkpoint(model, ref_graph, patterns, pattern_names,
                                    eps=1e-2, k_steps=(1, 2, 4)):
    """Central-difference directional derivatives of the fixed-graph DSRT map."""
    N = ref_graph.pos.shape[0]
    dim = 3 * N
    masses = ref_graph.atomic_masses.detach().cpu().double().numpy().reshape(-1)
    sqrtm = torch.sqrt(ref_graph.atomic_masses.detach().cpu().double().reshape(-1, 1) * 0 + 1)
    m_flat = ref_graph.atomic_masses.detach().cpu().double().numpy().reshape(-1)
    sqrtm_np = np.sqrt(m_flat)[:, None]
    q0 = ref_graph.pos.detach().cpu().numpy().astype(np.float64)
    v0 = ref_graph.velocities.detach().cpu().numpy().astype(np.float64)
    P = len(pattern_names)
    # directions alternating q,p per pattern
    dirs = []
    for p in range(P):
        pat = patterns[p].reshape(N, 3)
        dirs.append((True, pat))   # q-block
        dirs.append((False, pat))  # p-block
    D = len(dirs)
    B = 1 + 2 * D
    q_init = np.tile(q0, (B, 1, 1))
    v_init = np.tile(v0, (B, 1, 1))
    for j, (is_q, pat) in enumerate(dirs):
        plus = 1 + 2 * j; minus = 2 + 2 * j
        if is_q:
            dq = eps * pat / sqrtm_np
            q_init[plus] += dq; q_init[minus] -= dq
        else:
            dv = eps * pat / (H_FS * sqrtm_np)
            v_init[plus] += dv; v_init[minus] -= dv
    batch = Batch.from_data_list([copy.deepcopy(ref_graph) for _ in range(B)])
    batch.pos = torch.tensor(q_init.reshape(-1, 3), dtype=torch.float32)
    batch.velocities = torch.tensor(v_init.reshape(-1, 3), dtype=torch.float32)
    def flatten_x(pos_flat, vel_flat):
        pos = pos_flat.detach().cpu().numpy().astype(np.float64).reshape(B, N, 3)
        vel = vel_flat.detach().cpu().numpy().astype(np.float64).reshape(B, N, 3)
        xq = (np.sqrt(m_flat)[None, :, None] * pos).reshape(B, dim)
        xp = (H_FS * np.sqrt(m_flat)[None, :, None] * vel).reshape(B, dim)
        return np.concatenate([xq, xp], axis=1)  # [B, 2*dim]
    # initial direction vectors in x space
    Dvec = np.zeros((D, 2 * dim), dtype=np.float64)
    for j, (is_q, pat) in enumerate(dirs):
        if is_q:
            Dvec[j, :dim] = pat.reshape(-1)
        else:
            Dvec[j, dim:] = pat.reshape(-1)
    # symplectic matrix on full 2*dim
    def inner_omega(a, b):
        aq, ap = a[..., :dim], a[..., dim:]
        bq, bp = b[..., :dim], b[..., dim:]
        return np.sum(aq * bp, axis=-1) - np.sum(ap * bq, axis=-1)
    def sym_matrix(rows):
        # rows [m,2dim]
        aq = rows[:, :dim]; ap = rows[:, dim:]
        S = aq @ ap.T - ap @ aq.T
        return S
    S0 = sym_matrix(Dvec)
    # expected block-diagonal J (ordered q,p per pattern)
    S0_expected = np.zeros((D, D), dtype=np.float64)
    for p in range(P):
        S0_expected[2*p, 2*p+1] = 1.0
        S0_expected[2*p+1, 2*p] = -1.0
    s0_err = float(np.max(np.abs(S0 - S0_expected)))
    results = {}
    max_step = max(k_steps)
    for step in range(1, max_step + 1):
        with torch.no_grad():
            out = model(batch)
        dq = out["displacements"].detach()
        vn = out["velocities"].detach()
        if not (bool(torch.isfinite(dq).all()) and bool(torch.isfinite(vn).all())):
            results["nonfinite"] = True
            break
        batch.pos = batch.pos + dq
        batch.velocities = vn
        if step in k_steps:
            xout = flatten_x(batch.pos, batch.velocities)
            # finite difference derivative rows A_j
            A = np.zeros((D, 2 * dim), dtype=np.float64)
            for j in range(D):
                A[j] = (xout[1 + 2*j] - xout[2 + 2*j]) / (2.0 * eps)
            Sk = sym_matrix(A)
            diff = Sk - S0
            s0_norm = float(np.linalg.norm(S0))
            pair_vals = [float(Sk[2*p, 2*p+1]) for p in range(P)]
            pair_err = [abs(v - 1.0) for v in pair_vals]
            cross_mask = np.ones((D, D), dtype=bool)
            for p in range(P):
                cross_mask[2*p, 2*p+1] = False
                cross_mask[2*p+1, 2*p] = False
            cross_norm = float(np.linalg.norm(diff[cross_mask]) / max(math.sqrt(2*P), 1.0)) if diff.size else None
            # per-pattern canonical pairing defect and cross-pattern block norms
            pattern_pair_defect = {pattern_names[p]: float(pair_err[p]) for p in range(P)}
            cross_blocks = {}
            for p in range(P):
                for r in range(p + 1, P):
                    blk = diff[2*p:2*p+2, 2*r:2*r+2]
                    cross_blocks[f"{pattern_names[p]}__{pattern_names[r]}"] = float(np.linalg.norm(blk))
            try:
                det_ratio = float(abs(np.linalg.det(Sk)) / max(abs(np.linalg.det(S0)), 1e-30))
            except Exception:
                det_ratio = None
            results[f"k{step}"] = {
                "relative_frobenius_defect": float(np.linalg.norm(diff) / max(s0_norm, 1e-30)),
                "max_abs_defect": float(np.max(np.abs(diff))),
                "canonical_pair_values": pair_vals,
                "canonical_pair_abs_deviation": pair_err,
                "pattern_pair_defect": pattern_pair_defect,
                "cross_pattern_leakage_rms": cross_norm,
                "cross_pattern_blocks": cross_blocks,
                "det_Sk_over_det_S0": det_ratio,
                "mean_direction_response_norm": float(np.linalg.norm(A, axis=1).mean()),
            }
    results["s0_expected_max_abs_err"] = s0_err
    results["epsilon"] = eps
    results["k_steps"] = list(k_steps)
    results["pattern_names"] = pattern_names
    results["n_tangent_directions"] = D
    results["batch_graphs"] = B
    return results


def short_nve_rollout(model, ref_graph, steps=30):
    """Deterministic 150 fs no-thermostat/no-momentum rollout with periodic edge rebuild."""
    g = copy.deepcopy(ref_graph)
    g.pos = g.pos.float().clone()
    g.velocities = g.velocities.float().clone()
    g.batch = torch.zeros(g.pos.shape[0], dtype=torch.long)
    N = g.pos.shape[0]
    z = np.where(np.arange(N) % 3 == 0, 8, 1)
    masses = np.where(z == 1, 1.008, 15.999)
    mol = np.repeat(np.arange(N // 3), 3)
    cell = g.cell.detach().cpu().numpy().astype(np.float64).reshape(3, 3)
    def ke_parts(q, v):
        mp = motion_partition(q.detach().cpu().numpy().astype(np.float64),
                              v.detach().cpu().numpy().astype(np.float64),
                              cell, z, masses, mol)
        return {k: float(np.mean(mp[k])) for k in ("translation_eV", "rotation_eV", "internal_eV", "total_KE_eV")}
    e0 = ke_parts(g.pos, g.velocities)
    finite = True
    for step in range(steps):
        with torch.no_grad():
            out = model(g)
        dq = out["displacements"].detach()
        vn = out["velocities"].detach()
        if not (bool(torch.isfinite(dq).all()) and bool(torch.isfinite(vn).all())):
            finite = False; break
        g.pos = wrap_positions_back_to_box_torch(g.pos + dq, g.cell.reshape(3, 3))
        g.velocities = vn
        g.edge_index, g.shifts = S.fast_periodic_edges_graph(g.pos, g.cell, float(model.cfg.cutoff_angstrom))
    e1 = ke_parts(g.pos, g.velocities) if finite else None
    out = {"steps": steps, "duration_ps": steps * H_FS / 1000.0, "finite": finite,
           "initial_KE": e0, "final_KE": e1}
    if e1 is not None:
        out["delta_total_KE_eV"] = e1["total_KE_eV"] - e0["total_KE_eV"]
        out["delta_internal_eV"] = e1["internal_eV"] - e0["internal_eV"]
        out["delta_translation_eV"] = e1["translation_eV"] - e0["translation_eV"]
        out["delta_rotation_eV"] = e1["rotation_eV"] - e0["rotation_eV"]
        out["relative_delta_total_KE"] = out["delta_total_KE_eV"] / max(abs(e0["total_KE_eV"]), 1e-30)
    return out


def behavior_map():
    bm = {}
    for seed in SEED_NAMES:
        # B from Round-15 analyzer per-trajectory metrics (two starts averaged)
        ds = []
        for init in ("val0", "val600"):
            p = R.OUT / "p2_rollouts/analysis" / f"{seed}_B_{init}" / "metrics.json"
            if p.exists():
                m = json.loads(p.read_text())
                ds.append({"D_raw": m["D_raw_A2_per_ps"],
                           "D_abs_error": m["D_abs_error_vs_0.189463"],
                           "KE_internal": m["temperature_and_KE"]["per_frame_values"]["internal_eV"]["mean"],
                           "KE_total": m["temperature_and_KE"]["per_frame_values"]["total_KE_eV"]["mean"],
                           "RDF_RMSE": m["rdf_OO"]["rmse_vs_same_window_reference"],
                           "orientation_abs_dev": m["orientation_correlation"]["abs_deviation_vs_same_window_reference"]})
        if ds:
            bm[(seed, "B")] = {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}
    agg_path = R.OUT / "p2_rollouts/analysis/aggregate.json"
    if agg_path.exists():
        agg = json.loads(agg_path.read_text())
        for seed in SEED_NAMES:
            for arm in ("T0", "T1", "T2"):
                s = agg["seed_arm_summary"].get(seed, {}).get(arm, {})
                if s.get("mean_D_raw_A2_per_ps") is not None:
                    bm[(seed, arm)] = {
                        "D_raw": s.get("mean_D_raw_A2_per_ps"),
                        "D_abs_error": s.get("mean_D_abs_error_A2_per_ps"),
                        "KE_internal": s.get("mean_KE_internal_eV"),
                        "KE_total": s.get("mean_KE_total_eV"),
                        "RDF_RMSE": s.get("mean_rdf_OO_rmse"),
                        "orientation_abs_dev": s.get("mean_orientation_abs_deviation_ps"),
                    }
    # Keys are model IDs "<arm>_<seed>" to match checkpoint_table item["id"].
    return {f"{k[1]}_{k[0]}": v for k, v in bm.items()}


def spearman(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]; y = y[mask]
    if len(x) < 3:
        return None
    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=float)
        i = 0
        while i < len(v):
            j = i + 1
            while j < len(v) and v[order[j]] == v[order[i]]:
                j += 1
            r[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        return r
    rx = rank(x); ry = rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def make_correlations(items):
    # flattened flat records: item index, diagnostic scalar, behavior scalar
    diag_keys = []
    for it in items:
        diag = it.get("symplectic", {})
        for k in (1, 2, 4):
            if f"k{k}" in diag:
                diag_keys += [f"symplectic_k{k}_relative_frobenius_defect",
                              f"symplectic_k{k}_mean_pattern_pair_defect",
                              f"symplectic_k{k}_cross_pattern_leakage_rms"]
        diag_keys += ["mass_weighted_loss", "position_RMSE_A", "velocity_RMSE_A_fs",
                      "one_step_internal_KE_bias_eV", "one_step_total_KE_bias_eV",
                      "short_nve_delta_total_KE_eV", "short_nve_relative_delta_total_KE",
                      "short_nve_delta_internal_eV", "short_nve_delta_translation_eV",
                      "short_nve_delta_rotation_eV"]
    diag_keys = sorted(set(diag_keys))
    behaviors = ["D_raw", "D_abs_error", "KE_internal", "KE_total",
                 "RDF_RMSE", "orientation_abs_dev"]
    rows = []
    for it in items:
        b = it.get("behavior") or {}
        d = {}
        sym = it.get("symplectic", {})
        for k in (1, 2, 4):
            sk = sym.get(f"k{k}", {})
            if sk:
                d[f"symplectic_k{k}_relative_frobenius_defect"] = sk.get("relative_frobenius_defect")
                d[f"symplectic_k{k}_mean_pattern_pair_defect"] = float(np.mean(sk.get("canonical_pair_abs_deviation", [np.nan])))
                d[f"symplectic_k{k}_cross_pattern_leakage_rms"] = sk.get("cross_pattern_leakage_rms")
        loss = it.get("one_step_loss", {})
        d["mass_weighted_loss"] = loss.get("mass_weighted_loss")
        d["position_RMSE_A"] = loss.get("position_RMSE_A")
        d["velocity_RMSE_A_fs"] = loss.get("velocity_RMSE_A_fs")
        for k in ("one_step_internal_KE_bias_eV", "one_step_total_KE_bias_eV"):
            d[k] = it.get("one_step_mode_bias", {}).get(k)
        nve = it.get("short_nve", {})
        d["short_nve_delta_total_KE_eV"] = nve.get("delta_total_KE_eV")
        d["short_nve_relative_delta_total_KE"] = nve.get("relative_delta_total_KE")
        d["short_nve_delta_internal_eV"] = nve.get("delta_internal_eV")
        d["short_nve_delta_translation_eV"] = nve.get("delta_translation_eV")
        d["short_nve_delta_rotation_eV"] = nve.get("delta_rotation_eV")
        rows.append((it["id"], d, b))
    base_ids = [r[0] for r in rows if r[0].startswith("B_") or "_T" in r[0]]
    # include only B_ and T* (12 models) for behavior correlations; A lacks behavior
    sel = [r for r in rows if (r[2] and r[1])]
    out = {}
    for dk in diag_keys:
        for bk in behaviors:
            xs = [r[1].get(dk) for r in sel]
            ys = [r[2].get(bk) for r in sel]
            if all(v is None for v in xs):
                continue
            clean = [(a, b) for a, b in zip(xs, ys) if a is not None and b is not None]
            if len(clean) < 3:
                continue
            out[f"{dk}__vs__{bk}"] = {
                "n": len(clean), "spearman_rho": spearman([a for a, _ in clean], [b for _, b in clean]),
                "pearson_r": float(np.corrcoef([a for a, _ in clean], [b for _, b in clean])[0, 1]),
            }
    # exclude known physically collapsed T1_seed2
    sel_no_out = [r for r in sel if r[0] != "T1_seed2"]
    out_no = {}
    for dk in diag_keys:
        for bk in behaviors:
            clean = [(r[1].get(dk), r[2].get(bk)) for r in sel_no_out
                     if r[1].get(dk) is not None and r[2].get(bk) is not None]
            if len(clean) >= 3:
                out_no[f"{dk}__vs__{bk}"] = {
                    "n": len(clean), "spearman_rho": spearman([a for a, _ in clean], [b for _, b in clean]),
                    "pearson_r": float(np.corrcoef([a for a, _ in clean], [b for _, b in clean])[0, 1])}
    return {"all_12_models": out, "exclude_T1_seed2": out_no}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated checkpoint IDs for quick test")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eps", type=float, default=2e-2)
    ap.add_argument("--skip-symplectic", action="store_true")
    ap.add_argument("--skip-nve", action="store_true")
    ap.add_argument("--skip-param-path", action="store_true")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--eps-convergence", action="store_true")
    ap.add_argument("--flatness-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    cfg = json.loads(CONFIG.read_text())
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    train_graphs, val_graphs = load_probe_graphs()
    probe_graphs = train_graphs + val_graphs
    ref_graph = train_graphs[0]
    items = checkpoint_table(cfg)
    if args.only:
        wanted = set(args.only.split(","))
        items = [it for it in items if it["id"] in wanted]
    behavior = behavior_map()
    pattern_names, patterns = build_probe_patterns(ref_graph)
    print(json.dumps({"event": "probe_ready", "n_models": len(items),
                      "patterns": pattern_names, "eps": args.eps}), flush=True)
    # parameter flatness first (needs all B/T0)
    flatness = {}
    if not args.skip_param_path:
        flatness, payload_cache = parameter_flatness(items, probe_graphs)
        print(json.dumps({"event": "flatness_done", "elapsed_s": time.time()-t0}), flush=True)
    else:
        payload_cache = {}
    if args.flatness_only:
        suf = ("_" + args.suffix) if args.suffix else ""
        payload = {
            "config_sha256": R.sha256_file(CONFIG),
            "probe_graphs_sha256": R.sha256_file(OUT / "probe_graphs.pt"),
            "checkpoint_ids": [it["id"] for it in items],
            "flatness": flatness,
            "no_training_updates": 0,
            "test_split_used": False,
        }
        (OUT / f"flatness{suf}.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
        print(json.dumps({"event": "flatness_only_done", "elapsed_s": time.time() - t0,
                          "json": str(OUT / f"flatness{suf}.json")}, indent=2), flush=True)
        return
    for item in items:
        it0 = time.time()
        payload = payload_cache.get(item["id"])
        if payload is None:
            payload = torch.load(item["path"], map_location="cpu", weights_only=False)
            payload_cache[item["id"]] = payload
        model, model_cfg = load_model_from_payload(payload)
        item["one_step_loss"] = mass_weighted_loss_on_graphs(model, model_cfg, probe_graphs)
        item["one_step_mode_bias"] = one_step_mode_energy_bias(model, model_cfg, train_graphs)
        item["one_step_internal_KE_bias_eV"] = item["one_step_mode_bias"]["internal_eV"]
        item["one_step_total_KE_bias_eV"] = item["one_step_mode_bias"]["total_KE_eV"]
        if not args.skip_symplectic:
            item["symplectic"] = symplectic_probe_one_checkpoint(
                model, ref_graph, patterns, pattern_names, eps=args.eps, k_steps=(1, 2, 4))
        if not args.skip_nve:
            item["short_nve"] = short_nve_rollout(model, ref_graph, steps=30)
        item["behavior"] = behavior.get(item["id"])
        item["elapsed_s"] = time.time() - it0
        print(json.dumps({"event": "model_done", "id": item["id"],
                          "loss": item["one_step_loss"]["mass_weighted_loss"],
                          "sym_k1": item.get("symplectic", {}).get("k1", {}).get("relative_frobenius_defect"),
                          "nve_dKE": item.get("short_nve", {}).get("delta_total_KE_eV"),
                          "elapsed_s": item["elapsed_s"],
                          "total_s": time.time()-t0}), flush=True)
    eps_conv = None
    if args.eps_convergence:
        # quick convergence on first B checkpoint, k=1 only, several eps
        bid = next((it for it in items if it["id"].startswith("B_")), None)
        if bid:
            payload = torch.load(bid["path"], map_location="cpu", weights_only=False)
            model, _ = load_model_from_payload(payload)
            eps_conv = {}
            for eps in [2e-3, 5e-3, 1e-2, 2e-2, 4e-2]:
                r = symplectic_probe_one_checkpoint(model, ref_graph, patterns, pattern_names,
                                                    eps=eps, k_steps=(1, 2))
                eps_conv[str(eps)] = {k: r[k]["relative_frobenius_defect"] for k in ("k1", "k2") if k in r}
            print(json.dumps({"event": "eps_convergence", **eps_conv}), flush=True)
    corr = make_correlations(items)
    result = {
        "config": cfg,
        "config_sha256": R.sha256_file(CONFIG),
        "probe_graphs_sha256": R.sha256_file(OUT / "probe_graphs.pt"),
        "software": {"torch": torch.__version__, "threads": args.threads},
        "elapsed_s": time.time() - t0,
        "eps": args.eps,
        "eps_convergence": eps_conv,
        "models": items,
        "flatness": flatness,
        "correlations": corr,
        "no_training_updates": 0,
        "test_split_used": False,
    }
    suf = ("_" + args.suffix) if args.suffix else ""
    (OUT / f"diagnostics{suf}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    # flat CSV
    rows = []
    for it in items:
        row = {
            "id": it["id"], "arm": it["arm"], "seed": it["seed"],
            "checkpoint": it["relpath"], "checkpoint_sha256": it["sha256"],
            "mass_weighted_loss": it["one_step_loss"]["mass_weighted_loss"],
            "position_RMSE_A": it["one_step_loss"]["position_RMSE_A"],
            "velocity_RMSE_A_fs": it["one_step_loss"]["velocity_RMSE_A_fs"],
            "one_step_internal_KE_bias_eV": it["one_step_internal_KE_bias_eV"],
            "one_step_total_KE_bias_eV": it["one_step_total_KE_bias_eV"],
            "param_distance_rel_to_B": it.get("parameter_distance_to_same_seed_B_rel"),
            "param_cosine_to_B": it.get("parameter_cosine_to_same_seed_B"),
            "short_nve_delta_total_KE_eV": it.get("short_nve", {}).get("delta_total_KE_eV"),
            "short_nve_relative_delta_total_KE": it.get("short_nve", {}).get("relative_delta_total_KE"),
            "short_nve_delta_internal_eV": it.get("short_nve", {}).get("delta_internal_eV"),
        }
        sym = it.get("symplectic", {})
        for k in (1, 2, 4):
            sk = sym.get(f"k{k}", {})
            row[f"symplectic_k{k}_rel_frob"] = sk.get("relative_frobenius_defect")
            row[f"symplectic_k{k}_pair_defect_mean"] = (float(np.mean(sk["canonical_pair_abs_deviation"]))
                                                         if sk.get("canonical_pair_abs_deviation") else None)
            row[f"symplectic_k{k}_cross_leak_rms"] = sk.get("cross_pattern_leakage_rms")
            row[f"symplectic_k{k}_det_ratio"] = sk.get("det_Sk_over_det_S0")
            for p in pattern_names:
                row[f"symplectic_k{k}_pairdef_{p}"] = sk.get("pattern_pair_defect", {}).get(p)
        b = it.get("behavior") or {}
        for k in ("D_raw", "D_abs_error", "KE_internal", "KE_total", "RDF_RMSE", "orientation_abs_dev"):
            row[f"behavior_{k}"] = b.get(k)
        rows.append(row)
    if rows:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys: keys.append(k)
        with open(OUT / f"diagnostics{suf}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(json.dumps({"event": "diagnostics_done", "elapsed_s": time.time()-t0,
                      "n_models": len(items), "json": str(OUT / f"diagnostics{suf}.json"),
                      "csv": str(OUT / f"diagnostics{suf}.csv")}, indent=2), flush=True)

if __name__ == "__main__":
    main()
