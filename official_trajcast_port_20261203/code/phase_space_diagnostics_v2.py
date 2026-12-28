"""Corrected frozen-weight phase-space diagnostics v2 (NO training).

Fixes the v1 probe-pattern degeneracy:
  v1 built local_collective_mixed = local_internal + 0.85*long_wave_collective
  and then Gram-Schmidt normalised four directions. The fourth direction lies
  exactly in the span of the first and third, so only a floating-point residual
  (~1e-17) was normalised, producing an arbitrary probe direction and
  s0_expected_max_abs_err 0.43-0.82.

v2 keeps only the three linearly independent patterns:
  local_internal, local_rotation, long_wave_collective
and performs explicit float64 basis construction with rank / singular-value /
pre-normalisation residual checks. Near-zero or linearly dependent directions
raise immediately; they are never silently normalised. Every Sk, S0,
cross-pattern block and orthonormal basis is saved so all downstream numbers
can be recomputed without re-running any model.

Stages:
  main       : 12 checkpoints (B/T0/T1/T2 x seed1-3), one-step loss, mode bias,
               30-step NVE, symplectic probe on TRAIN0 for k=1/2/4, plus
               epsilon convergence for B_seed1.
  replicate  : 12 checkpoints x 8 TRAIN/VAL frames x k=1/2/4, full tensors saved.
  branch     : 12 checkpoints x {full, collective_off, proposal_only} x 8 frames
               x k=1/2/4, plus one-step loss/mode bias/NVE for the branch
               ablation on the primary probe frame.
  finalize   : merge shards, compute correlations/summaries, write manifests.

No optimizer step, no new rollout, no TEST split.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round15_stats as S
import phase_space_diagnostics as PSD
from physics.water_motion import motion_partition

ROOT = R.ROOT
OUT = ROOT / "results/phase_space_diagnostics_v2"
CONFIG = ROOT / "configs/phase_space_diagnostics_v2.json"
H_FS = 5.0
SEED_NAMES = ["seed1", "seed2", "seed3"]
ARM_ORDER = ["B", "T0", "T1", "T2"]
PATTERN_NAMES = ("local_internal", "local_rotation", "long_wave_collective")
ORTHO_TOL = 1e-10
S0_TOL = 1e-10
MIN_RESIDUAL_NORM = 1e-6
RANK_RTOL = 1e-12


def _ensure_out():
    for sub in ("tensors", "shards", "logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)


def checkpoint_items(cfg, only=None):
    items = PSD.checkpoint_table(cfg)
    items = [it for it in items if it["arm"] in ARM_ORDER]
    if only:
        wanted = set(only.split(","))
        items = [it for it in items if it["id"] in wanted]
    return items


def _raw_probe_patterns(ref_graph, seed=20261228):
    """Return the three independent mass-weighted probe patterns (float64)."""
    from motion_loss import decompose_modes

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
        norm = float(np.linalg.norm(pat))
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("degenerate raw probe pattern before normalization")
        return pat / norm

    pats = {
        "local_internal": to_pattern(p["internal"].cpu().numpy()),
        "local_rotation": to_pattern(p["rotation"].cpu().numpy()),
    }
    x = q0[:, 0] / cell[0, 0]
    ph = 2.0 * np.pi * x + 0.37
    u_col = np.stack([0.30 * np.sin(ph + 0.2),
                      1.00 * np.sin(ph),
                      0.45 * np.cos(ph + 0.1)], axis=1)
    pats["long_wave_collective"] = to_pattern(u_col)
    return pats


def orthonormalize_pattern_patterns(patterns, names, min_residual_norm=MIN_RESIDUAL_NORM,
                                    ortho_tol=ORTHO_TOL, rank_rtol=RANK_RTOL):
    """Orthonormalise candidate patterns with explicit rank/residual checks.

    Parameters
    ----------
    patterns : array-like [P, D] or dict name->vector
    names : ordered pattern names
    Returns (Q [P,D] float64, diagnostics dict).
    Raises ValueError if any raw pattern is non-finite/zero, if the singular
    rank is below P, if the smallest singular value is degenerate, or if any
    pre-normalisation Gram-Schmidt residual is below min_residual_norm.
    """
    if isinstance(patterns, dict):
        X = np.stack([np.asarray(patterns[n], dtype=np.float64) for n in names], axis=0)
    else:
        X = np.asarray(patterns, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] != len(names):
        raise ValueError(f"pattern matrix shape mismatch {X.shape} vs {len(names)} names")
    if not np.isfinite(X).all():
        raise ValueError("non-finite probe pattern input")
    raw_norms = np.linalg.norm(X, axis=1)
    if np.any(raw_norms < 1e-12):
        bad = [names[i] for i in range(len(names)) if raw_norms[i] < 1e-12]
        raise ValueError(f"near-zero probe pattern(s) before normalization: {bad}")
    # SVD rank / singular-value audit (float64)
    sv = np.linalg.svd(X, compute_uv=False)
    s_max = float(sv[0]) if sv.size else 0.0
    rank = int(np.sum(sv > max(s_max * rank_rtol, 1e-14)))
    if rank < len(names):
        raise ValueError(
            f"linearly dependent probe patterns: rank {rank} < {len(names)}, "
            f"singular_values={sv.tolist()}")
    if float(sv[-1]) < min_residual_norm:
        raise ValueError(
            f"degenerate probe basis: smallest singular value {float(sv[-1]):.3e} "
            f"< {min_residual_norm:.1e} (singular_values={sv.tolist()})")
    # Sequential modified Gram-Schmidt with two reorthogonalization passes.
    basis = []
    residuals = []
    for name, row in zip(names, X):
        v = row.copy()
        for _ in range(2):
            for b in basis:
                v = v - np.dot(v, b) * b
        res_norm = float(np.linalg.norm(v))
        residuals.append(res_norm)
        if not np.isfinite(res_norm) or res_norm < min_residual_norm:
            raise ValueError(
                f"probe direction {name!r} has pre-normalization residual norm "
                f"{res_norm:.3e} < {min_residual_norm:.1e}; refusing silent normalization")
        basis.append(v / res_norm)
    Q = np.stack(basis, axis=0)
    ortho_err = float(np.max(np.abs(Q @ Q.T - np.eye(len(names)))))
    if not np.isfinite(ortho_err) or ortho_err >= ortho_tol:
        raise RuntimeError(f"probe basis not orthonormal in float64: max|QQ^T-I|={ortho_err:.3e}")
    diag = {
        "pattern_names": list(names),
        "n_patterns": len(names),
        "raw_norms": raw_norms.tolist(),
        "singular_values": sv.tolist(),
        "s_max": s_max,
        "s_min": float(sv[-1]),
        "rank": rank,
        "pre_normalization_residual_norms": residuals,
        "min_residual_norm_threshold": min_residual_norm,
        "orthonormality_max_abs_err": ortho_err,
        "orthonormality_threshold": ortho_tol,
        "rank_rtol": rank_rtol,
    }
    return Q, diag


def build_probe_patterns_v2(ref_graph, seed=20261228):
    raw = _raw_probe_patterns(ref_graph, seed=seed)
    Q, diag = orthonormalize_pattern_patterns(raw, list(PATTERN_NAMES))
    diag["basis_coordinates"] = "mass-weighted sqrt(M)*q, COM-projected, float64"
    diag["seed"] = seed
    return list(PATTERN_NAMES), Q, diag


def symplectic_probe_v2(model, ref_graph, patterns, pattern_names,
                        eps=0.02, k_steps=(1, 2, 4), check_tols=True):
    """Central-difference tangent map in mass-weighted (q,p) coordinates.

    Returns complete S0, S0_expected, every Sk, tangent derivative rows A_j,
    canonical pair values, cross-pattern block norms and matrices.
    Explicitly raises if |S0 - Omega_probe| >= 1e-10.
    """
    N = ref_graph.pos.shape[0]
    dim = 3 * N
    masses = ref_graph.atomic_masses.detach().cpu().double().numpy().reshape(-1)
    sqrtm_np = np.sqrt(masses)[:, None]
    q0 = ref_graph.pos.detach().cpu().numpy().astype(np.float64)
    v0 = ref_graph.velocities.detach().cpu().numpy().astype(np.float64)
    P = len(pattern_names)
    patterns = np.asarray(patterns, dtype=np.float64).reshape(P, N, 3)
    dirs = []
    for p in range(P):
        dirs.append((True, patterns[p]))
        dirs.append((False, patterns[p]))
    D = len(dirs)
    B = 1 + 2 * D
    q_init = np.tile(q0, (B, 1, 1))
    v_init = np.tile(v0, (B, 1, 1))
    for j, (is_q, pat) in enumerate(dirs):
        plus = 1 + 2 * j
        minus = 2 + 2 * j
        if is_q:
            dq = eps * pat / sqrtm_np
            q_init[plus] += dq
            q_init[minus] -= dq
        else:
            dv = eps * pat / (H_FS * sqrtm_np)
            v_init[plus] += dv
            v_init[minus] -= dv
    batch = Batch.from_data_list([copy.deepcopy(ref_graph) for _ in range(B)])
    batch.pos = torch.tensor(q_init.reshape(-1, 3), dtype=torch.float32)
    batch.velocities = torch.tensor(v_init.reshape(-1, 3), dtype=torch.float32)

    def flatten_x(pos_flat, vel_flat):
        pos = pos_flat.detach().cpu().numpy().astype(np.float64).reshape(B, N, 3)
        vel = vel_flat.detach().cpu().numpy().astype(np.float64).reshape(B, N, 3)
        xq = (np.sqrt(masses)[None, :, None] * pos).reshape(B, dim)
        xp = (H_FS * np.sqrt(masses)[None, :, None] * vel).reshape(B, dim)
        return np.concatenate([xq, xp], axis=1)

    Dvec = np.zeros((D, 2 * dim), dtype=np.float64)
    for j, (is_q, pat) in enumerate(dirs):
        if is_q:
            Dvec[j, :dim] = pat.reshape(-1)
        else:
            Dvec[j, dim:] = pat.reshape(-1)

    def inner_omega(a, b):
        aq, ap = a[..., :dim], a[..., dim:]
        bq, bp = b[..., :dim], b[..., dim:]
        return np.sum(aq * bp, axis=-1) - np.sum(ap * bq, axis=-1)

    def sym_matrix(rows):
        aq = rows[:, :dim]
        ap = rows[:, dim:]
        return aq @ ap.T - ap @ aq.T

    S0 = sym_matrix(Dvec)
    S0_expected = np.zeros((D, D), dtype=np.float64)
    for p in range(P):
        S0_expected[2 * p, 2 * p + 1] = 1.0
        S0_expected[2 * p + 1, 2 * p] = -1.0
    s0_err = float(np.max(np.abs(S0 - S0_expected)))
    if check_tols and not (np.isfinite(s0_err) and s0_err < S0_TOL):
        raise RuntimeError(f"S0 check failed: max|S0-Omega_probe|={s0_err:.3e} >= {S0_TOL:.1e}")

    results = {
        "eps": float(eps),
        "k_steps": list(k_steps),
        "pattern_names": list(pattern_names),
        "n_tangent_directions": D,
        "batch_graphs": B,
        "S0": S0.tolist(),
        "S0_expected": S0_expected.tolist(),
        "s0_expected_max_abs_err": s0_err,
        "s0_check_tolerance": S0_TOL,
        "s0_check_pass": bool(s0_err < S0_TOL),
    }
    max_step = max(k_steps)
    with torch.no_grad():
        for step in range(1, max_step + 1):
            out = model(batch)
            dq = out["displacements"].detach()
            vn = out["velocities"].detach()
            if not (bool(torch.isfinite(dq).all()) and bool(torch.isfinite(vn).all())):
                results["nonfinite"] = True
                results["nonfinite_step"] = step
                break
            batch.pos = batch.pos + dq
            batch.velocities = vn
            if step in k_steps:
                xout = flatten_x(batch.pos, batch.velocities)
                A = np.zeros((D, 2 * dim), dtype=np.float64)
                for j in range(D):
                    A[j] = (xout[1 + 2 * j] - xout[2 + 2 * j]) / (2.0 * eps)
                Sk = sym_matrix(A)
                diff = Sk - S0
                s0_norm = float(np.linalg.norm(S0))
                pair_vals = [float(Sk[2 * p, 2 * p + 1]) for p in range(P)]
                pair_err = [abs(v - 1.0) for v in pair_vals]
                cross_mask = np.ones((D, D), dtype=bool)
                for p in range(P):
                    cross_mask[2 * p, 2 * p + 1] = False
                    cross_mask[2 * p + 1, 2 * p] = False
                cross_norm = float(np.linalg.norm(diff[cross_mask]) / max(math.sqrt(2 * P), 1.0))
                pattern_pair_defect = {pattern_names[p]: float(pair_err[p]) for p in range(P)}
                cross_blocks = {}
                cross_block_matrices = {}
                for p in range(P):
                    for r in range(p + 1, P):
                        blk = diff[2 * p:2 * p + 2, 2 * r:2 * r + 2]
                        key = f"{pattern_names[p]}__{pattern_names[r]}"
                        cross_blocks[key] = float(np.linalg.norm(blk))
                        cross_block_matrices[key] = blk.tolist()
                try:
                    det_ratio = float(abs(np.linalg.det(Sk)) / max(abs(np.linalg.det(S0)), 1e-30))
                except Exception:
                    det_ratio = None
                results[f"k{step}"] = {
                    "Sk": Sk.tolist(),
                    "Sk_minus_S0": diff.tolist(),
                    "A": A.tolist(),
                    "relative_frobenius_defect": float(np.linalg.norm(diff) / max(s0_norm, 1e-30)),
                    "max_abs_defect": float(np.max(np.abs(diff))),
                    "canonical_pair_values": pair_vals,
                    "canonical_pair_abs_deviation": pair_err,
                    "pattern_pair_defect": pattern_pair_defect,
                    "cross_pattern_leakage_rms": cross_norm,
                    "cross_pattern_blocks": cross_blocks,
                    "cross_pattern_block_matrices": cross_block_matrices,
                    "det_Sk_over_det_S0": det_ratio,
                    "mean_direction_response_norm": float(np.linalg.norm(A, axis=1).mean()),
                }
    return results


class ZeroCollective(nn.Module):
    def forward(self, s, v, *args, **kwargs):
        return torch.zeros_like(s), torch.zeros_like(v)


class ZeroCorrectionHead(nn.Module):
    def forward(self, s, v):
        return s.new_zeros((s.shape[0], 2, 3))


def apply_variant(model, variant):
    if variant == "full":
        return model
    if variant == "collective_off":
        if model.collective is None:
            raise RuntimeError("model has no collective branch")
        model.collective = ZeroCollective()
        return model
    if variant == "proposal_only":
        model.correction_head = ZeroCorrectionHead()
        return model
    raise ValueError(variant)


def _save_npz(path, arrays):
    if not arrays:
        return
    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _key(*parts):
    return "__".join(str(p) for p in parts)


def run_main(args):
    _ensure_out()
    cfg = json.loads(CONFIG.read_text())
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    train_graphs, val_graphs = PSD.load_probe_graphs()
    probe_graphs = train_graphs + val_graphs
    ref_graph = train_graphs[0]
    names, patterns, basis_diag = build_probe_patterns_v2(ref_graph)
    print(json.dumps({"event": "basis_ready", "basis": basis_diag,
                      "elapsed_s": 0.0}), flush=True)
    items = checkpoint_items(cfg, args.only)
    behavior = PSD.behavior_map()
    rows = []
    tensors = {}
    t0 = time.time()
    eps_conv = None
    for item in items:
        it0 = time.time()
        payload = torch.load(item["path"], map_location="cpu", weights_only=False)
        model, model_cfg = PSD.load_model_from_payload(payload)
        item["one_step_loss"] = PSD.mass_weighted_loss_on_graphs(model, model_cfg, probe_graphs)
        item["one_step_mode_bias"] = PSD.one_step_mode_energy_bias(model, model_cfg, train_graphs)
        item["one_step_internal_KE_bias_eV"] = item["one_step_mode_bias"]["internal_eV"]
        item["one_step_total_KE_bias_eV"] = item["one_step_mode_bias"]["total_KE_eV"]
        if not args.skip_symplectic:
            sym = symplectic_probe_v2(model, ref_graph, patterns, names,
                                      eps=args.eps, k_steps=(1, 2, 4))
            item["symplectic"] = sym
            tensors[_key("basis", item["id"])] = patterns.reshape(len(names), -1)
        if not args.skip_nve:
            item["short_nve"] = PSD.short_nve_rollout(model, ref_graph, steps=30)
        item["behavior"] = behavior.get(item["id"]) or PSD.behavior_map().get(item["id"])
        item["elapsed_s"] = time.time() - it0
        item["basis_diagnostics"] = basis_diag
        rows.append(item)
        print(json.dumps({
            "event": "model_done", "id": item["id"],
            "loss": item["one_step_loss"]["mass_weighted_loss"],
            "sym_k1": item.get("symplectic", {}).get("k1", {}).get("relative_frobenius_defect"),
            "S0_err": item.get("symplectic", {}).get("s0_expected_max_abs_err"),
            "elapsed_s": item["elapsed_s"], "total_s": time.time() - t0,
        }), flush=True)
        if args.eps_convergence and item["id"] == args.eps_model:
            eps_conv = {}
            for eps in [0.002, 0.005, 0.01, 0.02, 0.04]:
                r = symplectic_probe_v2(model, ref_graph, patterns, names,
                                        eps=eps, k_steps=(1, 2, 4))
                eps_conv[str(eps)] = {
                    "s0_expected_max_abs_err": r["s0_expected_max_abs_err"],
                    "k1_relative_frobenius_defect": r["k1"]["relative_frobenius_defect"],
                    "k2_relative_frobenius_defect": r["k2"]["relative_frobenius_defect"],
                    "k4_relative_frobenius_defect": r["k4"]["relative_frobenius_defect"],
                }
            print(json.dumps({"event": "eps_convergence", "model": item["id"], **eps_conv}),
                  flush=True)
    # save complete tensors
    npz = {}
    for item in rows:
        sym = item.get("symplectic") or {}
        if not sym:
            continue
        mid = item["id"]
        npz[_key("S0", mid)] = np.asarray(sym["S0"], dtype=np.float64)
        npz[_key("S0_expected", mid)] = np.asarray(sym["S0_expected"], dtype=np.float64)
        npz[_key("basis", mid)] = patterns
        for k in (1, 2, 4):
            kk = f"k{k}"
            if kk in sym:
                npz[_key("Sk", mid, kk)] = np.asarray(sym[kk]["Sk"], dtype=np.float64)
                npz[_key("A", mid, kk)] = np.asarray(sym[kk]["A"], dtype=np.float64)
    _save_npz(OUT / "tensors" / f"main_tensors{args.suffix}.npz", npz)
    # correlations use our own corrected items; identical formula to v1
    corr = PSD.make_correlations(rows)
    # augmented correlation extraction for the pre-specified check table
    check = {}
    for k in (1, 2, 4):
        for b in ("D_raw", "D_abs_error", "KE_internal"):
            dk = f"symplectic_k{k}_relative_frobenius_defect"
            rec = corr.get("exclude_T1_seed2", {}).get(f"{dk}__vs__{b}")
            check[f"k{k}_rho_{b}"] = None if rec is None else rec["spearman_rho"]
    result = {
        "round": "post_round15_frozen_weight_phase_space_diagnostics_v2",
        "config": cfg,
        "config_sha256": R.sha256_file(CONFIG),
        "probe_graphs_sha256": R.sha256_file(PSD.OUT / "probe_graphs.pt"),
        "software": {"torch": torch.__version__, "threads": args.threads},
        "elapsed_s": time.time() - t0,
        "eps": args.eps,
        "eps_convergence": eps_conv,
        "basis_diagnostics": basis_diag,
        "models": rows,
        "correlations": corr,
        "pre_registered_correlation_check": check,
        "no_training_updates": 0,
        "test_split_used": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out_json = OUT / f"diagnostics_v2{args.suffix}.json"
    out_json.write_text(json.dumps(result, indent=2, default=str) + "\n")
    # flat CSV
    keys = [
        "id", "arm", "seed", "checkpoint", "checkpoint_sha256",
        "mass_weighted_loss", "position_RMSE_A", "velocity_RMSE_A_fs",
        "one_step_internal_KE_bias_eV", "one_step_total_KE_bias_eV",
        "short_nve_delta_total_KE_eV", "short_nve_delta_internal_eV",
    ]
    for k in (1, 2, 4):
        keys += [f"k{k}_relative_frobenius_defect", f"k{k}_max_abs_defect",
                 f"k{k}_pair_defect_mean", f"k{k}_cross_pattern_leakage_rms",
                 f"k{k}_det_Sk_over_det_S0"]
    for name in names:
        for k in (1, 2, 4):
            keys.append(f"k{k}_pairdef_{name}")
    for bk in ("D_raw", "D_abs_error", "KE_internal", "KE_total", "RDF_RMSE", "orientation_abs_dev"):
        keys.append(f"behavior_{bk}")
    with open(OUT / f"diagnostics_v2{args.suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for it in rows:
            row = {
                "id": it["id"], "arm": it["arm"], "seed": it["seed"],
                "checkpoint": it["relpath"], "checkpoint_sha256": it["sha256"],
                "mass_weighted_loss": it["one_step_loss"]["mass_weighted_loss"],
                "position_RMSE_A": it["one_step_loss"]["position_RMSE_A"],
                "velocity_RMSE_A_fs": it["one_step_loss"]["velocity_RMSE_A_fs"],
                "one_step_internal_KE_bias_eV": it["one_step_internal_KE_bias_eV"],
                "one_step_total_KE_bias_eV": it["one_step_total_KE_bias_eV"],
                "short_nve_delta_total_KE_eV": it.get("short_nve", {}).get("delta_total_KE_eV"),
                "short_nve_delta_internal_eV": it.get("short_nve", {}).get("delta_internal_eV"),
            }
            sym = it.get("symplectic", {})
            for k in (1, 2, 4):
                sk = sym.get(f"k{k}", {})
                row[f"k{k}_relative_frobenius_defect"] = sk.get("relative_frobenius_defect")
                row[f"k{k}_max_abs_defect"] = sk.get("max_abs_defect")
                row[f"k{k}_pair_defect_mean"] = (float(np.mean(sk["canonical_pair_abs_deviation"]))
                                                 if sk.get("canonical_pair_abs_deviation") else None)
                row[f"k{k}_cross_pattern_leakage_rms"] = sk.get("cross_pattern_leakage_rms")
                row[f"k{k}_det_Sk_over_det_S0"] = sk.get("det_Sk_over_det_S0")
                for name in names:
                    row[f"k{k}_pairdef_{name}"] = sk.get("pattern_pair_defect", {}).get(name)
            b = it.get("behavior") or {}
            for bk in ("D_raw", "D_abs_error", "KE_internal", "KE_total", "RDF_RMSE", "orientation_abs_abs_dev" if False else "orientation_abs_dev"):
                row[f"behavior_{bk}"] = b.get(bk)
            w.writerow(row)
    print(json.dumps({"event": "main_done", "n_models": len(rows),
                      "elapsed_s": time.time() - t0, "json": str(out_json),
                      "correlation_check": check}, indent=2), flush=True)


def _frames_from_probe(n_train=4, n_val=4):
    train_graphs, val_graphs = PSD.load_probe_graphs()
    frames = []
    for i in range(n_train):
        frames.append({"frame_id": f"train{i}", "split": "train", "graph": train_graphs[i]})
    for i in range(n_val):
        frames.append({"frame_id": f"val{i}", "split": "val", "graph": val_graphs[i]})
    return frames


def run_replicate(args, mode="replicate"):
    _ensure_out()
    cfg = json.loads(CONFIG.read_text())
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    frames = _frames_from_probe()
    if getattr(args, "frames", "all") == "train0":
        frames = frames[:1]
    frame_bases = {}
    for fr in frames:
        names, pats, bdiag = build_probe_patterns_v2(fr["graph"])
        frame_bases[fr["frame_id"]] = (names, pats, bdiag)
    items = checkpoint_items(cfg, args.only)
    variants = ["full"] if mode == "replicate" else ["full", "collective_off", "proposal_only"]
    behavior = PSD.behavior_map()
    rows = []
    tensors = {}
    tensors_json = {}
    t0 = time.time()
    train_graphs, val_graphs = PSD.load_probe_graphs()
    probe_graphs = train_graphs + val_graphs
    for item in items:
        payload = torch.load(item["path"], map_location="cpu", weights_only=False)
        for variant in variants:
            model, model_cfg = PSD.load_model_from_payload(payload)
            apply_variant(model, variant)
            if mode == "branch" and item["id"] == items[0]["id"] and variant == "full":
                pass
            for fr in frames:
                it0 = time.time()
                names, pats, bdiag = frame_bases[fr["frame_id"]]
                sym = symplectic_probe_v2(model, fr["graph"], pats, names,
                                          eps=args.eps, k_steps=(1, 2, 4))
                row = {
                    "id": item["id"], "arm": item["arm"], "seed": item["seed"],
                    "variant": variant, "frame_id": fr["frame_id"], "split": fr["split"],
                    "eps": args.eps,
                    "checkpoint": item["relpath"], "checkpoint_sha256": item["sha256"],
                    "s0_expected_max_abs_err": sym["s0_expected_max_abs_err"],
                    "s0_check_pass": sym["s0_check_pass"],
                    "basis_orthonormality_max_abs_err": bdiag["orthonormality_max_abs_err"],
                    "basis_min_singular_value": bdiag["s_min"],
                    "basis_rank": bdiag["rank"],
                    "basis_min_pre_residual_norm": min(bdiag["pre_normalization_residual_norms"]),
                }
                for k in (1, 2, 4):
                    kk = f"k{k}"
                    sk = sym[kk]
                    row[f"{kk}_relative_frobenius_defect"] = sk["relative_frobenius_defect"]
                    row[f"{kk}_max_abs_defect"] = sk["max_abs_defect"]
                    row[f"{kk}_pair_defect_mean"] = float(np.mean(sk["canonical_pair_abs_deviation"]))
                    row[f"{kk}_cross_leakage_rms"] = sk["cross_pattern_leakage_rms"]
                    for name in names:
                        row[f"{kk}_pairdef_{name}"] = sk["pattern_pair_defect"][name]
                row["elapsed_s"] = time.time() - it0
                rows.append(row)
                mid = item["id"] if variant == "full" else f"{item['id']}__{variant}"
                npz = {
                    _key("S0", mid, fr["frame_id"]): np.asarray(sym["S0"], dtype=np.float64),
                    _key("S0_expected", mid, fr["frame_id"]): np.asarray(sym["S0_expected"], dtype=np.float64),
                    _key("basis", fr["frame_id"]): pats,
                }
                for k in (1, 2, 4):
                    npz[_key("Sk", mid, fr["frame_id"], f"k{k}")] = np.asarray(sym[f"k{k}"]["Sk"], dtype=np.float64)
                tensors.update(npz)
                tensors_json[_key(mid, fr["frame_id"])] = {
                    "S0": sym["S0"], "S0_expected": sym["S0_expected"],
                    "cross_pattern_blocks": {f"k{k}": sym[f"k{k}"]["cross_pattern_blocks"] for k in (1, 2, 4)},
                    "cross_pattern_block_matrices": {f"k{k}": sym[f"k{k}"]["cross_pattern_block_matrices"] for k in (1, 2, 4)},
                }
                print(json.dumps({"event": f"{mode}_row_done", "id": item["id"],
                                  "variant": variant, "frame": fr["frame_id"],
                                  "k1": row["k1_relative_frobenius_defect"],
                                  "S0_err": row["s0_expected_max_abs_err"],
                                  "elapsed_s": row["elapsed_s"],
                                  "total_s": time.time() - t0}), flush=True)
    _save_npz(OUT / "tensors" / f"{mode}_tensors{args.suffix}.npz", tensors)
    if mode == "branch":
        # Branch one-step loss, mode bias and 30-step NVE on train0 (matching
        # v1 branch ablation) using the corrected probe patterns not required.
        branch_rows = []
        ref_graph = train_graphs[0]
        for item in items:
            payload = torch.load(item["path"], map_location="cpu", weights_only=False)
            for variant in variants:
                it0 = time.time()
                model, model_cfg = PSD.load_model_from_payload(payload)
                apply_variant(model, variant)
                loss = PSD.mass_weighted_loss_on_graphs(model, model_cfg, probe_graphs)
                mode_bias = PSD.one_step_mode_energy_bias(model, model_cfg, train_graphs)
                nve = PSD.short_nve_rollout(model, ref_graph, steps=30)
                branch_rows.append({
                    "id": item["id"], "arm": item["arm"], "seed": item["seed"],
                    "variant": variant, "checkpoint": item["relpath"],
                    "checkpoint_sha256": item["sha256"],
                    "mass_weighted_loss": loss["mass_weighted_loss"],
                    "position_RMSE_A": loss["position_RMSE_A"],
                    "velocity_RMSE_A_fs": loss["velocity_RMSE_A_fs"],
                    "one_step_internal_KE_bias_eV": mode_bias["internal_eV"],
                    "one_step_total_KE_bias_eV": mode_bias["total_KE_eV"],
                    "nve_delta_total_KE_eV": nve.get("delta_total_KE_eV"),
                    "nve_delta_internal_eV": nve.get("delta_internal_eV"),
                    "elapsed_s": time.time() - it0,
                })
                print(json.dumps({"event": "branch_ablation_row_done", "id": item["id"],
                                  "variant": variant, "loss": loss["mass_weighted_loss"],
                                  "nve_dKE": nve.get("delta_total_KE_eV"),
                                  "elapsed_s": branch_rows[-1]["elapsed_s"],
                                  "total_s": time.time() - t0}), flush=True)
        (OUT / f"branch_ablation_v2{args.suffix}.json").write_text(json.dumps({
            "config_sha256": R.sha256_file(CONFIG),
            "training_updates": 0, "test_split_used": False,
            "threads": args.threads, "nve_steps": 30,
            "variants": variants, "rows": branch_rows,
            "elapsed_s": time.time() - t0,
        }, indent=2, default=str) + "\n")
        keys = list(branch_rows[0].keys())
        with open(OUT / f"branch_ablation_v2{args.suffix}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(branch_rows)
    result = {
        "stage": mode,
        "config_sha256": R.sha256_file(CONFIG),
        "probe_graphs_sha256": R.sha256_file(PSD.OUT / "probe_graphs.pt"),
        "frames": [{"frame_id": fr["frame_id"], "split": fr["split"]} for fr in frames],
        "eps": args.eps, "k_steps": [1, 2, 4],
        "variants": variants, "threads": args.threads,
        "frame_basis_diagnostics": {fid: bdiag for fid, (_, _, bdiag) in frame_bases.items()},
        "rows": rows,
        "tensors_json": tensors_json,
        "elapsed_s": time.time() - t0,
        "training_updates": 0, "test_split_used": False,
    }
    (OUT / f"{mode}_v2{args.suffix}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    if rows:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(OUT / f"{mode}_v2{args.suffix}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(json.dumps({"event": f"{mode}_done", "n_rows": len(rows),
                      "elapsed_s": time.time() - t0}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "replicate", "branch"], required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--skip-symplectic", action="store_true")
    ap.add_argument("--skip-nve", action="store_true")
    ap.add_argument("--eps-convergence", action="store_true")
    ap.add_argument("--eps-model", default="B_seed1")
    ap.add_argument("--frames", default="all", choices=["all", "train0"],
                    help="for branch controls: all 8 frames or primary TRAIN0 frame")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    if args.stage == "main":
        run_main(args)
    elif args.stage == "replicate":
        run_replicate(args, mode="replicate")
    elif args.stage == "branch":
        run_replicate(args, mode="branch")


if __name__ == "__main__":
    main()
