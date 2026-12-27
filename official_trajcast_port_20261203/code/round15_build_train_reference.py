"""Build frozen Round-15 TRAIN-only six-stat reference and save test batch.

Reads official Water 5 fs TRAIN cache only (5000 pairs), computes the existing
mass-orthogonal component projections in vectorized frame chunks using the
existing `decompose_modes`, and writes:
  results/round15/p1_training/train_stat_reference.json
  results/round15/p1_training/test_graphs8.pt   (8 distinct official TRAIN graphs
                                                  for repeatable preflight tests)
No VAL/TEST or rollout/derived-target data are read.
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round15_stats as S
from motion_loss import decompose_modes
from physics.units import KINETIC_TO_EV

OUT = R.OUT / "p1_training"

def summarize(A, I, F):
    A = np.asarray(A, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    n = len(A)
    mean = A.mean(axis=0)
    std_sample = A.std(axis=0, ddof=1)
    std_pop = A.std(axis=0, ddof=0)
    floor = 1e-8
    std_floor = np.maximum(std_sample, floor)
    init_mean = I.mean(axis=0); final_mean = F.mean(axis=0)
    diff = F - I
    diff_mean = diff.mean(axis=0); diff_std = diff.std(axis=0, ddof=1)
    se = diff_std / math.sqrt(len(diff))
    tstat = diff_mean / np.maximum(se, 1e-30)
    idx = np.arange(n, dtype=np.float64)
    slope = lambda y: float(np.polyfit(idx, np.asarray(y, dtype=np.float64), 1)[0])
    return {
        "n_frames": int(n),
        "stat_names": S.STAT_NAMES,
        "mean": mean.tolist(),
        "std_sample_ddof1": std_sample.tolist(),
        "std_population_ddof0": std_pop.tolist(),
        "std_floor": std_floor.tolist(),
        "std_floor_value": floor,
        "min_std_raw": float(std_sample.min()),
        "mean_abs_std": float(np.mean(std_sample)),
        "init_KE_components_mean_eV_per_mol": init_mean.tolist(),
        "final_KE_components_mean_eV_per_mol": final_mean.tolist(),
        "init_KE_components_std_eV_per_mol": I.std(axis=0, ddof=1).tolist(),
        "final_KE_components_std_eV_per_mol": F.std(axis=0, ddof=1).tolist(),
        "final_minus_init_KE_mean_eV_per_mol": diff_mean.tolist(),
        "final_minus_init_KE_std_eV_per_mol": diff_std.tolist(),
        "final_minus_init_KE_se_eV_per_mol": se.tolist(),
        "final_minus_init_KE_t": tstat.tolist(),
        "init_total_KE_mean_eV_per_mol": float(init_mean.sum()),
        "final_total_KE_mean_eV_per_mol": float(final_mean.sum()),
        "total_KE_drift_final_minus_init_eV_per_mol": float(diff_mean.sum()),
        "total_KE_frame_index_slope_initial_eV_per_mol_per_frame": slope(I.sum(axis=1)),
        "total_KE_frame_index_slope_final_eV_per_mol_per_frame": slope(F.sum(axis=1)),
        "preparation_state_stationarity_note": (
            "TRAIN pairs are official 5 fs consecutive pairs; initial/final component KE means, "
            "paired differences/t and frame-index slopes are recorded because the prepared split "
            "is not assumed strictly stationary."),
        "source": "official Water 5 fs TRAIN split only",
        "units": "six stats in eV per molecule; K end-state component kinetic energy; J component velocity-change energy",
    }

def chunk_stats(q0, v0, q1, v1, masses, cell, z):
    """q0.. [B,N,3], masses [N], cell [3,3], z [N] -> stats [B,6], KE0 [B,3], KE1 [B,3]."""
    B, N, _ = q0.shape
    nm = N // 3
    assert N % 3 == 0
    zz = z.reshape(-1).long()
    assert bool((zz.reshape(-1, 3)[:, 0] == 8).all() and (zz.reshape(-1, 3)[:, 1:] == 1).all())
    m = masses.reshape(-1).double()
    mol_base = torch.arange(nm).repeat_interleave(3)
    cell64 = cell.double()
    # Flatten frames with unique global molecule ids so one decompose_modes call
    # handles all molecules independently (no cross-frame or cross-molecule mixing).
    q0f = q0.reshape(-1, 3).double(); v0f = v0.reshape(-1, 3).double()
    q1f = q1.reshape(-1, 3).double(); v1f = v1.reshape(-1, 3).double()
    mf = m.repeat(B); mol_all = torch.cat([mol_base + b * nm for b in range(B)], 0)
    q0w = S.unwrap_water_geometry(q0f, mf, mol_all, cell64, z=zz.repeat(B))
    q1w = S.unwrap_water_geometry(q1f, mf, mol_all, cell64, z=zz.repeat(B))
    p0 = decompose_modes(q0w, v0f, mf, mol_all, cell64)
    p1 = decompose_modes(q1w, v1f, mf, mol_all, cell64)
    # per-atom velocity shapes [B,N,3]
    mass_b = m.reshape(nm, 3)
    def per_mol_ke(vel):
        vv = vel.reshape(B, nm, 3, 3).double()
        return 0.5 * KINETIC_TO_EV * (mass_b[None, :, :, None] * vv.square()).sum(dim=(2, 3))
    ke0 = torch.stack([per_mol_ke(p0[k]).mean(dim=1) for k in S.KEYS], 0).transpose(0, 1)  # B,3
    ke1 = torch.stack([per_mol_ke(p1[k]).mean(dim=1) for k in S.KEYS], 0).transpose(0, 1)
    j = []
    for k in S.KEYS:
        dv = (p1[k].double() - p0[k].double()).reshape(B, nm, 3, 3)
        j.append((0.5 * KINETIC_TO_EV * (mass_b[None, :, :, None] * dv.square()).sum(dim=(2, 3)).mean(dim=1)))
    j = torch.stack(j, 0).transpose(0, 1)
    stats = torch.cat([ke1, j], dim=1)
    return stats, ke0, ke1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_default_dtype(torch.float32)
    graphs = R.load_graphs("train")
    if len(graphs) != 5000:
        raise RuntimeError(f"expected 5000 TRAIN graphs, got {len(graphs)}")
    first = graphs[0]
    keys = sorted(first.to_dict().keys())
    test_path = OUT / "test_graphs8.pt"
    torch.save([{k: (v.detach().cpu() if torch.is_tensor(v) else v)
                 for k, v in g.to_dict().items()} for g in graphs[:8]], test_path)
    print(json.dumps({"event": "test_graphs_saved", "n": 8, "path": str(test_path),
                      "keys": keys, "graph0_atoms": int(first.pos.shape[0]),
                      "cell_shape": list(first.cell.shape), "elapsed_s": time.time()-t0}), flush=True)
    cell0 = torch.as_tensor(graphs[0].cell).double().reshape(3, 3)
    for i in range(1, len(graphs)):
        ci = torch.as_tensor(graphs[i].cell).double().reshape(3, 3)
        if not torch.allclose(ci, cell0, atol=1e-7, rtol=0):
            raise RuntimeError(f"TRAIN cell changed at frame {i}")
    N = graphs[0].pos.shape[0]
    masses = graphs[0].atomic_masses.reshape(-1).double()
    z = graphs[0].atomic_numbers.reshape(-1).long()
    A, I, F = [], [], []
    t_proj = time.time()
    for start in range(0, len(graphs), args.chunk):
        end = min(len(graphs), start + args.chunk)
        sub = graphs[start:end]
        q0 = torch.stack([g.pos.double() for g in sub], 0)
        v0 = torch.stack([g.velocities.double() for g in sub], 0)
        q1 = torch.stack([(g.pos + g.displacements).double() for g in sub], 0)
        v1 = torch.stack([g.update_velocities.double() for g in sub], 0)
        st, k0, k1 = chunk_stats(q0, v0, q1, v1, masses, cell0, z)
        A.append(st); I.append(k0); F.append(k1)
        if (end // args.chunk) % 4 == 0 or end == len(graphs):
            print(json.dumps({"event": "reference_chunk", "done": end, "total": len(graphs),
                              "elapsed_s": time.time()-t_proj}), flush=True)
    A = torch.cat(A, 0); I = torch.cat(I, 0); F = torch.cat(F, 0)
    ref = summarize(A.numpy(), I.numpy(), F.numpy())
    # Cross-check vectorized chunk implementation against the single-graph API on 8 TRAIN frames.
    st_api = S.pair_statistics_batch(
        torch.stack([g.pos.double() for g in graphs[:8]]).reshape(-1, 3),
        torch.stack([g.velocities.double() for g in graphs[:8]]).reshape(-1, 3),
        torch.stack([(g.pos + g.displacements).double() for g in graphs[:8]]).reshape(-1, 3),
        torch.stack([g.update_velocities.double() for g in graphs[:8]]).reshape(-1, 3),
        masses.repeat(8), cell0.repeat(8, 1),
        torch.arange(8).repeat_interleave(N), z.repeat(8))
    verify_err = float(torch.max(torch.abs(st_api - A[:8])).item())
    if verify_err > 1e-9:
        raise RuntimeError(f"vectorized reference mismatch vs single-graph API: {verify_err}")
    ref["vectorized_vs_single_graph_API_max_abs_err_first8"] = verify_err
    ref["provenance"] = {
        "source": "official Water 5 fs TRAIN split only",
        "cache": str(R.CACHE),
        "train_cache_file": str(R.CACHE / "water_train;P:64.pt"),
        "n_train_graphs": 5000,
        "implementation": "vectorized frame chunks using the existing decompose_modes; cross-checked against round15_stats.pair_statistics_batch",
        "code_sha256": {
            "code/round15_stats.py": R.sha256_file(R.CODE / "round15_stats.py"),
            "code/round15_common.py": R.sha256_file(R.CODE / "round15_common.py"),
            "code/round15_build_train_reference.py": R.sha256_file(R.CODE / "round15_build_train_reference.py"),
        },
        "built_at_epoch": time.time(),
        "elapsed_s": time.time() - t0,
        "test_split_used": False,
        "val_split_used": False,
        "diffusion_rdf_rotation_targets_used": False,
    }
    R.write_json(OUT / "train_stat_reference.json", ref)
    print(json.dumps({"event": "train_reference_saved", "path": str(OUT / "train_stat_reference.json"),
                      "n_frames": ref["n_frames"], "mean": ref["mean"],
                      "std_sample_ddof1": ref["std_sample_ddof1"],
                      "min_std_raw": ref["min_std_raw"],
                      "init_KE_mean": ref["init_KE_components_mean_eV_per_mol"],
                      "final_KE_mean": ref["final_KE_components_mean_eV_per_mol"],
                      "final_minus_init_KE_t": ref["final_minus_init_KE_t"],
                      "total_KE_drift": ref["total_KE_drift_final_minus_init_eV_per_mol"],
                      "vectorized_api_max_err": verify_err, "elapsed_s": time.time()-t0}, indent=2), flush=True)

if __name__ == "__main__":
    main()
