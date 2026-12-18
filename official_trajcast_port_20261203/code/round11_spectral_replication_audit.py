"""Round-11 P1-A: exact spectral replication and S1/S2/S3 normalization audit.

Reports reciprocal mode counts, shared/new modes, cancellation of non-mapped
coefficients, tiling consistency for S2 (K_train) vs S3 (K_current), FP32/FP64
errors, and full-model tiled consistency on real Water/Quartz graphs.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import sys
from pathlib import Path

import ase.io
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(ROOT))

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

from spectral_collective import SpectralCollective, reciprocal_modes  # noqa: E402
from spectral_fixed_physical_utils import (  # noqa: E402
    fixed_physical_model_config, load_spectral_spec)
from relational_transition import RelationalTransition  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402

CFG = EXP / "configs/spectral_fixed_physical.json"
WATER = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/"
             "trajcast_published_water/dataset/water/val.extxyz")
QUARTZ = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/"
              "trajcast_published_quartz/dataset/quartz/val.extxyz")


def make_inputs(n, ds, dv, cell, seed=0, q=None, dtype=torch.float64):
    rng = np.random.default_rng(seed)
    if q is None:
        q = rng.random((n, 3)) @ np.asarray(cell)
    s = rng.normal(size=(n, ds))
    v = rng.normal(size=(n, dv, 3)) * 0.01
    vel = rng.normal(size=(n, 3)) * 0.01
    m = np.ones(n)
    t = lambda x: torch.tensor(x, dtype=dtype)
    return (t(s), t(v), t(q), t(vel), t(m),
            torch.zeros(n, dtype=torch.long), t(cell))


def random_module(system, norm_mode="training_cell", dtype=torch.float64,
                  seed=5, mode="spectral_future"):
    spec = load_spectral_spec(system, CFG)
    mod = SpectralCollective(
        32, 8, 16, 8, mode=mode, spectral_operator="spectral_fixed_physical",
        physical_cutoff=spec["physical_cutoff_Ainv"],
        normalization_mode_count=spec["training_mode_count_K_train"],
        training_cell=spec["training_cell_A"],
        normalization_mode=norm_mode)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0, 0.1)
        # Keep weights random but zero linear biases so output scaling tests
        # measure reconstructed Fourier residuals rather than constant bias.
        for layer in mod.modules():
            if isinstance(layer, torch.nn.Linear) and layer.bias is not None:
                layer.bias.zero_()
    return mod.to(dtype=dtype).eval()


def tile_inputs(n, s, v, q, vel, cell, feats=None):
    """Exact 2x2x2 tiling: repeat atoms in each tile; first block = primitive."""
    q = q @ np.linalg.inv(cell)
    q = q - torch.floor(q)
    # np/torch repeat q using fractional coords (atom order block tile-major)
    cell_t = cell * 2.0
    q_list, v_list, s_list, vv_list = [], [], [], []
    for i0, i1, i2 in itertools.product(range(2), repeat=3):
        q_list.append((q + torch.tensor([i0, i1, i2], dtype=q.dtype)) / 2.0 @ cell_t)
        v_list.append(vel)
        s_list.append(s)
        vv_list.append(v)
    # interleave by atom: tile-major above; for comparing first primitive atoms,
    # reorder to atom-major then tile index 0 = original atoms.
    K = 8
    q_all = torch.stack([qq.repeat(n, 1) for qq in q_list], dim=1).reshape(-1, 3)
    # simpler: rebuild atom-major
    q_a, v_a, s_a, vec_a = [], [], [], []
    for i in range(n):
        for t, (i0, i1, i2) in enumerate(itertools.product(range(2), repeat=3)):
            qfrac = (q[i] + torch.tensor([i0, i1, i2], dtype=q.dtype)) / 2.0
            q_a.append(qfrac @ cell_t)
            v_a.append(vel[i])
            s_a.append(s[i])
            vec_a.append(v[i])
    return (torch.stack(s_a), torch.stack(vec_a), torch.stack(q_a),
            torch.stack(v_a), torch.ones(8*n, dtype=s.dtype),
            torch.zeros(8*n, dtype=torch.long), cell_t)


def mode_audit():
    out = {}
    for system, k_sup_expected in (("water", 256), ("quartz", 142)):
        spec = load_spectral_spec(system, CFG)
        cell = torch.tensor(spec["training_cell_A"], dtype=torch.float64)
        cutoff = spec["physical_cutoff_Ainv"]
        kp = reciprocal_modes(cell, operator="spectral_fixed_physical",
                              physical_cutoff=cutoff)
        ks = reciprocal_modes(cell * 2.0, operator="spectral_fixed_physical",
                              physical_cutoff=cutoff)
        kr_p = reciprocal_modes(cell, operator="relative")
        kr_s = reciprocal_modes(cell * 2.0, operator="relative")
        recip_p = 2 * math.pi * torch.linalg.inv(cell).T
        recip_s = 2 * math.pi * torch.linalg.inv(cell * 2).T
        n_p = torch.round(kp @ torch.linalg.inv(recip_p)).to(torch.int64)
        n_s = torch.round(ks @ torch.linalg.inv(recip_s)).to(torch.int64)
        shared = set(map(tuple, (2 * n_p).tolist())).intersection(
            set(map(tuple, n_s.tolist())))
        out[system] = {
            "training_cell_modes_relative": int(kr_p.shape[0]),
            "training_cell_modes_fixed": int(kp.shape[0]),
            "supercell_modes_relative": int(kr_s.shape[0]),
            "supercell_modes_fixed": int(ks.shape[0]),
            "physical_cutoff_Ainv": cutoff,
            "K_train": spec["training_mode_count_K_train"],
            "shared_training_cell_modes_in_supercell": len(shared),
            "new_supercell_modes": int(ks.shape[0] - len(shared)),
            "relative_kmax_primitive": float(torch.linalg.norm(kr_p, dim=-1).max()),
            "relative_kmax_supercell": float(torch.linalg.norm(kr_s, dim=-1).max()),
            "fixed_kmax_primitive": float(torch.linalg.norm(kp, dim=-1).max()),
            "fixed_kmax_supercell": float(torch.linalg.norm(ks, dim=-1).max()),
        }
    return out


def spectral_tiling_audit(dtype, label):
    out = {}
    for system in ("water", "quartz"):
        spec = load_spectral_spec(system, CFG)
        cell_np = np.asarray(spec["training_cell_A"], dtype=float)
        n = 24
        args = make_inputs(n, 32, 8, cell_np, seed=3, dtype=dtype)
        s, v, q, vel, m, batch, cell = args
        s_t, v_t, q_t, vel_t, m_t, batch_t, cell_t = tile_inputs(
            n, s, v, q, vel, cell)
        res = {}
        for norm_mode in ("training_cell", "current_cell"):
            mod = random_module(system, norm_mode=norm_mode, dtype=dtype)
            with torch.no_grad():
                ds0, dv0 = mod(s, v, q, vel, q, vel, m, batch, cell)
                ds1, dv1 = mod(s_t, v_t, q_t, vel_t, q_t, vel_t,
                               m_t, batch_t, cell_t)
            # First atom of each atom-major tile? tile_inputs interleaves per atom
            # atom i tile t index i*8 + t; tile t=0 is original atom i.
            ds_t0 = ds1[0::8]
            dv_t0 = dv1[0::8, :, :] if dv1.ndim == 3 and dv1.shape[-2] == 8 else None
            # handle vector layout from module: spectral returns [N,Dv,3]
            dv_t0 = dv1[0::8]
            err_s = float((ds_t0 - ds0).abs().max())
            err_v = float((dv_t0 - dv0).abs().max())
            res[norm_mode] = {
                "max_tiled_vs_primitive_scalar": err_s,
                "max_tiled_vs_primitive_vector": err_v,
                "primitive_residual_scalar_rms": float(ds0.square().mean().sqrt()),
                "tiled_residual_scalar_rms": float(ds_t0.square().mean().sqrt()),
                "ratio_tiled_over_primitive_scalar_rms": float(
                    ds_t0.square().mean().sqrt() / ds0.square().mean().sqrt().clamp_min(1e-30)),
            }
        out[system] = res
    return {label: out}


def check_nonmapped_cancel(dtype, label):
    """For exact tiled density, non-mapped modes in fixed operator have zero coeff."""
    out = {}
    for system in ("water", "quartz"):
        spec = load_spectral_spec(system, CFG)
        cell_np = np.asarray(spec["training_cell_A"], dtype=float)
        cell = torch.tensor(cell_np, dtype=dtype)
        cutoff = spec["physical_cutoff_Ainv"]
        kp = reciprocal_modes(cell, operator="spectral_fixed_physical",
                              physical_cutoff=cutoff)
        ks = reciprocal_modes(cell * 2, operator="spectral_fixed_physical",
                              physical_cutoff=cutoff)
        # construct exact tiled phases directly with atom-major tiling
        rng = np.random.default_rng(7)
        frac0 = rng.random((8, 3))
        q0 = torch.tensor(frac0 @ cell_np, dtype=dtype)
        # atom-major exact 2x2x2 tiled positions (fractional shifts)
        q_t = []
        for i in range(len(q0)):
            for i0, i1, i2 in itertools.product(range(2), repeat=3):
                frac_t = (torch.tensor(frac0[i], dtype=dtype)
                          + torch.tensor([i0, i1, i2], dtype=dtype)) / 2.0
                q_t.append(frac_t @ (cell * 2))
        q_t = torch.stack(q_t)
        phi_p = q0 @ kp.T
        phi_s = q_t @ ks.T
        # coefficient at each supercell k for constant weight per atom = sum exp(i k r)
        coeff_p = torch.exp(1j * phi_p).sum(0)
        coeff_s = torch.exp(1j * phi_s).sum(0)
        recip_p = 2 * math.pi * torch.linalg.inv(cell).T
        recip_s = 2 * math.pi * torch.linalg.inv(cell * 2).T
        n_p = torch.round(kp @ torch.linalg.inv(recip_p)).to(torch.int64)
        n_s = torch.round(ks @ torch.linalg.inv(recip_s)).to(torch.int64)
        mapped = set(map(tuple, (2 * n_p).tolist()))
        unmapped_idx = [j for j, n in enumerate(map(tuple, n_s.tolist()))
                        if n not in mapped]
        mapped_idx = [j for j, n in enumerate(map(tuple, n_s.tolist()))
                      if n in mapped]
        unmapped_max = float(coeff_s[unmapped_idx].abs().max()) if unmapped_idx else 0.0
        # Correctly align mapped supercell indices and primitive indices.
        # These coefficients are unweighted sums over all atoms; an exact
        # 2x2x2 tiled density therefore has coeff_super(mapped)=8*coeff_prim.
        s_lookup = {tuple(n): float(coeff_s[j].abs()) for j, n in enumerate(map(tuple, n_s.tolist()))}
        mapped_max_err = 0.0
        for j, n in enumerate(map(tuple, n_p.tolist())):
            key = tuple((2 * np.asarray(n)).tolist())
            if key in s_lookup:
                mapped_max_err = max(mapped_max_err,
                                     abs(s_lookup[key] - 8.0 * float(coeff_p[j].abs())))
        out[system] = {
            "n_unmapped_super_modes": len(unmapped_idx),
            "unmapped_coefficient_abs_max": unmapped_max,
            "mapped_coefficient_vs_8x_primitive_max_abs_diff": mapped_max_err,
        }
    return {label: out}


def full_model_tiling(dtype, label):
    """Full RelationalTransition tiled consistency on real Water/Quartz frames."""
    from trajcast.data.atomic_graph import AtomicGraph
    from trajcast.utils.misc import (
        convert_ase_atoms_to_dictionary, format_values_in_dictionary)
    out = {}
    for system, val_path, tag, cutoff, mapper in (
            ("water", WATER, "B", 6.0, {1: 0, 8: 1}),
            ("quartz", QUARTZ, "B", 4.5, {8: 0, 14: 1})):
        atoms = ase.io.read(str(val_path), index=0, format="extxyz")
        cell = np.asarray(atoms.cell, dtype=float)
        model_path = EXP / f"runs/dsrt_c_v2_{system}_{tag}_50k/best.pt"
        payload = _ORIGINAL_LOAD(model_path, map_location="cpu", weights_only=False)
        base_cfg = copy.deepcopy(payload["config"]["model"])
        cfg = fixed_physical_model_config(base_cfg, system, phase="future",
                                          normalization_mode="training_cell")
        model = RelationalTransition(cfg, rms_targets=payload["config"]["normalization"]["rms_targets"])
        model.load_state_dict(payload["model"], strict=True)
        model.to(dtype=dtype).eval()
        model.cfg.horizon_fs = float(atoms.info.get("timestep", 5.0 if system == "water" else 30.0))

        def graph_for(atoms_obj):
            d = format_values_in_dictionary(
                convert_ase_atoms_to_dictionary(atoms_obj))
            g = AtomicGraph.from_atoms_dict(d, r_cut=cutoff, atom_type_mapper=mapper)
            g.timestep = torch.tensor([atoms.info.get(
                "timestep", 5.0 if system == "water" else 30.0)])
            g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
            return g.apply(lambda x: x.to(dtype) if x.is_floating_point() else x)

        g0 = graph_for(atoms)
        q = atoms.get_positions()
        v = atoms.arrays["velocities"]
        z = atoms.get_atomic_numbers()
        qs, vs, zs = [], [], []
        for sh in itertools.product(range(2), repeat=3):
            qs.append(q + np.asarray(sh) @ cell)
            vs.append(v)
            zs.append(z)
        qs = np.concatenate(qs, 0)
        frac = qs @ np.linalg.inv(2 * cell)
        qs = (frac - np.floor(frac)) @ (2 * cell)
        tiled = ase.Atoms(numbers=np.concatenate(zs), positions=qs,
                          cell=2 * cell, pbc=True)
        tiled.new_array("velocities", np.concatenate(vs, 0))
        tiled.info = dict(atoms.info)
        g1 = graph_for(tiled)
        with torch.no_grad():
            o0 = model(g0)
            o1 = model(g1)
        n = len(atoms)
        out[system] = {
            "n_atoms_primitive": int(n), "n_atoms_tiled": int(8 * n),
            "max_pos_diff_first_tile": float((o1["displacements"][:n] - o0["displacements"]).abs().max()),
            "max_vel_diff_first_tile": float((o1["velocities"][:n] - o0["velocities"]).abs().max()),
            "max_disp_rms": float(o0["displacements"].square().mean().sqrt()),
        }
    return {label: out}


def main():
    res = {"mode_counts": mode_audit(),
           "nonmapped_cancellation": [check_nonmapped_cancel(torch.float64, "fp64"),
                                       check_nonmapped_cancel(torch.float32, "fp32")],
           "spectral_tiling": [spectral_tiling_audit(torch.float64, "fp64"),
                               spectral_tiling_audit(torch.float32, "fp32")]}
    # full model is slow but do FP32/FP64 if graph builder works
    try:
        res["full_model_tiling"] = [full_model_tiling(torch.float32, "fp32"),
                                    full_model_tiling(torch.float64, "fp64")]
    except Exception as exc:
        res["full_model_tiling"] = {"error": str(exc)}
    outdir = EXP / "results/round11/supercell"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "spectral_replication_audit.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
