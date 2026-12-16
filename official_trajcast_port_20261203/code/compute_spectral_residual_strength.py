"""Measure spectral collective residual strength and mode coverage on 2x2x2 cells."""

import json
import math
import sys
import time
from pathlib import Path

import ase.io
import torch

torch.serialization.add_safe_globals([slice])
_ORIG_LOAD = torch.load


def _load_any(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIG_LOAD(*args, **kwargs)


torch.load = _load_any

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from trajcast.data.atomic_graph import AtomicGraph  # noqa: E402
from trajcast.utils.misc import (  # noqa: E402
    convert_ase_atoms_to_dictionary, format_values_in_dictionary)
from spectral_collective import reciprocal_modes  # noqa: E402
from spectral_fixed_physical_utils import (  # noqa: E402
    load_model_from_checkpoint, load_spectral_spec)


def graph_for(atoms, cutoff, mapper, timestep):
    d = format_values_in_dictionary(convert_ase_atoms_to_dictionary(atoms))
    g = AtomicGraph.from_atoms_dict(d, r_cut=cutoff, atom_type_mapper=mapper)
    g.timestep = torch.tensor([timestep])
    g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
    return g.apply(lambda x: x.float() if x.is_floating_point() else x)


def run_variant(system, variant, atoms, cutoff, mapper, timestep):
    if variant == "A":
        ckpt = ROOT / f"runs/dsrt_c_v2_{system}_A_50k/best.pt"
        model, _ = load_model_from_checkpoint(ckpt, system, fixed_physical=False)
    elif variant in ("orig_B", "orig_C"):
        tag = variant[-1]
        ckpt = ROOT / f"runs/dsrt_c_v2_{system}_{tag}_50k/best.pt"
        model, _ = load_model_from_checkpoint(ckpt, system, fixed_physical=False)
    elif variant in ("fixed_B", "fixed_C"):
        tag = variant[-1]
        phase = "future" if tag == "B" else "current"
        ckpt = ROOT / f"runs/dsrt_c_v2_{system}_{tag}_50k/best.pt"
        model, _ = load_model_from_checkpoint(
            ckpt, system, fixed_physical=True, phase=phase)
    else:
        raise ValueError(variant)
    model.float().eval()
    graph = graph_for(atoms, cutoff, mapper, timestep)
    cell = graph.cell
    if cell.ndim == 2:
        cell = cell[None]
    if variant == "A":
        with torch.no_grad():
            t0 = time.time()
            out = model(graph)
            dt = time.time() - t0
        spec_info = {
            "operator": "off", "n_modes": 0, "k_max_Ainv": 0.0,
            "rms_residual_scalar": 0.0, "rms_residual_vector": 0.0,
            "relative_scalar_residual": 0.0,
            "relative_vector_residual": 0.0,
        }
    else:
        captured = {}

        def wrapped(*args, **kwargs):
            s, v = args[0], args[1]
            ds, dv = orig(*args, **kwargs)
            kvec = model.collective._cached_modes(
                model.collective._normalize_cell(cell, 1))
            if kvec is None:
                kvec = reciprocal_modes(
                    cell[0], operator=model.collective.spectral_operator,
                    physical_cutoff=model.collective.physical_cutoff)[None]
            captured.update(
                s_rms=float(s.float().square().mean().sqrt()),
                v_rms=float(v.float().square().mean().sqrt()),
                ds_rms=float(ds.float().square().mean().sqrt()),
                dv_rms=float(dv.float().square().mean().sqrt()),
                n_modes=int(kvec.shape[-2]),
                k_max=float(torch.linalg.norm(kvec, dim=-1).max()),
                k_min=float(torch.linalg.norm(kvec, dim=-1).min()))
            return ds, dv

        orig = model.collective.forward
        model.collective.forward = wrapped
        with torch.no_grad():
            t0 = time.time()
            out = model(graph)
            dt = time.time() - t0
        operator = model.collective.spectral_operator
        spec_info = {
            "operator": operator,
            "n_modes": captured["n_modes"],
            "k_min_Ainv": captured["k_min"],
            "k_max_Ainv": captured["k_max"],
            "wavelength_min_A": 2 * math.pi / captured["k_max"],
            "wavelength_max_A": 2 * math.pi / captured["k_min"],
            "rms_state_scalar": captured["s_rms"],
            "rms_state_vector": captured["v_rms"],
            "rms_residual_scalar": captured["ds_rms"],
            "rms_residual_vector": captured["dv_rms"],
            "relative_scalar_residual": (captured["ds_rms"] /
                                         max(captured["s_rms"], 1e-12)),
            "relative_vector_residual": (captured["dv_rms"] /
                                         max(captured["v_rms"], 1e-12)),
        }
    spec_info.update({
        "variant": variant, "system": system,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "spectral_parameters": (0 if model.collective is None else int(
            sum(p.numel() for p in model.collective.parameters()))),
        "cpu_forward_seconds_1536_or_1296": dt,
        "output_disp_rms_A": float(out["displacements"].square()
                                   .mean().sqrt()),
        "output_vel_rms_A_fs": float(out["velocities"].square().mean().sqrt()),
    })
    return spec_info


def main():
    out = {"water": {}, "quartz": {}}
    for system, val, cutoff, mapper, horizon in (
            ("water", SG / "water_super_initial.extxyz", 6.0,
             {1: 0, 8: 1}, 5.0),
            ("quartz", SG / "quartz_super_initial.extxyz", 4.5,
             {8: 0, 14: 1}, 30.0)):
        atoms = ase.io.read(str(val), index=0, format="extxyz")
        for variant in ("A", "orig_B", "fixed_B", "orig_C", "fixed_C"):
            r = run_variant(system, variant, atoms, cutoff, mapper, horizon)
            out[system][variant] = r
            print(system, variant, r["operator"], r["n_modes"],
                  round(r["rms_residual_scalar"], 5),
                  round(r["rms_residual_vector"], 6),
                  flush=True)
    (SG / "spectral_residual_strength.json").write_text(
        json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
