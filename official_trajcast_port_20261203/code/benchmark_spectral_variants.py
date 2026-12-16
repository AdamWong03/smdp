"""Parameter, memory and forward-step timing benchmark for spectral variants."""

import json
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
from spectral_fixed_physical_utils import load_model_from_checkpoint  # noqa: E402


def graph_for(atoms, cutoff, mapper, horizon, device):
    d = format_values_in_dictionary(convert_ase_atoms_to_dictionary(atoms))
    g = AtomicGraph.from_atoms_dict(d, r_cut=cutoff, atom_type_mapper=mapper)
    g.timestep = torch.tensor([horizon])
    g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
    g = g.apply(lambda x: x.float() if x.is_floating_point() else x)
    return g.to(device)


def bench(system, variant, graph, device):
    if variant == "A":
        tag, fixed, phase = "A", False, "future"
    elif variant in ("orig_B", "orig_C"):
        tag, fixed, phase = variant[-1], False, "future"
    else:
        tag = variant[-1]
        fixed = True
        phase = "future" if tag == "B" else "current"
    ckpt = ROOT / f"runs/dsrt_c_v2_{system}_{tag}_50k/best.pt"
    model, _ = load_model_from_checkpoint(
        ckpt, system, fixed_physical=fixed, phase=phase)
    model = model.to(device).float().eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(2):
            model(graph)
        times = []
        for _ in range(5):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            model(graph)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
    peak = (torch.cuda.max_memory_allocated(device) / 1e6
            if device.type == "cuda" else None)
    times.sort()
    return {
        "system": system, "variant": variant,
        "operator": ("off" if variant == "A"
                     else model.collective.spectral_operator),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "spectral_parameters": (0 if model.collective is None else int(
            sum(p.numel() for p in model.collective.parameters()))),
        "device": str(device),
        "cuda_peak_allocated_MB": peak,
        "forward_ms_median": float(times[len(times) // 2] * 1000.0),
        "forward_ms_all": [x * 1000.0 for x in times],
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for system, val, cutoff, mapper, horizon in (
            ("water", SG / "water_super_initial.extxyz", 6.0,
             {1: 0, 8: 1}, 5.0),
            ("quartz", SG / "quartz_super_initial.extxyz", 4.5,
             {8: 0, 14: 1}, 30.0)):
        atoms = ase.io.read(str(val), index=0, format="extxyz")
        graph = graph_for(atoms, cutoff, mapper, horizon, device)
        out[system] = {}
        for variant in ("A", "orig_B", "fixed_B", "orig_C", "fixed_C"):
            r = bench(system, variant, graph, device)
            out[system][variant] = r
            print(system, variant, r["operator"], r["cuda_peak_allocated_MB"],
                  round(r["forward_ms_median"], 2), flush=True)
    (SG / "spectral_operator_benchmark.json").write_text(
        json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
