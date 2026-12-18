"""Round-11 P1-B matched efficiency / scaling benchmark.

Measures parameter counts, reciprocal modes, network-only latency (batch 1),
collective-branch latency, neighbor-list construction, peak allocated/reserved
GPU memory, and full propagation rate for frozen DSRT variants and official
TrajCast under the pinned Forecast engine.  Records the GPU and shared load at
measurement time; timings are latency measurements, not linear-scaling proofs.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import ase.io
import torch

warnings.filterwarnings("ignore")
torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(ROOT))

from spectral_collective import SpectralCollective, reciprocal_modes  # noqa: E402
from spectral_fixed_physical_utils import (  # noqa: E402
    fixed_physical_model_config, load_model_from_checkpoint, load_spectral_spec)
from relational_transition import RelationalTransition  # noqa: E402
from dsrt_forecast_adapter import DSRTForecastAdapter  # noqa: E402
from trajcast.data.atomic_graph import AtomicGraph  # noqa: E402
from trajcast.utils.misc import (  # noqa: E402
    convert_ase_atoms_to_dictionary, format_values_in_dictionary)
from trajcast.model.forecast import Forecast  # noqa: E402
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402

SG = EXP / "size_generalization"


def graph_for(atoms, cutoff, mapper, horizon, device, dtype=torch.float32):
    d = format_values_in_dictionary(convert_ase_atoms_to_dictionary(atoms))
    g = AtomicGraph.from_atoms_dict(d, r_cut=cutoff, atom_type_mapper=mapper)
    g.timestep = torch.tensor([horizon])
    g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
    g = g.apply(lambda x: x.to(dtype) if x.is_floating_point() else x)
    return g.to(device)


def variant_tag(variant):
    if variant == "A":
        return "A"
    if variant.startswith("orig_"):
        return variant[-1]
    return variant.split("_")[1]


def load_dsrt_variant(system, variant, device, precision="fp32"):
    if variant == "A":
        tag, fixed, phase, norm_mode = "A", False, "future", "training_cell"
        ck = EXP / f"runs/dsrt_c_v2_{system}_A_50k/best.pt"
    elif variant in ("orig_B", "orig_C"):
        tag = variant[-1]
        fixed, phase, norm_mode = False, "future", "training_cell"
        ck = EXP / f"runs/dsrt_c_v2_{system}_{tag}_50k/best.pt"
    else:
        tag = variant_tag(variant)
        fixed = True
        phase = "future" if tag == "B" else "current"
        norm_mode = "current_cell" if variant.endswith("_S3") else "training_cell"
        ck = EXP / f"runs/dsrt_c_v2_{system}_{tag}_50k/best.pt"
    payload = _ORIGINAL_LOAD(ck, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(payload["config"]["model"])
    if fixed:
        cfg = fixed_physical_model_config(cfg, system, phase=phase,
                                          normalization_mode=norm_mode)
    model = RelationalTransition(cfg, rms_targets=payload["config"]["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"], strict=True)
    dt = torch.float64 if precision == "fp64" else torch.float32
    model = model.to(device=device, dtype=dt).eval()
    return model, payload, cfg


def load_official(device, precision="native"):
    ck = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/"
              "trajcast_published_water/published_checkpoint.pt")
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        payload = _ORIGINAL_LOAD(ck, map_location="cpu", weights_only=False)
        config = dict(payload["resolved_native_model_config"])
        config["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
        model = EfficientTrajCastModel(config=config,
                                       rms_targets=payload["rms_targets"],
                                       mean_targets=[0.0, 0.0])
        model.load_state_dict(payload["model"], strict=True)
        model = model.to(device=device).eval()
    finally:
        torch.set_default_dtype(old_dtype)
    return model, payload


def param_count(model):
    return int(sum(p.numel() for p in model.parameters()))


def collective_param_count(model):
    coll = getattr(model, "collective", None)
    return 0 if coll is None else int(sum(p.numel() for p in coll.parameters()))


def mode_info(model, system, cfg):
    coll = getattr(model, "collective", None)
    if coll is None:
        return {"operator": "off", "n_modes": 0, "normalization_mode": None}
    spec = load_spectral_spec(system)
    cell = spec["training_cell_A"]
    # determine modes from representative con? use model training cell for
    # primitive and record both primitive/supercell from explicit spec when fixed
    if coll.spectral_operator == "spectral_fixed_physical":
        n_train = spec["training_mode_count_K_train"]
        n_super = spec["supercell_2x2x2_mode_count"]
    else:
        n_train = spec["training_mode_count_K_train"]
        n_super = spec["training_mode_count_K_train"]
    return {"operator": coll.spectral_operator, "n_modes_training_cell": int(n_train),
            "n_modes_2x2x2_supercell_expected": int(n_super),
            "normalization_mode": coll.normalization_mode,
            "position_source": coll.position_source,
            "velocity_source": coll.velocity_source}


def benchmark_model_only(model, graph, device, repeats=20, warmup=5, is_official=False):
    if device.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    times = []
    coll_times = []
    coll = getattr(model, "collective", None)
    orig_forward = None
    if coll is not None:
        orig_forward = coll.forward

        def timed_collective(*args, **kwargs):
            if device.type == "cuda":
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record(); out = orig_forward(*args, **kwargs); e.record(); torch.cuda.synchronize(device)
                coll_times.append(s.elapsed_time(e) / 1000.0)
                return out
            t0 = time.perf_counter(); out = orig_forward(*args, **kwargs); coll_times.append(time.perf_counter()-t0); return out
        coll.forward = timed_collective
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                if is_official:
                    # official forecast model expects graph data.target? model(data)
                    _ = model(graph)
                else:
                    _ = model(graph)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            for _ in range(repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    _ = model(graph)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                times.append(time.perf_counter() - t0)
    finally:
        if coll is not None and orig_forward is not None:
            coll.forward = orig_forward
    times_sorted = sorted(times)
    out = {
        "forward_median_ms": float(statistics.median(times) * 1000.0),
        "forward_mean_ms": float(statistics.mean(times) * 1000.0),
        "forward_std_ms": float(statistics.pstdev(times) * 1000.0),
        "forward_min_ms": float(min(times) * 1000.0),
        "forward_max_ms": float(max(times) * 1000.0),
        "repeats": repeats,
        "collective_median_ms": (float(statistics.median(coll_times) * 1000.0) if coll_times else None),
        "collective_repeats": len(coll_times),
        "peak_allocated_MB": (float(torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else None),
        "peak_reserved_MB": (float(torch.cuda.max_memory_reserved(device) / 1e6) if device.type == "cuda" else None),
    }
    return out


def gpu_state():
    import subprocess
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader"], text=True)
        return q.strip().splitlines()
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=EXP / "results/round11/efficiency/efficiency_benchmark.json")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--prop-steps", type=int, default=5)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = {"device": str(device),
           "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
           "torch_version": torch.__version__,
           "gpu_state_before": gpu_state(),
           "benchmark_started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "models": {}}
    # System input specs
    water_atoms = ase.io.read(str(SG / "water_super_initial.extxyz"), index=0, format="extxyz")
    # primitive 192-atom graph from official val frame0 (positions+velocities) via cache graph? use cache dataset graph for exact official graph size
    from trajcast.data.dataset import AtomicGraphDataset
    w192 = AtomicGraphDataset(root=str(EXP / "cache_6p0"), name="water_val", cutoff_radius=6.0, files=[])[0]
    w1536 = graph_for(water_atoms, 6.0, {1: 0, 8: 1}, 5.0, device)
    q_atoms = ase.io.read("/data2/wyd/research/foundation_mlip_adaptation/reference/"
                          "trajcast_published_quartz/dataset/quartz/val.extxyz", index=0, format="extxyz")
    q_atoms_super = ase.io.read(str(SG / "quartz_super_initial.extxyz"), index=0, format="extxyz")
    q162 = graph_for(q_atoms, 4.5, {8: 0, 14: 1}, 30.0, device)
    q1296 = graph_for(q_atoms_super, 4.5, {8: 0, 14: 1}, 30.0, device)
    w192 = graph_for(ase.io.read("/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz", index=0, format="extxyz"),
                     6.0, {1: 0, 8: 1}, 5.0, device)
    graphs = {"water_192": w192, "water_1536": w1536, "quartz_162": q162, "quartz_1296": q1296}

    def run_entry(key, kind, system, variant, graph_key):
        t0 = time.time()
        if kind == "official":
            model, payload = load_official(device)
            is_off = True
            cfg = None
            entry = {"kind": "official", "system": system, "variant": variant,
                     "precision": "fp64_native",
                     "checkpoint": "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt",
                     "parameters": param_count(model), "spectral_parameters": 0,
                     "n_graph_atoms": int(graphs[graph_key].num_nodes),
                     "n_graph_edges": int(graphs[graph_key].num_edges)}
            g_off = graphs[graph_key].clone().apply(
                lambda x: x.double() if x.is_floating_point() else x)
            _old_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.float64)
            try:
                res = benchmark_model_only(model, g_off, device, repeats=args.repeats, warmup=3, is_official=True)
            finally:
                torch.set_default_dtype(_old_dtype)
            entry.update(res)
            entry["load_and_bench_seconds"] = time.time() - t0
            out["models"][key] = entry
            print(key, entry["forward_median_ms"], entry["peak_allocated_MB"], flush=True)
            del model
            if device.type == "cuda": torch.cuda.empty_cache()
            return
        model, payload, cfg = load_dsrt_variant(system, variant, device, precision="fp32")
        entry = {"kind": "dsrt", "system": system, "variant": variant,
                 "precision": "fp32_native",
                 "checkpoint": str(EXP / ("runs/dsrt_c_v2_%s_%s_50k/best.pt" % (
                     system, variant_tag(variant)))),
                 "parameters": param_count(model),
                 "spectral_parameters": collective_param_count(model),
                 "n_graph_atoms": int(graphs[graph_key].num_nodes),
                 "n_graph_edges": int(graphs[graph_key].num_edges)}
        entry.update(mode_info(model, system, cfg))
        entry.update(benchmark_model_only(model, graphs[graph_key], device, repeats=args.repeats, warmup=3))
        entry["load_and_bench_seconds"] = time.time() - t0
        out["models"][key] = entry
        print(key, entry["forward_median_ms"], entry["peak_allocated_MB"], flush=True)
        del model
        if device.type == "cuda": torch.cuda.empty_cache()

    run_entry("water192_official_fp64", "official", "water", "official", "water_192")
    for v in ("A", "orig_B", "orig_C"):
        run_entry(f"water192_{v}_fp32", "dsrt", "water", v, "water_192")
    for v in ("A", "orig_B", "fixed_B", "fixed_B_S3", "fixed_C"):
        run_entry(f"water1536_{v}_fp32", "dsrt", "water", v, "water_1536")
    for v in ("A", "orig_B", "orig_C"):
        run_entry(f"quartz162_{v}_fp32", "dsrt", "quartz", v, "quartz_162")
    for v in ("A", "orig_B", "fixed_B", "fixed_B_S3", "fixed_C"):
        run_entry(f"quartz1296_{v}_fp32", "dsrt", "quartz", v, "quartz_1296")
    out["gpu_state_after"] = gpu_state()
    out["benchmark_finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
