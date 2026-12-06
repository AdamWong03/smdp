"""Interleaved model-only timing for published and DSRT variants.

Native precision: published FP64, DSRT FP32.
Matched precision: all models FP64 (published FP32 is numerically invalid).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsrt_forecast_adapter import DSRTForecastAdapter  # noqa: E402
from relational_transition import RelationalTransition  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402


def load_official(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    config["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    model = EfficientTrajCastModel(config=config, rms_targets=payload["rms_targets"],
                                   mean_targets=[0.0, 0.0])
    model.load_state_dict(payload["model"])
    return model


def load_dsrt(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = RelationalTransition(config["model"],
                                 rms_targets=config["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    return DSRTForecastAdapter(model)


def cast_graph(graph, dtype):
    return graph.apply(lambda x: x.to(dtype) if x.is_floating_point() else x)


def time_forward(model, graph, device, dtype, rounds):
    torch.set_default_dtype(dtype)
    model = model.to(device=device, dtype=dtype).eval()
    graph = cast_graph(graph, dtype).to(device)
    with torch.inference_mode():
        for _ in range(3):
            _ = model(graph)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times = []
        for _ in range(rounds):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(graph)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
    mean = statistics.mean(times)
    return {
        "mean_s": mean, "median_s": statistics.median(times),
        "std_s": statistics.pstdev(times), "min_s": min(times), "max_s": max(times),
        "steps_per_s": 1.0 / mean, "ns_per_day": 86400.0 * 5.0 / 1e6 / mean,
        "samples": times,
    }


def time_rebuild(graph, device, dtype, rounds):
    torch.set_default_dtype(dtype)
    graph = cast_graph(graph, dtype).to(device)
    with torch.inference_mode():
        for _ in range(3):
            graph.update_edge_index()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times = []
        for _ in range(rounds):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            graph.update_edge_index()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
    mean = statistics.mean(times)
    return {"mean_s": mean, "median_s": statistics.median(times),
            "std_s": statistics.pstdev(times), "steps_per_s": 1.0 / mean,
            "ns_per_day": 86400.0 * 5.0 / 1e6 / mean, "samples": times}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--dsrt45", type=Path, required=True)
    parser.add_argument("--dsrt6-unweighted", type=Path, required=True)
    parser.add_argument("--dsrt6-mass", type=Path, required=True)
    parser.add_argument("--official-cache", type=Path, required=True)
    parser.add_argument("--cache45", type=Path, required=True)
    parser.add_argument("--cache6", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)
    official = load_official(args.official)
    official_ds = AtomicGraphDataset(root=str(args.official_cache), name="water_test",
                                     cutoff_radius=6.0, files=["test.extxyz"])
    graph6 = official_ds[0]
    graph6.batch = torch.zeros(graph6.num_nodes, dtype=torch.long)
    cache45 = AtomicGraphDataset(root=str(args.cache45), name="water_test",
                                 cutoff_radius=4.5, files=["test.extxyz"])
    graph45 = cache45[0]
    graph45.batch = torch.zeros(graph45.num_nodes, dtype=torch.long)
    torch.set_default_dtype(torch.float32)
    d45 = load_dsrt(args.dsrt45)
    d6u = load_dsrt(args.dsrt6_unweighted)
    d6m = load_dsrt(args.dsrt6_mass)

    models = {"official": (official, graph6), "dsrt4.5": (d45, graph45),
              "dsrt6_unweighted": (d6u, graph6), "dsrt6_mass": (d6m, graph6)}
    result = {"device": torch.cuda.get_device_name(device), "rounds": args.rounds,
              "graph": {"cutoff6_edges": int(graph6.num_edges),
                        "cutoff4p5_edges": int(graph45.num_edges)},
              "native": {}, "matched_fp64": {}, "graph_rebuild": {}}
    for label, (model, graph) in models.items():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result["native"][label] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "precision": "float64" if label == "official" else "float32",
            "edges": int(graph.num_edges),
            "forward": time_forward(model, graph, device,
                                    torch.float64 if label == "official" else torch.float32,
                                    args.rounds),
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        }
    for label, (model, graph) in models.items():
        result["matched_fp64"][label] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "edges": int(graph.num_edges),
            "forward": time_forward(model, graph, device, torch.float64, args.rounds),
        }
    for label, graph in [("cutoff4.5", graph45), ("cutoff6.0", graph6)]:
        result["graph_rebuild"][label] = {
            "float32": time_rebuild(graph, device, torch.float32, args.rounds),
            "float64": time_rebuild(graph, device, torch.float64, args.rounds),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
