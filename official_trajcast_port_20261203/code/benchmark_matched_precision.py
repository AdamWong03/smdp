"""Matched 6 A inference timing: published TrajCast vs 6 A DSRT.

Both models use the same official test frame and the same 6 A graph.  Reports
native precision (published FP64, DSRT FP32) and matched FP32/FP64 timings,
model-only forward, neighbor-list rebuild, peak memory and edge count.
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


def load_official(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    config["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    model = EfficientTrajCastModel(config=config, rms_targets=payload["rms_targets"],
                                   mean_targets=[0.0, 0.0])
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def load_dsrt(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = RelationalTransition(config["model"],
                                 rms_targets=config["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model = model.to(device).eval()
    return DSRTForecastAdapter(model), payload


def cast_graph(graph, dtype):
    return graph.apply(lambda x: x.to(dtype) if x.is_floating_point() else x)


def timed_forward(model, graph, repeats, device, dtype):
    model = model.to(dtype=dtype)
    graph = cast_graph(graph, dtype).to(device)
    for _ in range(3):
        with torch.inference_mode():
            _ = model(graph)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        graph = cast_graph(graph, dtype).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model(graph)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    mean = statistics.mean(times)
    return {
        "mean_s": mean,
        "median_s": statistics.median(times),
        "std_s": statistics.pstdev(times),
        "steps_per_s": 1.0 / mean,
        "ns_per_day": 86400.0 * 5.0 / 1.0e6 / mean,
        "samples": times,
    }


def timed_rebuild(graph, repeats, device):
    graph = cast_graph(graph, torch.float64).to(device)
    for _ in range(3):
        graph.update_edge_index()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        graph.update_edge_index()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    mean = statistics.mean(times)
    return {
        "mean_s": mean, "median_s": statistics.median(times),
        "std_s": statistics.pstdev(times), "steps_per_s": 1.0 / mean,
        "ns_per_day": 86400.0 * 5.0 / 1.0e6 / mean, "samples": times,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-checkpoint", type=Path, required=True)
    parser.add_argument("--dsrt-checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)
    official, official_payload = load_official(args.official_checkpoint, device)
    torch.set_default_dtype(torch.float32)
    dsrt, dsrt_payload = load_dsrt(args.dsrt_checkpoint, device)

    torch.set_default_dtype(torch.float64)
    dataset = AtomicGraphDataset(root=str(args.cache), name="water_test",
                                 cutoff_radius=6.0, files=["test.extxyz"])
    graph = dataset[0]
    graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)

    result = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "repeats": args.repeats,
        "graph": {
            "cutoff_A": 6.0,
            "atoms": int(graph.num_nodes),
            "edges": int(graph.num_edges),
        },
        "official": {
            "checkpoint": str(args.official_checkpoint),
            "parameters": sum(p.numel() for p in official.parameters()),
            "native_precision": "float64",
        },
        "dsrt": {
            "checkpoint": str(args.dsrt_checkpoint),
            "parameters": sum(p.numel() for p in dsrt.parameters()),
            "native_precision": "float32",
            "selected_epoch": int(dsrt_payload["epoch"]) + 1,
            "selected_optimizer_steps": int(dsrt_payload.get("optimizer_steps", -1)),
        },
        "precision_modes": {},
    }
    for label, dtype, official_native, dsrt_native in [
        ("float64", torch.float64, True, False),
        ("float32", torch.float32, False, True),
    ]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        entry = {}
        try:
            official_model = official.double() if dtype == torch.float64 else official.float()
            official_times = timed_forward(official_model, graph.clone(), args.repeats, device, dtype)
            official_mem = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            entry["official"] = dict(official_times, peak_cuda_bytes=official_mem,
                                     native=official_native)
        except Exception as exc:
            entry["official"] = {"error": f"{type(exc).__name__}: {exc}"}
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            dsrt_model = dsrt.double() if dtype == torch.float64 else dsrt.float()
            dsrt_times = timed_forward(dsrt_model, graph.clone(), args.repeats, device, dtype)
            dsrt_mem = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            entry["dsrt"] = dict(dsrt_times, peak_cuda_bytes=dsrt_mem,
                                 native=dsrt_native)
        except Exception as exc:
            entry["dsrt"] = {"error": f"{type(exc).__name__}: {exc}"}
        result["precision_modes"][label] = entry
    rebuild = timed_rebuild(graph.clone(), args.repeats, device)
    result["graph_rebuild_float64"] = rebuild
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
