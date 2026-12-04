"""Matched inference timing for the published TrajCast checkpoint and DSRT.

Model-only forward and graph-rebuild costs are measured separately on the same
official test frame.  Native precisions are reported (published: FP64, DSRT:
FP32); the graph cutoff difference (6 Å vs 4.5 Å) is recorded explicitly.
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
    model = EfficientTrajCastModel(
        config=config,
        rms_targets=payload["rms_targets"],
        mean_targets=[0.0, 0.0],
    )
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def load_dsrt(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = RelationalTransition(
        config["model"], rms_targets=config["normalization"]["rms_targets"]
    )
    model.load_state_dict(payload["model"])
    model = model.to(device).eval()
    return DSRTForecastAdapter(model), payload


def timed_forward(model, graph, repeats, device):
    times = []
    for _ in range(3):
        graph = graph.to(device)
        with torch.inference_mode():
            _ = model(graph)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    for _ in range(repeats):
        graph = graph.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model(graph)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    return times


def timed_graph(graph, repeats, device):
    graph = graph.to(device)
    times = []
    for _ in range(3):
        graph.update_edge_index()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        graph.update_edge_index()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    return times


def summarize(times, dt_fs):
    mean = statistics.mean(times)
    return {
        "mean_s": mean,
        "median_s": statistics.median(times),
        "std_s": statistics.pstdev(times),
        "steps_per_s": 1.0 / mean,
        "ns_per_day": 86400.0 * dt_fs / 1.0e6 / mean,
        "samples": times,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-checkpoint", type=Path, required=True)
    parser.add_argument("--dsrt-checkpoint", type=Path, required=True)
    parser.add_argument("--official-cache", type=Path, required=True)
    parser.add_argument("--dsrt-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)
    official, official_payload = load_official(args.official_checkpoint, device)
    official_ds = AtomicGraphDataset(
        root=str(args.official_cache), name="water_test", cutoff_radius=6.0,
        files="water_test.extxyz",
    )
    official_graph = official_ds[0]
    official_graph.batch = torch.zeros(official_graph.num_nodes, dtype=torch.long)

    torch.set_default_dtype(torch.float32)
    dsrt, dsrt_payload = load_dsrt(args.dsrt_checkpoint, device)
    dsrt_ds = AtomicGraphDataset(
        root=str(args.dsrt_cache), name="water_test", cutoff_radius=4.5,
        files=["test.extxyz"],
    )
    dsrt_graph = dsrt_ds[0]
    dsrt_graph.batch = torch.zeros(dsrt_graph.num_nodes, dtype=torch.long)
    dsrt_graph = dsrt_graph.clone().apply(
        lambda x: x.float() if x.is_floating_point() else x
    )

    torch.set_default_dtype(torch.float64)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    official_times = timed_forward(official, official_graph.clone(), args.repeats, device)
    official_memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    torch.set_default_dtype(torch.float32)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    dsrt_times = timed_forward(dsrt, dsrt_graph.clone(), args.repeats, device)
    dsrt_memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0

    official_graph_rebuild = timed_graph(official_graph.clone(), args.repeats, device)
    dsrt_graph_rebuild = timed_graph(dsrt_graph.clone(), args.repeats, device)

    result = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "repeats": args.repeats,
        "dt_fs": 5.0,
        "official": {
            "checkpoint": str(args.official_checkpoint),
            "parameters": sum(p.numel() for p in official.parameters()),
            "precision": "float64",
            "cutoff_A": 6.0,
            "edges": int(official_graph.num_edges),
            "forward": summarize(official_times, 5.0),
            "graph_rebuild": summarize(official_graph_rebuild, 5.0),
            "peak_cuda_bytes": official_memory,
        },
        "dsrt": {
            "checkpoint": str(args.dsrt_checkpoint),
            "parameters": sum(p.numel() for p in dsrt.parameters()),
            "precision": "float32",
            "cutoff_A": 4.5,
            "edges": int(dsrt_graph.num_edges),
            "forward": summarize(dsrt_times, 5.0),
            "graph_rebuild": summarize(dsrt_graph_rebuild, 5.0),
            "peak_cuda_bytes": dsrt_memory,
            "selected_epoch": int(dsrt_payload["epoch"]) + 1,
            "selected_optimizer_steps": int(dsrt_payload.get("optimizer_steps", -1)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
