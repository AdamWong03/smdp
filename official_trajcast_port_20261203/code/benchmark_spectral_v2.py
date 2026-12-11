"""Benchmark DSRT v2 model forward with collective context off/future/current.

Loads the same backbone checkpoint, optionally toggles the collective module,
and times full model forwards on a real cached batch.  Reports model-only
latency, throughput and CUDA peak memory, plus collective-module latency via a
forward hook.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(ROOT))

from relational_transition import RelationalTransition  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402


def summarize(values):
    mean = statistics.mean(values)
    return {
        "mean_s": mean,
        "median_s": statistics.median(values),
        "std_s": statistics.pstdev(values),
        "min_s": min(values),
        "max_s": max(values),
        "samples": values,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=["water", "quartz"], required=True)
    parser.add_argument("--mode", choices=["off", "spectral_future", "spectral_current"],
                        required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = dict(payload["config"])
    config["model"] = dict(config["model"])
    config["model"]["collective_context"] = args.mode
    model = RelationalTransition(
        config["model"], rms_targets=config["normalization"]["rms_targets"])
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    model.to(device).eval()
    print(f"load: missing={len(missing)} unexpected={len(unexpected)}")

    if args.system == "water":
        cache, name, cutoff = ROOT / "cache_6p0", "water_val", 6.0
    else:
        cache, name, cutoff = ROOT / "cache_quartz30", "quartz_val", 4.5
    dataset = AtomicGraphDataset(
        root=str(cache), name=name, cutoff_radius=cutoff, files="val.extxyz")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0)
    data = next(iter(loader)).to(device)

    # Time collective module directly through a wrapper around its forward.
    module_times = []
    collective = getattr(model, "collective", None)
    if collective is not None:
        original_forward = collective.forward

        def timed_forward(*fargs, **fkwargs):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                out = original_forward(*fargs, **fkwargs)
                stop.record()
                torch.cuda.synchronize(device)
                module_times.append(start.elapsed_time(stop) / 1000.0)
                return out
            return original_forward(*fargs, **fkwargs)

        collective.forward = timed_forward

    times = []
    for _ in range(args.warmup):
        with torch.inference_mode():
            _ = model(data)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model(data)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)

    result = {
        "system": args.system,
        "mode": args.mode,
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "batch_size": args.batch_size,
        "atoms": int(data.num_nodes),
        "edges": int(data.num_edges),
        "parameters": sum(p.numel() for p in model.parameters()),
        "collective_parameters": (
            sum(p.numel() for p in collective.parameters()) if collective is not None else 0),
        "forward": summarize(times),
        "collective_forward": summarize(module_times) if module_times else None,
        "peak_cuda_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0),
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
