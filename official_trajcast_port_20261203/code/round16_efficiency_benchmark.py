"""Round-16A efficiency benchmark (batch-1 gate protocol + batch-8 where memory allows).

Measures Real VAL forward latency (CUDA events), peak memory, parameter count,
optional FLOP counts and optional training-step latency for:
  DSRTv3 direct / ballistic FP32 checkpoints,
  Official EfficientTrajCastModel FP32 checkpoint (equal-precision control),
  Official published EfficientTrajCastModel FP64 (speedup reference).
Gate speed ratios are computed on the single-graph (batch-1) forward protocol
consistent with the existing Round-11 efficiency benchmark; batch-8 results are
reported additionally where GPU memory permits.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round16_common as R
from round16_dsrtv3_model import DSRTv3Config, DSRTv3Transition

PUBLISHED = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/"
                 "trajcast_published_water/published_checkpoint.pt")


def load_dsrtv3(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = dict(payload["config"]["model"])
    rms = tuple(payload["config"]["normalization"]["rms_targets"])
    m = DSRTv3Transition(DSRTv3Config(**mcfg), rms_targets=rms)
    m.load_state_dict(payload["model"], strict=True)
    return m


def load_official_fp32(path):
    from trajcast.model.models import EfficientTrajCastModel
    payload = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = dict(payload["config"]["model"])
    rms = payload["config"]["normalization"]["rms_targets"]
    m = EfficientTrajCastModel(config=mcfg, rms_targets=[float(rms[0]), float(rms[1])],
                               mean_targets=[0.0, 0.0])
    m.load_state_dict(payload["model"], strict=True)
    m.float()
    return m


def load_official_fp64():
    """Caller must set torch default dtype to float64 and keep it during forward."""
    from trajcast.model.models import EfficientTrajCastModel
    payload = torch.load(PUBLISHED, map_location="cpu", weights_only=False)
    mcfg = dict(payload["resolved_native_model_config"])
    mcfg["precision"] = 64
    mcfg["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    rms = payload["rms_targets"]
    if torch.is_tensor(rms):
        rms = [float(rms[0]), float(rms[1])]
    m = EfficientTrajCastModel(config=mcfg, rms_targets=rms, mean_targets=[0.0, 0.0])
    m.load_state_dict(payload["model"], strict=True)
    m.double()
    return m


def cast_batch(batch, dtype):
    b = batch.clone()
    for k, v in list(b.to_dict().items()):
        if torch.is_tensor(v) and torch.is_floating_point(v):
            b[k] = v.to(dtype=dtype)
    return b


def bench_forward(model, batch, device, dtype, warmup=3, iters=10):
    model.eval()
    b = cast_batch(batch, dtype).to(device)
    model.to(device=device)
    if dtype == torch.float64:
        # ensure all floating params/buffers are double without relying on dtype cast of TS modules
        pass
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(b)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(iters):
            if device.type == "cuda":
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record(); _ = model(b); e.record(); torch.cuda.synchronize(device)
                times.append(s.elapsed_time(e))
            else:
                t0 = time.perf_counter(); _ = model(b)
                times.append((time.perf_counter() - t0) * 1000)
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    return {"mean_ms": float(statistics.mean(times)),
            "median_ms": float(statistics.median(times)),
            "std_ms": float(statistics.pstdev(times)),
            "iters": iters, "warmup": warmup, "peak_cuda_mem_bytes": peak}


def bench_step(model, batch, device, iters=3, warmup=1):
    model.train()
    b = cast_batch(batch, torch.float32).to(device)
    model.to(device=device, dtype=torch.float32)
    times = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(warmup + iters):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
        t0 = time.perf_counter()
        out = model(b)
        if isinstance(out, dict):
            loss = out["displacements"].square().mean() + out["velocities"].square().mean()
        else:
            loss = out.target.square().mean()
        loss.backward()
        if device.type == "cuda":
            e.record(); torch.cuda.synchronize(device)
            dt = s.elapsed_time(e)
        else:
            dt = (time.perf_counter() - t0) * 1000
        if i >= warmup:
            times.append(dt)
        model.zero_grad(set_to_none=True)
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    return {"mean_ms": float(statistics.mean(times)),
            "median_ms": float(statistics.median(times)),
            "iters": iters, "warmup": warmup, "peak_cuda_mem_bytes": peak}


def flops_forward(model, batch, device, dtype):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        b = cast_batch(batch, dtype).to(device)
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                _ = model(b)
        return {"total_flops": int(fc.get_total_flops())}
    except Exception as exc:
        return {"error": repr(exc)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--official-fp32-ckpt", type=Path, default=None)
    ap.add_argument("--dsrtv3-direct-ckpt", type=Path, default=None)
    ap.add_argument("--dsrtv3-ballistic-ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=R.OUT / "efficiency/efficiency_16a.json")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    val = R.load_graphs("val")
    b1 = Batch.from_data_list(val[:1])
    b8 = Batch.from_data_list(val[:8])
    res = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "batch1": {"graphs": 1, "atoms": int(b1.pos.shape[0]), "edges": int(b1.edge_index.shape[1])},
        "batch8": {"graphs": 8, "atoms": int(b8.pos.shape[0]), "edges": int(b8.edge_index.shape[1])},
        "torch_version": torch.__version__, "iters": args.iters,
        "gate_protocol": "single-graph batch-1 forward median latency (Round-11 convention); TF32 disabled; FP32 models vs official published FP64",
    }
    # official FP64 reference (batch1 always; batch8 only if memory allows)
    # Official FP64 must be built and executed with default float64 kept active
    # (matches code/eval_official_checkpoint.py; casting a TorchScript e3nn
    # module after construction under float32 triggers a scripted-op failure).
    torch.set_default_dtype(torch.float64)
    try:
        m = load_official_fp64()
        rec = {"n_params": int(sum(p.numel() for p in m.parameters())), "checkpoint": str(PUBLISHED)}
        try:
            rec["forward_batch1"] = bench_forward(m, b1, device, torch.float64, iters=min(5, args.iters))
            rec["flops_batch1"] = flops_forward(m, b1, device, torch.float64)
        except RuntimeError as exc:
            rec["error_batch1"] = str(exc)[:500]
        res["official_fp64"] = rec
        del m
    finally:
        torch.set_default_dtype(torch.float32)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bk = [("official_fp32", args.official_fp32_ckpt, load_official_fp32),
          ("dsrtv3_direct", args.dsrtv3_direct_ckpt, load_dsrtv3),
          ("dsrtv3_ballistic", args.dsrtv3_ballistic_ckpt, load_dsrtv3)]
    for label, path, loader in bk:
        if not path or not Path(path).is_file():
            continue
        m = loader(path)
        rec = {"checkpoint": str(path),
               "n_params": int(sum(p.numel() for p in m.parameters()))}
        try:
            rec["forward_batch1"] = bench_forward(m, b1, device, torch.float32, iters=args.iters)
            rec["flops_batch1"] = flops_forward(m, b1, device, torch.float32)
        except RuntimeError as exc:
            rec["error_batch1"] = str(exc)[:300]
            if device.type == "cuda":
                torch.cuda.empty_cache()
        try:
            rec["forward_batch8"] = bench_forward(m, b8, device, torch.float32, iters=min(5, args.iters))
            rec["flops_batch8"] = flops_forward(m, b8, device, torch.float32)
        except RuntimeError as exc:
            rec["error_batch8"] = str(exc)[:300]
            if device.type == "cuda":
                torch.cuda.empty_cache()
        try:
            rec["train_step_batch4"] = bench_step(m, Batch.from_data_list(val[:4]), device)
        except RuntimeError as exc:
            rec["error_train_step_batch4"] = str(exc)[:300]
            if device.type == "cuda":
                torch.cuda.empty_cache()
        res[label] = rec
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ratios = {}
    t64 = (res.get("official_fp64", {}).get("forward_batch1") or {}).get("median_ms")
    for label in ("official_fp32", "dsrtv3_direct", "dsrtv3_ballistic"):
        t = (res.get(label, {}).get("forward_batch1") or {}).get("median_ms")
        if t64 and t:
            ratios[f"official_fp64_over_{label}_batch1"] = t64 / t
    t32 = (res.get("official_fp32", {}).get("forward_batch1") or {}).get("median_ms")
    td = (res.get("dsrtv3_direct", {}).get("forward_batch1") or {}).get("median_ms")
    if t32 and td:
        ratios["official_fp32_over_dsrtv3_direct_batch1"] = t32 / td
    res["ratios"] = ratios
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(json.dumps({"out": str(args.out), "ratios": ratios,
                      "latency_ms": {k: (res.get(k, {}).get("forward_batch1") or {}).get("median_ms")
                                     for k in ("official_fp64", "official_fp32", "dsrtv3_direct", "dsrtv3_ballistic")}},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
