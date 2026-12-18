"""Round-11 end-to-end propagation + neighbor-list benchmark (pinned Forecast).

Runs a short 20-step propagation for each required model/variant through the
same run_dsrt_rollout.py / run_official_rollout.py entry points used for
science, records tqdm elapsed time (integer-second resolution; shared-GPU load
caveat), and separately measures CPU neighbor-list graph construction time.
Outputs to /dev/shm so disk I/O is excluded from the step timer beyond extxyz
writing to memory-backed storage.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
SG = EXP / "size_generalization"
PY = "/data1/wyd/envs/mlip/bin/python"
VALW = "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz"
VALQ = "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_quartz/dataset/quartz/val.extxyz"
PUB = "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt"


def parse_tqdm_seconds(log_text: str, steps: int):
    txt = log_text.replace("\r", "\n")
    pats = re.findall(r"(\d+)/%d \[([0-9:]+)<" % steps, txt)
    if not pats:
        return None
    vals = pats[-1][1].split(":")
    sec = 0
    for x in vals:
        sec = sec * 60 + int(x)
    return float(sec)


def run_dsrt(label, ckpt, init, frame, timestep, extra, steps):
    out = Path("/dev/shm") / f"r11_prop_{label}.extxyz"
    log = EXP / "logs" / f"round11_prop_{label}.log"
    cmd = [PY, "code/run_dsrt_rollout.py", "--checkpoint", str(ckpt),
           "--initial", str(init), "--frame", str(frame), "--ensemble", "nvt",
           "--steps", str(steps), "--timestep", str(timestep), "--tdamp", "50",
           "--temperature", "300", "--seed", "42", "--extra-dof", "6",
           "--zero-angular-every", "100", "--zero-linear-every", "1",
           "--write-every", "1", "--device", "cuda", "--output", str(out)] + extra
    t0 = time.time()
    p = subprocess.run(cmd, cwd=EXP, capture_output=True, text=True)
    wall = time.time() - t0
    log.write_text(p.stdout + "\n" + p.stderr)
    if p.returncode != 0:
        return {"error": f"rc={p.returncode}", "log": str(log)}
    if out.exists():
        out.unlink()
    sec = parse_tqdm_seconds(p.stdout + "\n" + p.stderr, steps)
    return {
        "steps": steps,
        "tqdm_elapsed_seconds": sec,
        "wall_seconds_including_import_load": wall,
        "ms_per_step": (sec / steps * 1000.0 if sec else None),
        "steps_per_s": (steps / sec if sec else None),
        "ns_per_day": ((steps * timestep * 1000.0 / sec) * 86400.0 / 1e6 if sec else None),
        "simulated_timestep_fs": timestep,
        "timer_resolution_seconds": 1,
        "includes": "pinned Forecast step: model forward + graph rebuild + CSVR thermostat + momentum treatment + extxyz write to /dev/shm; excludes Python import/model load and disk I/O",
    }


def run_official(label, init, frame, steps):
    out = Path("/dev/shm") / f"r11_prop_{label}.extxyz"
    log = EXP / "logs" / f"round11_prop_{label}.log"
    cmd = [PY, "code/run_official_rollout.py", "--checkpoint", PUB,
           "--initial", str(init), "--frame", str(frame), "--ensemble", "nvt",
           "--steps", str(steps), "--tdamp", "50", "--temperature", "300",
           "--seed", "42", "--write-every", "1", "--zero-linear-every", "1",
           "--zero-angular-every", "100", "--output", str(out)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=EXP, capture_output=True, text=True)
    wall = time.time() - t0
    log.write_text(p.stdout + "\n" + p.stderr)
    if p.returncode != 0:
        return {"error": f"rc={p.returncode}", "log": str(log)}
    if out.exists():
        out.unlink()
    sec = parse_tqdm_seconds(p.stdout + "\n" + p.stderr, steps)
    return {
        "steps": steps,
        "tqdm_elapsed_seconds": sec,
        "wall_seconds_including_import_load": wall,
        "ms_per_step": (sec / steps * 1000.0 if sec else None),
        "steps_per_s": (steps / sec if sec else None),
        "ns_per_day": ((steps * 5.0 * 1000.0 / sec) * 86400.0 / 1e6 if sec else None),
        "simulated_timestep_fs": 5.0,
        "timer_resolution_seconds": 1,
        "includes": "official Forecast step: model forward + graph rebuild + CSVR thermostat + mixed momentum treatment + extxyz write to /dev/shm; excludes import/model load and disk I/O",
    }


def neighbor_list_timing():
    code = r'''
import sys, time, json, statistics
import torch
torch.serialization.add_safe_globals([slice])
_OL = torch.load
def _load_any(*a, **k):
    k.setdefault("weights_only", False)
    return _OL(*a, **k)
torch.load = _load_any
import ase.io
from pathlib import Path
EXP = Path("/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203")
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
from trajcast.data.atomic_graph import AtomicGraph
from trajcast.utils.misc import convert_ase_atoms_to_dictionary, format_values_in_dictionary
atoms_w = ase.io.read("/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz", index=0, format="extxyz")
atoms_q = ase.io.read("/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_quartz/dataset/quartz/val.extxyz", index=0, format="extxyz")
items = [
    ("water192", atoms_w, 6.0, {1: 0, 8: 1}),
    ("water1536", ase.io.read(str(EXP / "size_generalization/water_super_initial.extxyz"), index=0, format="extxyz"), 6.0, {1: 0, 8: 1}),
    ("quartz162", atoms_q, 4.5, {8: 0, 14: 1}),
    ("quartz1296", ase.io.read(str(EXP / "size_generalization/quartz_super_initial.extxyz"), index=0, format="extxyz"), 4.5, {8: 0, 14: 1}),
]
out = {}
for name, atoms, cut, mapper in items:
    ts = []
    g = None
    for _ in range(10):
        t0 = time.perf_counter()
        d = format_values_in_dictionary(convert_ase_atoms_to_dictionary(atoms))
        g = AtomicGraph.from_atoms_dict(d, r_cut=cut, atom_type_mapper=mapper)
        ts.append(time.perf_counter() - t0)
    out[name] = {"median_ms": statistics.median(ts) * 1000, "min_ms": min(ts) * 1000,
                 "max_ms": max(ts) * 1000, "atoms": len(atoms),
                 "edges": int(g.edge_index.shape[1]), "cutoff": cut, "repeats": 10}
print(json.dumps(out))
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([PY, "-c", code], cwd=EXP, capture_output=True, text=True, env=env)
    (EXP / "logs/round11_prop_neighbor_timing.log").write_text(p.stdout + "\n" + p.stderr)
    if p.returncode != 0:
        return {"error": p.stderr[-1200:]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", type=Path, default=EXP / "results/round11/efficiency/efficiency_propagation.json")
    args = ap.parse_args()
    gpu_before = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        text=True).strip().splitlines()
    out = {
        "note": "Shared cluster GPUs; timings are shared-load latency observations, not exclusive-hardware peaks. tqdm integer-second resolution; use model-only benchmark for operator latency precision.",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu_before": gpu_before,
        "neighbor_list": neighbor_list_timing(),
        "propagation": {},
    }
    water_192 = {
        "A": ("runs/dsrt_c_v2_water_A_50k/best.pt", []),
        "orig_B": ("runs/dsrt_c_v2_water_B_50k/best.pt", []),
        "orig_C": ("runs/dsrt_c_v2_water_C_50k/best.pt", []),
        "fixed_B": ("runs/dsrt_c_v2_water_B_50k/best.pt", ["--spectral-fixed-physical", "--spectral-system", "water"]),
        "fixed_B_S3": ("runs/dsrt_c_v2_water_B_50k/best.pt", ["--spectral-fixed-physical", "--spectral-system", "water", "--spectral-normalization-mode", "current_cell"]),
        "fixed_C": ("runs/dsrt_c_v2_water_C_50k/best.pt", ["--spectral-fixed-physical", "--spectral-system", "water", "--spectral-phase", "current"]),
    }
    water_1536 = {
        "A": ("runs/dsrt_c_v2_water_A_50k/best.pt", []),
        "orig_B": ("runs/dsrt_c_v2_water_B_50k/best.pt", []),
        "fixed_B": ("runs/dsrt_c_v2_water_B_50k/best.pt", ["--spectral-fixed-physical", "--spectral-system", "water"]),
        "fixed_B_S3": ("runs/dsrt_c_v2_water_B_50k/best.pt", ["--spectral-fixed-physical", "--spectral-system", "water", "--spectral-normalization-mode", "current_cell"]),
        "fixed_C": ("runs/dsrt_c_v2_water_C_50k/best.pt", ["--spectral-fixed-physical", "--spectral-system", "water", "--spectral-phase", "current"]),
    }
    quartz_162 = {
        "A": ("runs/dsrt_c_v2_quartz_A_50k/best.pt", []),
        "orig_B": ("runs/dsrt_c_v2_quartz_B_50k/best.pt", []),
        "orig_C": ("runs/dsrt_c_v2_quartz_C_50k/best.pt", []),
    }
    quartz_1296 = {
        "A": ("runs/dsrt_c_v2_quartz_A_50k/best.pt", []),
        "orig_B": ("runs/dsrt_c_v2_quartz_B_50k/best.pt", []),
        "fixed_B": ("runs/dsrt_c_v2_quartz_B_50k/best.pt", ["--spectral-fixed-physical", "--spectral-system", "quartz"]),
        "fixed_C": ("runs/dsrt_c_v2_quartz_C_50k/best.pt", ["--spectral-fixed-physical", "--spectral-system", "quartz", "--spectral-phase", "current"]),
    }
    out["propagation"]["water192_official"] = run_official("water192_official", VALW, 0, args.steps)
    for name, (ck, extra) in water_192.items():
        out["propagation"][f"water192_{name}"] = run_dsrt(f"water192_{name}", EXP / ck, VALW, 0, 5.0, extra, args.steps)
    for name, (ck, extra) in water_1536.items():
        out["propagation"][f"water1536_{name}"] = run_dsrt(f"water1536_{name}", EXP / ck, SG / "water_super_initial.extxyz", 0, 5.0, extra, args.steps)
    for name, (ck, extra) in quartz_162.items():
        out["propagation"][f"quartz162_{name}"] = run_dsrt(f"quartz162_{name}", EXP / ck, VALQ, 0, 30.0, extra, args.steps)
    for name, (ck, extra) in quartz_1296.items():
        out["propagation"][f"quartz1296_{name}"] = run_dsrt(f"quartz1296_{name}", EXP / ck, SG / "quartz_super_initial.extxyz", 0, 30.0, extra, args.steps)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out["gpu_after"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        text=True).strip().splitlines()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
