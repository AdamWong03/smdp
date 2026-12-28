"""Extract float32 position/velocity arrays from Round-16 (and Round-15 T0)
500 ps rollout trajectories into results/round16/rollout_metrics/arrays/.

Completed trajectories only. Original-B baseline arrays from Round-15 are
reused in place and are not duplicated.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round12_trajectory_consistency as T12

OUT = R.ROOT / "results/round16/rollout_metrics/arrays"
SEEDS = ["seed1", "seed2", "seed3"]
ARMS = ["R16_Aug", "R16_Rev1", "R16_Rev2"]


def jobs(include_round15_t0=False):
    out = []
    for seed in SEEDS:
        for arm in ARMS:
            base = R.ROOT / f"results/round16/rollout_metrics/rollouts/{seed}_{arm}"
            if not (base / "ARM_COMPLETED").exists():
                continue
            for state in ("val0", "val600"):
                src = base / state / "trajectory.extxyz"
                if src.is_file():
                    out.append((f"round16_{seed}_{arm}_{state}", src, 100001))
    if include_round15_t0:
        for seed in SEEDS:
            base = R.OUT / f"p2_rollouts/rollouts/{seed}_T0"
            if not (base / "ARM_COMPLETED").exists():
                continue
            for state in ("val0", "val600"):
                src = base / state / "trajectory.extxyz"
                if src.is_file():
                    out.append((f"round15_{seed}_T0_{state}", src, 100001))
    return out


def one(item):
    name, src, nframes = item
    t0 = time.time()
    qout = OUT / f"{name}_positions.f32.npy"
    vout = OUT / f"{name}_velocities.f32.npy"
    meta_p = OUT / f"{name}.json"
    if qout.exists() and vout.exists() and meta_p.exists():
        return name, "exists", 0.0
    q, v, cell, nread = T12.read_sampled_extxyz(src, stride=1, max_frames=nframes)
    if len(q) != nframes:
        raise RuntimeError(f"{name}: expected {nframes} frames got {len(q)}")
    np.save(qout, np.asarray(q, dtype=np.float32))
    np.save(vout, np.asarray(v, dtype=np.float32))
    rec = {
        "name": name, "source": str(src), "frames": int(len(q)),
        "duration_ps": 500.0, "dt_fs": 5.0,
        "q_path": str(qout), "v_path": str(vout),
        "q_sha256": R.sha256_file(qout), "v_sha256": R.sha256_file(vout),
        "q_bytes": os.path.getsize(qout), "v_bytes": os.path.getsize(vout),
        "cell": np.asarray(cell, dtype=np.float64).tolist(),
        "elapsed_s": time.time() - t0,
    }
    R.write_json(meta_p, rec)
    return name, "done", rec["elapsed_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-round15-t0", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    js = jobs(include_round15_t0=args.include_round15_t0)
    if args.only:
        wanted = set(args.only.split(","))
        js = [j for j in js if j[0] in wanted]
    print(json.dumps({"event": "extract_start", "n_jobs": len(js), "jobs": [j[0] for j in js]}), flush=True)
    if not js:
        return
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=__import__("multiprocessing").get_context("fork")) as ex:
        futs = [ex.submit(one, j) for j in js]
        for f in concurrent.futures.as_completed(futs):
            try:
                name, status, elapsed = f.result()
                print(json.dumps({"event": "extract_one", "name": name, "status": status,
                                  "elapsed_s": elapsed}), flush=True)
            except Exception as exc:
                print(json.dumps({"event": "extract_error", "error": repr(exc)}), flush=True)
    print(json.dumps({"event": "extract_done"}), flush=True)


if __name__ == "__main__":
    main()
