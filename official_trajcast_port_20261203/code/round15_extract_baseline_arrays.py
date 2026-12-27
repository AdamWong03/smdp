"""Extract full 5 fs positions/velocities of the six frozen original-B 500 ps
baseline trajectories into compact float32 .npy arrays for unified P2 analysis.

Reads original Round-6/7/11 trajectory files read-only; writes only under
results/round15/p2_rollouts/baseline_arrays/.
"""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, sys, time, multiprocessing as mp
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round12_trajectory_consistency as T12

OUT = R.OUT / "p2_rollouts" / "baseline_arrays"
CFG = R.load_config()
JOBS = []
for seed in R.SEED_ORDER:
    for state in ("val0", "val600"):
        key = "val0" if state == "val0" else "val600"
        src = R.ROOT / CFG["p2_rollouts"]["baseline_reuse"][seed][key] / "trajectory.extxyz"
        JOBS.append((f"{seed}_B_{state}", src, 100001))

def one(item):
    name, src, nframes = item
    t0 = time.time()
    qout = OUT / f"{name}_positions.f32.npy"
    vout = OUT / f"{name}_velocities.f32.npy"
    meta = OUT / f"{name}.json"
    if qout.exists() and vout.exists() and meta.exists():
        return name, "exists", 0.0
    q, v, cell, nread = T12.read_sampled_extxyz(src, stride=1, max_frames=nframes)
    if len(q) != nframes:
        raise RuntimeError(f"{name}: expected {nframes} frames got {len(q)}")
    np.save(qout, np.asarray(q, dtype=np.float32))
    np.save(vout, np.asarray(v, dtype=np.float32))
    rec = {"name": name, "source": str(src), "frames": int(len(q)),
           "q_sha256": R.sha256_file(qout), "v_sha256": R.sha256_file(vout),
           "q_bytes": os.path.getsize(qout), "v_bytes": os.path.getsize(vout),
           "cell": np.asarray(cell).tolist(), "elapsed_s": time.time() - t0}
    R.write_json(meta, rec)
    return name, "done", rec["elapsed_s"]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("fork")) as ex:
        futs = [ex.submit(one, j) for j in JOBS]
        for f in concurrent.futures.as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:
                print("ERROR", repr(e), flush=True)

if __name__ == "__main__":
    main()
