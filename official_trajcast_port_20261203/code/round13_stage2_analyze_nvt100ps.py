"""Run 100 ps analyses for Stage-2 NVT trajectories, Official reference first 100 ps,
and Reference MD 0.1 ps sampled cache. Only reads trajectories; writes under
results/round13_stage2/nvt100ps_analysis/ and nvt100ps_refs/.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round13_common as R13

EXP = R13.ROOT
S2 = EXP / "results/round13_stage2"
NVT = S2 / "nvt100ps"
REFS = S2 / "nvt100ps_refs"
ANA = S2 / "nvt100ps_analysis"
PY = "/data1/wyd/envs/mlip/bin/python"
REF_SNAP = "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz"
LINES = ["P0_seed1", "P0_seed2", "P3_seed1", "P3_seed2"]
STATES = [0, 600]


def run(cmd, log):
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"\n[{time.strftime('%F %T')}] CMD {' '.join(map(str, cmd))}\n")
        f.flush()
        rc = subprocess.call([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT,
                             env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        f.write(f"[{time.strftime('%F %T')}] RC={rc}\n")
    return rc


def analyze_one(traj: Path, outdir: Path, max_frames: int):
    outdir.mkdir(parents=True, exist_ok=True)
    traj = traj.resolve()
    jobs = []
    if not (outdir / "analysis_v2.json").exists():
        jobs.append([PY, "code/analyze_rollout_v2.py", "--trajectory", traj,
                     "--reference", REF_SNAP, "--output", outdir / "analysis_v2.json",
                     "--dt-fs", "5", "--extra-dof", "6", "--thermalization-frames", "4000",
                     "--rdf-rmax", "6.2", "--rdf-bins", "155", "--rdf-stride", "100",
                     "--motion-stride", "100", "--msd-max-ps", "0",
                     "--fit-intervals", "10-60,10-40,20-60", "--block-ps", "80",
                     "--block-fit", "10-60", "--skip-vacf", "--max-frames", str(max_frames)])
    if not (outdir / "events.json").exists():
        jobs.append([PY, "code/detect_water_events.py", "--trajectory", traj,
                     "--output", outdir / "events.json", "--stride", "20",
                     "--dt-fs", "5", "--limit-ps", "100"])
    if not (outdir / "traj_metrics.json").exists():
        jobs.append([PY, "code/round13_stage2_traj_metrics.py", "--extxyz", traj,
                     "--output", outdir / "traj_metrics.json", "--duration-ps", "100",
                     "--thermalization-ps", "20", "--fit-lo", "10", "--fit-hi", "60"])
    rcs = []
    for j in jobs:
        rcs.append(run(j, outdir / "analysis_commands.log"))
    return outdir.name, rcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=4)
    args = ap.parse_args()
    ANA.mkdir(parents=True, exist_ok=True)
    REFS.mkdir(parents=True, exist_ok=True)
    tasks = []
    # Stage2 trajectories
    for line in LINES:
        for state in STATES:
            d = NVT / f"{line}_val{state}_100ps"
            traj = d / "trajectory.extxyz"
            if not (d / "COMPLETED").exists() or not traj.exists():
                print(f"[ana100] missing Stage2 trajectory {d}", flush=True)
                continue
            tasks.append((traj, ANA / f"{line}_val{state}_100ps", 20001))
    # Official first 100ps from existing matched 500ps trajectories
    for state in STATES:
        traj = EXP / f"results/round11/official_trajcast/traj_published_matched_val{state}_500ps/trajectory.extxyz"
        if not traj.exists():
            print(f"[ana100] missing Official trajectory {traj}", flush=True)
            continue
        tasks.append((traj, REFS / f"official_val{state}_100ps", 20001))
    # Reference MD 100ps metrics from npz
    ref_out = REFS / "reference_md_100ps"
    ref_out.mkdir(parents=True, exist_ok=True)
    if not (ref_out / "traj_metrics.json").exists():
        rc = run([PY, "code/round13_stage2_traj_metrics.py", "--reference-npz",
                  EXP / "results/round10_collective_cache/water_prim_reference_2p5ns.npz",
                  "--output", ref_out / "traj_metrics.json", "--duration-ps", "100",
                  "--thermalization-ps", "20", "--fit-lo", "10", "--fit-hi", "60"],
                 ref_out / "analysis_commands.log")
        print(f"[ana100] reference_md traj_metrics rc={rc}", flush=True)
    print(f"[ana100] analyzing {len(tasks)} trajectories with {args.max_workers} workers", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futs = {ex.submit(analyze_one, t, o, m): str(o) for t, o, m in tasks}
        for fut in concurrent.futures.as_completed(futs):
            try:
                name, rcs = fut.result()
                print(f"[ana100] done {name} rcs={rcs}", flush=True)
            except Exception as e:
                print(f"[ana100] ERROR {futs[fut]}: {e}", flush=True)


if __name__ == "__main__":
    main()
