"""Finalize resumed Quartz 15 ns jobs from three verified segments.

Segments for orig_B/C VAL300 and ind_B VAL600:
  seg1: frames 0..250000 (250001 frames, ends at state_250k)
  seg2: frames 250001..375000 (125000 frames, ends at state_375k)
  seg3: continuation from state_375k; frame 0 duplicates state_375k, use
        frames 1..125000 (125000 frames)
Total: 500001 frames = 15.000 ns at 30 fs.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analysis_v2 import minimum_image  # noqa: E402

LINES_PER_FRAME = 164  # 162 atoms + 2 header lines
TOTAL_FRAMES = 500001
EXPECTED_LINES = TOTAL_FRAMES * LINES_PER_FRAME

JOBS = {
    ("orig_B", 300): {
        "seg1": ROOT / "results/round7_quartz_15ns_partial/"
        "orig_B_val300_seed42_15ns_part1/trajectory_part1_trimmed_250k.extxyz",
        "seg2": ROOT / "results/round7_quartz_15ns/"
        "orig_B_val300_seed42_15ns/trajectory_part2a_trimmed_125k.extxyz",
        "seg3": Path("/dev/shm/q15_orig_B_300_traj3.extxyz"),
        "diag3": Path("/dev/shm/q15_orig_B_300_diag3.csv"),
        "proto3": Path("/dev/shm/q15_orig_B_300_traj3.protocol.json"),
        "log3": ROOT / "logs/round7_quartz15_orig_B_val300_part3.log",
        "part1_dir": ROOT / "results/round7_quartz_15ns_partial/"
        "orig_B_val300_seed42_15ns_part1",
    },
    ("orig_C", 300): {
        "seg1": ROOT / "results/round7_quartz_15ns_partial/"
        "orig_C_val300_seed42_15ns_part1/trajectory_part1_trimmed_250k.extxyz",
        "seg2": ROOT / "results/round7_quartz_15ns/"
        "orig_C_val300_seed42_15ns/trajectory_part2a_trimmed_125k.extxyz",
        "seg3": Path("/dev/shm/q15_orig_C_300_traj3.extxyz"),
        "diag3": Path("/dev/shm/q15_orig_C_300_diag3.csv"),
        "proto3": Path("/dev/shm/q15_orig_C_300_traj3.protocol.json"),
        "log3": ROOT / "logs/round7_quartz15_orig_C_val300_part3.log",
        "part1_dir": ROOT / "results/round7_quartz_15ns_partial/"
        "orig_C_val300_seed42_15ns_part1",
    },
    ("ind_B", 600): {
        "seg1": ROOT / "results/round7_quartz_15ns_partial/"
        "ind_B_val600_seed42_15ns_gpu5_part1/"
        "trajectory_part1_trimmed_250k.extxyz",
        "seg2": ROOT / "results/round7_quartz_15ns_partial/"
        "ind_B_val600_seed42_15ns_gpu1_part2a/"
        "trajectory_part2a_trimmed_125k.extxyz",
        "seg3": Path("/dev/shm/q15_ind_B_600_traj3.extxyz"),
        "diag3": Path("/dev/shm/q15_ind_B_600_diag3.csv"),
        "proto3": Path("/dev/shm/q15_ind_B_600_traj3.protocol.json"),
        "log3": ROOT / "logs/round7_quartz15_ind_B_val600_part3.log",
        "part1_dir": ROOT / "results/round7_quartz_15ns_partial/"
        "ind_B_val600_seed42_15ns_gpu5_part1",
    },
}


def parse_frame(lines):
    n = int(lines[0])
    assert n == 162, n
    lat = np.array(list(map(float, re.search(
        r'Lattice="([^"]+)"', lines[1]).group(1).split()))).reshape(3, 3)
    rows = np.array([[float(x) for x in ln.split()[1:7]]
                     for ln in lines[2:2 + n]])
    return rows[:, :3], rows[:, 3:6], lat


def first_frame(path):
    with open(path) as f:
        lines = [f.readline() for _ in range(LINES_PER_FRAME)]
    return parse_frame(lines)


def last_frame(path):
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        chunk = min(size, 100000)
        f.seek(size - chunk)
        data = f.read().decode(errors="ignore").splitlines()
    lines = data[-LINES_PER_FRAME:]
    return parse_frame(lines)


def line_count(path):
    out = subprocess.check_output(["wc", "-l", str(path)], text=True)
    return int(out.split()[0])


def finalize(tag, state):
    spec = JOBS[(tag, state)]
    out = ROOT / f"results/round7_quartz_15ns/{tag}_val{state}_seed42_15ns"
    if (out / "COMPLETED").exists():
        print("already combined", tag, state)
        return
    if not spec["log3"].exists():
        raise FileNotFoundError(spec["log3"])
    tail = spec["log3"].read_text(errors="ignore").replace("\r", "\n")[-300:]
    if "completed" not in tail:
        print("part3 not complete", tag, state)
        return
    # QC segment boundaries: seg1 last -> seg2 first should be consecutive
    # (not identical); seg2 last and seg3 frame0 must be identical duplicate.
    q1, v1, c = last_frame(spec["seg1"])
    q2, v2, _ = first_frame(spec["seg2"])
    dq12 = minimum_image((q2 - q1).reshape(-1, 3), c).reshape(-1, 3)
    dv12 = v2 - v1
    q2l, v2l, _ = last_frame(spec["seg2"])
    q30, v30, _ = first_frame(spec["seg3"])
    dq23 = minimum_image((q30 - q2l).reshape(-1, 3), c).reshape(-1, 3)
    dv23 = v30 - v2l
    qc = {
        "seg1_to_seg2_consecutive_pos_step_MIC_max_A":
            float(np.abs(dq12).max()),
        "seg1_to_seg2_velocity_step_max_A_fs":
            float(np.abs(dv12).max()),
        "seg2_to_seg3_duplicate_pos_max_A": float(np.abs(dq23).max()),
        "seg2_to_seg3_duplicate_vel_max_A_fs": float(np.abs(dv23).max()),
    }
    assert qc["seg2_to_seg3_duplicate_pos_max_A"] < 1e-6, qc
    assert qc["seg2_to_seg3_duplicate_vel_max_A_fs"] < 1e-6, qc
    # Line counts: seg1 250001 frames; seg2 125000 frames; seg3 125001 frames
    n1, n2, n3 = (line_count(spec["seg1"]), line_count(spec["seg2"]),
                  line_count(spec["seg3"]))
    assert n1 == 250001 * LINES_PER_FRAME, n1
    assert n2 == 125000 * LINES_PER_FRAME, n2
    assert n3 == 125001 * LINES_PER_FRAME, n3
    target = out / "trajectory.extxyz"
    tmp = out / "trajectory.extxyz.tmp"
    with open(tmp, "wb") as fout:
        for src, skip_first in ((spec["seg1"], False), (spec["seg2"], False),
                                (spec["seg3"], True)):
            cmd = ["cat", str(src)] if not skip_first else [
                "tail", "-n", f"+{LINES_PER_FRAME + 1}", str(src)]
            subprocess.run(cmd, stdout=fout, check=True)
    total_lines = line_count(tmp)
    assert total_lines == EXPECTED_LINES, total_lines
    tmp.replace(target)
    for src, dst in ((spec["diag3"], out / "diagnostics_part3.csv"),
                     (spec["proto3"], out / "trajectory_part3.protocol.json")):
        if src.exists():
            shutil.copy2(src, dst)
    metadata = {
        "tag": tag, "state": int(state), "timestep_fs": 30.0,
        "frames_total": TOTAL_FRAMES,
        "steps_total": 500000, "duration_ps": 15000.0,
        "segments": {
            "seg1": {"path": str(spec["seg1"]), "global_steps": "0..250000",
                     "frames": 250001,
                     "protocol": str(spec["part1_dir"] / "trajectory.protocol.json"),
                     "rng_end": "rng_250k.pt (end of seg1)"},
            "seg2": {"path": str(spec["seg2"]),
                     "global_steps": "250001..375000", "frames": 125000,
                     "protocol": str(out / "trajectory_part2.protocol.json")},
            "seg3": {"path": str(spec["seg3"]),
                     "global_steps": "375001..500000 (frame0 duplicate skipped)",
                     "frames": 125000,
                     "protocol": str(out / "trajectory_part3.protocol.json")},
        },
        "checkpoints_and_rng": {
            "state_250k": str(out / "state_250k_start.extxyz"),
            "rng_250k": str(out / "rng_250k_start.pt"),
            "state_375k": str(out / "state_375k.extxyz"),
            "rng_375k": str(out / "rng_375k.pt"),
            "note": "same frozen checkpoint, protocol, timestep, thermostat "
                    "seed; device cpu for seg3, weights unchanged",
        },
        "qc_duplicate_boundaries": qc,
        "line_counts": {"seg1": n1, "seg2": n2, "seg3": n3,
                        "combined": total_lines,
                        "expected": EXPECTED_LINES},
    }
    (out / "continuation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "COMPLETED").write_text("combined and QC checked\n")
    print("combined", tag, state, metadata["line_counts"], qc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--tag", default=None)
    p.add_argument("--state", type=int, default=None)
    args = p.parse_args()
    if args.all:
        for tag, state in JOBS:
            finalize(tag, state)
    elif args.tag:
        finalize(args.tag, args.state)


if __name__ == "__main__":
    main()
