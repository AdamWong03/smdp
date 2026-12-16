"""QC for independent Water B/C VAL0/VAL600 two-segment 2.5 ns runs.

Checks actual frame/line counts, duplicate boundary between part1 and part2,
state_250k/state_500k consistency, protocol initial conditions and checkpoint.
"""

import itertools
import json
import re
import subprocess
import tempfile
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results/round9_water_ind_2p5ns"
LINES_PER_FRAME = 194  # 192 atoms + 2 header lines
FILES = ("B_val0", "B_val600", "C_val0", "C_val600")


def read_block(lines):
    with tempfile.NamedTemporaryFile("w", suffix=".extxyz", delete=False) as tf:
        tf.write("\n".join(x.rstrip("\n") for x in lines) + "\n")
        name = tf.name
    atoms = ase.io.read(name, index=0, format="extxyz")
    Path(name).unlink()
    return atoms


def first_frame(path):
    with open(path) as f:
        lines = [next(f) for _ in range(LINES_PER_FRAME)]
    return read_block(lines)


def last_frame(path):
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        chunk = min(size, 200000)
        f.seek(size - chunk)
        data = f.read().decode(errors="ignore").splitlines()
    return read_block(data[-LINES_PER_FRAME:])


def diff(a, b):
    dq = float(np.max(np.abs(a.positions - b.positions)))
    dv = float(np.max(np.abs(a.arrays["velocities"] -
                              b.arrays["velocities"])))
    return {"max_dpos_A": dq, "max_dvel_A_fs": dv}


def line_count(path):
    out = subprocess.check_output(["wc", "-l", str(path)], text=True)
    return int(out.split()[0])


def main():
    out = {}
    for tag in FILES:
        d = BASE / f"{tag}_seed42_2p5ns"
        p1, p2 = d / "trajectory_part1.extxyz", d / "trajectory_part2.extxyz"
        proto1 = json.load(open(d / "trajectory_part1.protocol.json"))
        proto2 = json.load(open(d / "trajectory_part2.protocol.json"))
        s250 = ase.io.read(str(d / "state_250k.extxyz"), index=0, format="extxyz")
        s500 = ase.io.read(str(d / "state_500k.extxyz"), index=0, format="extxyz")
        p1_first, p1_last = first_frame(p1), last_frame(p1)
        p2_first, p2_last = first_frame(p2), last_frame(p2)
        n1, n2 = line_count(p1), line_count(p2)
        rec = {
            "part1_frames": n1 // LINES_PER_FRAME,
            "part2_frames": n2 // LINES_PER_FRAME,
            "part1_lines": n1, "part2_lines": n2,
            "expected_lines_per_part": 250001 * LINES_PER_FRAME,
            "combined_frames_after_duplicate_skip": (n1 // LINES_PER_FRAME) +
                                                     (n2 // LINES_PER_FRAME) - 1,
            "part1_last_vs_part2_first": diff(p1_last, p2_first),
            "state250k_vs_part1_last": diff(s250, p1_last),
            "state500k_vs_part2_last": diff(s500, p2_last),
            "part1_initial_frame": proto1["initial_frame"],
            "part1_initial_file": proto1["initial_file"],
            "part1_checkpoint": proto1["checkpoint"],
            "part1_steps": proto1["steps"], "part1_timestep_fs": proto1["timestep_fs"],
            "part1_tdamp_fs": proto1["tdamp_fs"],
            "part1_extra_dof": proto1["extra_dof"], "part1_seed": proto1["seed"],
            "part1_init_velocities": proto1.get("init_velocities"),
            "part2_initial_file": proto2["initial_file"],
            "part2_checkpoint": proto2["checkpoint"],
            "part2_steps": proto2["steps"], "part2_timestep_fs": proto2["timestep_fs"],
            "part2_seed": proto2["seed"],
            "part2_zero_momentum": proto2.get("zero_momentum"),
            "nominal_duration_ps": (proto1["steps"] + proto2["steps"]) *
                                    proto1["timestep_fs"] / 1000.0,
        }
        assert rec["part1_frames"] == 250001, (tag, rec)
        assert rec["part2_frames"] == 250001, (tag, rec)
        assert rec["part1_last_vs_part2_first"]["max_dpos_A"] < 1e-6, (tag, rec)
        assert rec["part1_last_vs_part2_first"]["max_dvel_A_fs"] < 1e-6, (tag, rec)
        assert rec["state250k_vs_part1_last"]["max_dpos_A"] < 1e-6, (tag, rec)
        assert rec["state500k_vs_part2_last"]["max_dpos_A"] < 1e-6, (tag, rec)
        out[tag] = rec
        print(tag, rec["part1_frames"], rec["part2_frames"],
              rec["part1_last_vs_part2_first"], flush=True)
    (ROOT / "ROUND9_WATER_IND_BOUNDARIES.json").write_text(
        json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
