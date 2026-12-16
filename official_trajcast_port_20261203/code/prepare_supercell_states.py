"""Prepare supercell initial states and single-step reference pairs from dumps."""

import json
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from analyze_reference_md import read_dump_stream  # noqa: E402

SG = ROOT / "size_generalization"
TYPE_TO_Z = {
    "water": {1: 8, 2: 1},
    "quartz": {1: 14, 2: 8},
}
HORIZON = {"water": 5.0, "quartz": 30.0}
VEL_SCALE = {"water": 1.0, "quartz": 1.0e-3}


def wrap_positions(pos, cell):
    frac = pos @ np.linalg.inv(cell)
    frac = frac - np.floor(frac)
    return frac @ cell


def frame_to_atoms(frame, system, vscale=None):
    z = np.array([TYPE_TO_Z[system][int(t)] for t in frame["type"]])
    q = wrap_positions(frame["pos_unwrapped"], frame["cell"])
    v = frame["vel"] * (VEL_SCALE[system] if vscale is None else vscale)
    atoms = ase.Atoms(numbers=z, positions=q, cell=frame["cell"], pbc=True)
    atoms.new_array("velocities", v)
    atoms.info["timestep"] = HORIZON[system]
    return atoms


def prepare(system, short_name):
    dump = SG / short_name
    frames = list(read_dump_stream(dump))
    print(system, "short frames", len(frames), "atoms", len(frames[0]["type"]))
    initial = frame_to_atoms(frames[0], system)
    ase.io.write(str(SG / f"{system}_super_initial.extxyz"), initial,
                 format="extxyz")
    # Single-step target pairs (t -> t+1); LAMMPS short dumps are spaced by
    # exactly one model horizon (Water 5 fs, Quartz 30 fs).
    pairs = []
    for a, b in zip(frames[:-1], frames[1:]):
        at = frame_to_atoms(a, system)
        q0 = a["pos_unwrapped"]
        q1 = b["pos_unwrapped"]
        v0 = a["vel"] * VEL_SCALE[system]
        v1 = b["vel"] * VEL_SCALE[system]
        # TrajCast target semantics (verified from official cache/audit):
        # displacements = q(t+h)-q(t); update_velocities = absolute v(t+h),
        # NOT the velocity increment v(t+h)-v(t).
        at.arrays["displacements"] = q1 - q0
        at.arrays["update_velocities"] = v1
        pairs.append(at)
    ase.io.write(str(SG / f"{system}_super_pairs.extxyz"), pairs,
                 format="extxyz")
    print("wrote", len(pairs), "pairs for", system)


def main():
    prepare("water", "traj.super.water.short.dump")
    prepare("quartz", "traj.super.quartz.short.dump")
    meta = {
        "water": {"atoms": 1536, "supercell": [2, 2, 2],
                  "equilibration_ps": 20.0, "short_dump_fs": 5.0,
                  "horizon_fs": 5.0, "reference_potential":
                  "flexible SPC candidate (corrected units)"},
        "quartz": {"atoms": 1296, "supercell": [2, 2, 2],
                   "equilibration_ps": 20.0, "short_dump_fs": 30.0,
                   "horizon_fs": 30.0, "reference_potential":
                   "candidate BKS buck/coul/long + PPPM (not exact truncation)"},
    }
    (SG / "supercell_states_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
