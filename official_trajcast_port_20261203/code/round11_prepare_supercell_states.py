"""Round-11 P1-A: extract two additional equilibrated Water supercell states.

Selects frames from the existing 500 ps 1536-atom Reference MD long dump at
100 ps and 400 ps (0.1 ps spacing), distinct from the existing frame-0 short
equilibration state and the 250 ps frame used in Round-10. Writes extxyz
states with provenance JSON/hashes; no simulation is performed here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
sys.path.insert(0, str(ROOT))
from analyze_reference_md import read_dump_stream  # noqa: E402
from prepare_supercell_states import frame_to_atoms  # noqa: E402

DUMP = EXP / "size_generalization/traj.super.water.long.dump"
OUTDIR = EXP / "size_generalization"
KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    targets = {100.0: "water_super_initial_frame100ps.extxyz",
               400.0: "water_super_initial_frame400ps.extxyz"}
    found = {}
    # long dump step spacing is 200 * 0.5 fs = 100 fs = 0.1 ps
    target_indices = {int(round(t / 0.1)): (t, name)
                      for t, name in targets.items()}
    for idx, frame in enumerate(read_dump_stream(DUMP)):
        if idx in target_indices:
            t_ps, name = target_indices[idx]
            atoms = frame_to_atoms(frame, "water")
            path = OUTDIR / name
            ase.io.write(str(path), atoms, format="extxyz")
            z = atoms.get_atomic_numbers()
            masses = np.where(z == 1, 1.008, 15.999)
            vel = atoms.arrays["velocities"]
            ke = 0.5 * KINETIC_TO_EV * np.sum(masses[:, None] * vel ** 2)
            T = 2 * ke / ((3 * len(z) - 3) * KB)
            found[str(t_ps)] = {
                "source_dump": str(DUMP), "frame_index": int(idx),
                "lammps_step": int(frame["step"]), "time_ps": float(t_ps),
                "output": str(path), "sha256": sha(path),
                "temperature_K_3Nminus3": float(T),
                "n_atoms": int(len(atoms)),
            }
            print(t_ps, path, "T", T, flush=True)
            if len(found) == len(target_indices):
                break
    out = EXP / "results/round11/supercell/additional_initial_states.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
