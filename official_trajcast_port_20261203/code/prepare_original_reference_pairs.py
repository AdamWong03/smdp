"""Build original-size candidate-Reference-MD single-step pairs.

Uses the same candidate potentials and the same label contract/pipeline as the
2x2x2 supercell pairs (displacements = q(t+h)-q(t), update_velocities =
absolute v(t+h)).  This separates potential-distribution shift from cell-size
effects in zero-shot single-step comparisons.
"""

import itertools
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"
sys.path.insert(0, str(ROOT / "code"))
from analyze_reference_md import read_dump_stream  # noqa: E402
from analysis_v2 import minimum_image, unwrap_trajectory  # noqa: E402

TYPE_TO_Z = {"water": {1: 8, 2: 1}, "quartz": {1: 14, 2: 8}}


def wrap(pos, cell):
    frac = pos @ np.linalg.inv(cell)
    return (frac - np.floor(frac)) @ cell


def build(system, dump, horizon_fs, vscale, n_pairs=50):
    frames = list(itertools.islice(read_dump_stream(dump), n_pairs + 1))
    cell = frames[0]["cell"]
    pairs = []
    for a, b in zip(frames[:-1], frames[1:]):
        step_diff = b["step"] - a["step"]
        qa = a["pos_unwrapped"] if a["pos_unwrapped"] is not None else a["pos"]
        qb = b["pos_unwrapped"] if b["pos_unwrapped"] is not None else b["pos"]
        va = a["vel"] * vscale
        vb = b["vel"] * vscale
        if a["pos_unwrapped"] is None:
            dq = minimum_image((qb - qa).reshape(-1, 3), cell).reshape(-1, 3)
        else:
            dq = qb - qa
        z = np.array([TYPE_TO_Z[system][int(t)] for t in a["type"]])
        atoms = ase.Atoms(numbers=z, positions=wrap(qa, cell), cell=cell,
                          pbc=True)
        atoms.new_array("velocities", va)
        atoms.new_array("displacements", dq)
        atoms.new_array("update_velocities", vb)
        atoms.info["timestep"] = horizon_fs
        pairs.append((atoms, step_diff))
    out = SG / f"{system}_original_pairs_eval.extxyz"
    ase.io.write(str(out), [p[0] for p in pairs], format="extxyz")
    meta = {
        "system": system, "dump": str(dump), "n_pairs": len(pairs),
        "integration_fs": 0.5 if system == "water" else 1.0,
        "step_diff": sorted(set(p[1] for p in pairs)),
        "horizon_fs": horizon_fs, "units": "A, fs",
        "potential": ("candidate flexible SPC + PPPM (corrected units)"
                      if system == "water" else
                      "candidate BKS buck/coul/long + PPPM"),
        "label_contract": {
            "displacements": "q(t+h)-q(t)",
            "update_velocities": "absolute v(t+h)"},
    }
    print(system, meta)
    return meta


def main():
    meta = {
        "water": build(
            "water", ROOT / "reference_md/traj.water.ref_short",
            5.0, 1.0, n_pairs=50),
        "quartz": build(
            "quartz", SG / "traj.quartz_original_candidate.short.dump",
            30.0, 1.0e-3, n_pairs=50),
    }
    (SG / "original_reference_pairs_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
