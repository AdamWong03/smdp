"""Block-resolved kinetic partition and RDF for a long NVT rollout."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from physics.metrics import rdf  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402

MOL = np.repeat(np.arange(64), 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt-fs", type=float, default=5.0)
    parser.add_argument("--thermalization-frames", type=int, default=4000)
    parser.add_argument("--block-frames", type=int, default=2000)
    parser.add_argument("--rdf-stride", type=int, default=40)
    args = parser.parse_args()

    positions, velocities = [], []
    for atoms in ase.io.iread(str(args.trajectory), index=":", format="extxyz"):
        positions.append(atoms.positions.copy())
        velocities.append(atoms.arrays["velocities"].copy())
    q = np.asarray(positions, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    cell = np.asarray(atoms.cell, dtype=np.float64)
    z = np.asarray(atoms.get_atomic_numbers())
    masses = np.where(z == 1, 1.008, 15.999)

    motion = motion_partition(q, v, cell, z, masses, MOL)
    start = args.thermalization_frames
    result = {"trajectory": str(args.trajectory), "blocks": []}
    for begin in range(start, len(q), args.block_frames):
        end = min(begin + args.block_frames, len(q))
        block = {}
        for key in ["translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"]:
            block[key] = float(np.mean(motion[key][begin:end]))
        block["temperature_K"] = float(np.mean(
            2 * motion["total_KE_eV"][begin:end]
            / ((3 * len(z) - 6) * 8.617333262e-5)))
        block["bond_length_A"] = float(np.mean(motion["bond_lengths_A"][begin:end]))
        block["angle_deg"] = float(np.mean(motion["angles_deg"][begin:end]))
        block["start_ps"] = float(begin * args.dt_fs / 1000)
        block["stop_ps"] = float(end * args.dt_fs / 1000)
        rdf_block = {}
        for first, second, name in [(8, 8, "O-O"), (8, 1, "O-H"), (1, 1, "H-H")]:
            r, g = rdf(q[begin:end:args.rdf_stride], cell, z == first, z == second,
                       r_max=8.0, bins=200)
            rdf_block[name] = {"r_A": r.tolist(), "g": g.tolist()}
        block["rdf"] = rdf_block
        result["blocks"].append(block)

    # Reference ensemble RDF for block-wise RMSE.
    rq = []
    for atoms in ase.io.iread(str(args.reference), index=":", format="extxyz"):
        rq.append(atoms.positions.copy())
    rq = np.asarray(rq)
    rz = np.asarray(atoms.get_atomic_numbers())
    rc = np.asarray(atoms.cell)
    ref_rdf = {}
    for first, second, name in [(8, 8, "O-O"), (8, 1, "O-H"), (1, 1, "H-H")]:
        r, g = rdf(rq, rc, rz == first, rz == second, r_max=8.0, bins=200)
        ref_rdf[name] = {"r_A": r.tolist(), "g": g.tolist()}
    for block in result["blocks"]:
        block["rdf_rmse"] = {}
        for pair in ["O-O", "O-H", "H-H"]:
            r = np.asarray(block["rdf"][pair]["r_A"])
            g = np.asarray(block["rdf"][pair]["g"])
            rr = np.asarray(ref_rdf[pair]["r_A"])
            rg = np.asarray(ref_rdf[pair]["g"])
            mask = (r > 1.2) & (r < 8.0)
            block["rdf_rmse"][pair] = float(
                np.sqrt(np.mean((g[mask] - np.interp(r, rr, rg)[mask]) ** 2)))
    result["reference_rdf"] = ref_rdf
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps([{kk: v[kk] for kk in
                            ["start_ps", "stop_ps", "temperature_K",
                             "translation_eV", "rotation_eV", "internal_eV",
                             "rdf_rmse"]}
                           for v in result["blocks"]], indent=2))


if __name__ == "__main__":
    main()
