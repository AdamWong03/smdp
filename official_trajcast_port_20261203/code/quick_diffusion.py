"""Fast corrected-3D MSD screen for protocol A/B and matched controls."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_v2 import block_diffusion, fit_diffusion, molecule_com, msd_3d, unwrap_trajectory  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--thermalization-frames", type=int, default=2000)
    p.add_argument("--dt-fs", type=float, default=5.0)
    p.add_argument("--fit-intervals", default="1-10,2-8,10-80,20-80")
    p.add_argument("--block-ps", type=float, default=5.0)
    p.add_argument("--block-fit", default="1-4")
    args = p.parse_args()

    q = []
    for atoms in ase.io.iread(str(args.trajectory), index=":", format="extxyz"):
        q.append(np.asarray(atoms.positions, dtype=np.float64))
    q = np.asarray(q)
    z = np.asarray(atoms.get_atomic_numbers())
    cell = np.asarray(atoms.cell, dtype=np.float64)
    masses = np.where(z == 1, 1.008, 15.999)
    mol = np.repeat(np.arange(len(z) // 3), 3)
    start = min(args.thermalization_frames, len(q) - 2)
    intervals = []
    for item in args.fit_intervals.split(","):
        a, b = item.split("-")
        intervals.append((float(a), float(b)))
    block_fit = tuple(float(x) for x in args.block_fit.split("-"))

    o = z == 8
    oxygen = unwrap_trajectory(q[:, o, :], cell)
    com = unwrap_trajectory(molecule_com(q, masses, mol, cell), cell)
    out = {"trajectory": str(args.trajectory),
           "thermalization_frames": int(start),
           "production_ps": float((len(q) - start - 1) * args.dt_fs / 1000.0)}
    for name, x in [("oxygen_msd", oxygen), ("com_msd", com)]:
        msd = msd_3d(x[start:])
        out[name] = {
            "fits": fit_diffusion(msd, args.dt_fs, intervals),
            "blocks": block_diffusion(x[start:], cell, args.dt_fs,
                                       args.block_ps, *block_fit),
        }
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["oxygen_msd"]["fits"], indent=2))


if __name__ == "__main__":
    main()
