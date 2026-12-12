"""Lightweight screen for short Water stability-control branches."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from physics.units import KB_EV_PER_K, KINETIC_TO_EV  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402
from analysis_v2 import unwrap_trajectory, msd_3d, block_diffusion, fit_diffusion  # noqa: E402
from analyze_rollout_v2 import rdf_block, rdf_rmse  # noqa: E402

MOL = np.repeat(np.arange(64), 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--dt-fs", type=float, default=5.0)
    p.add_argument("--extra-dof", type=int, default=6)
    args = p.parse_args()

    q, v = [], []
    z = None
    cell = None
    for atoms in ase.io.iread(str(args.trajectory), index=f"::{args.stride}",
                              format="extxyz"):
        if z is None:
            z = atoms.get_atomic_numbers()
            cell = np.asarray(atoms.cell)
        q.append(atoms.positions.copy())
        v.append(atoms.arrays["velocities"].copy())
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    t = np.arange(len(q)) * args.stride * args.dt_fs / 1000.0
    masses = np.where(z == 1, 1.008, 15.999)
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    T = 2 * ke / ((3 * len(z) - args.extra_dof) * KB_EV_PER_K)
    motion = motion_partition(q, v, cell, z, masses, MOL)

    o = z == 8
    msd = msd_3d(unwrap_trajectory(q[:, o, :], cell))
    fits = fit_diffusion(msd, args.stride * args.dt_fs,
                         [(10, min(400, t[-1])), (50, min(400, t[-1]))])
    blocks = block_diffusion(q[:, o, :], cell, args.stride * args.dt_fs,
                             50.0, 10.0, 40.0)

    ref_q = []
    for atoms in ase.io.iread(str(args.reference), index=":", format="extxyz"):
        ref_q.append(atoms.positions.copy())
    ref_q = np.asarray(ref_q)
    ref_rdf = rdf_block(ref_q, np.asarray(atoms.cell), np.asarray(atoms.get_atomic_numbers()),
                        6.2, 155, 5)
    rdf = rdf_block(q, cell, z, 6.2, 155, 5)

    com_v = np.stack([
        np.sum(v[:, MOL == m, :] * masses[MOL == m][None, :, None], axis=1)
        / masses[MOL == m].sum() for m in range(64)
    ], axis=1)
    com_speed = np.linalg.norm(com_v, axis=-1)

    result = {
        "trajectory": str(args.trajectory),
        "frames": int(len(q)),
        "duration_ps": float(t[-1] if len(t) else 0),
        "temperature_K": {"mean": float(T.mean()), "std": float(T.std()),
                          "min": float(T.min()), "max": float(T.max())},
        "kinetic_partition_eV": {
            key: float(np.mean(motion[key])) for key in
            ["translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"]},
        "bond_max_A": float(motion["bond_lengths_A"].max()),
        "angle_max_deg": float(motion["angles_deg"].max()),
        "com_speed_A_per_fs": {"mean": float(com_speed.mean()),
                               "max": float(com_speed.max())},
        "rdf_rmse": rdf_rmse(rdf, ref_rdf),
        "msd_fits": fits,
        "block_D": blocks,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["duration_ps", "temperature_K", "kinetic_partition_eV",
                       "rdf_rmse", "block_D"]}, indent=2))


if __name__ == "__main__":
    main()
