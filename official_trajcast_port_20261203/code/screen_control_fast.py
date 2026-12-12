"""Fast screening metrics for Water stability-control branches."""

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
from analysis_v2 import unwrap_trajectory, msd_3d  # noqa: E402

MOL = np.repeat(np.arange(64), 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=20)
    p.add_argument("--dt-fs", type=float, default=5.0)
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
    dt = args.stride * args.dt_fs
    t = np.arange(len(q)) * dt / 1000.0
    masses = np.where(z == 1, 1.008, 15.999)
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    T = 2 * ke / ((3 * len(z) - 6) * KB_EV_PER_K)
    motion = motion_partition(q, v, cell, z, masses, MOL)
    o = z == 8
    msd = msd_3d(unwrap_trajectory(q[:, o, :], cell))
    com_v = np.stack([
        np.sum(v[:, MOL == m, :] * masses[MOL == m][None, :, None], axis=1)
        / masses[MOL == m].sum() for m in range(64)
    ], axis=1)
    p_tot = np.sum(com_v * np.array([masses[MOL == m].sum() for m in range(64)])[None, :, None],
                   axis=1)
    bonds = motion["bond_lengths_A"]
    angles = motion["angles_deg"]
    abnormal = ((bonds < 0.75).any(axis=(1, 2)) | (bonds > 1.25).any(axis=(1, 2))
                | (angles < 90).any(axis=1) | (angles > 140).any(axis=1))
    result = {
        "trajectory": str(args.trajectory),
        "frames": int(len(q)),
        "dt_ps": dt / 1000.0,
        "duration_ps": float(t[-1] if len(t) else 0.0),
        "temperature_K": {"mean": float(T.mean()), "std": float(T.std()),
                          "min": float(T.min()), "max": float(T.max())},
        "kinetic_partition_eV": {
            key: float(np.mean(motion[key])) for key in
            ["translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"]},
        "bond_max_A": float(bonds.max()),
        "bond_p999_A": float(np.percentile(bonds, 99.9)),
        "angle_max_deg": float(angles.max()),
        "abnormal_fraction": float(abnormal.mean()),
        "max_atom_speed_A_per_fs": float(np.linalg.norm(v, axis=-1).max()),
        "total_momentum_norm": float(np.linalg.norm(p_tot, axis=1).max()),
        "com_speed_max_A_per_fs": float(np.linalg.norm(com_v, axis=-1).max()),
        "t_ps": t.tolist(),
        "temperature_series_K": T.tolist(),
        "bond_max_series_A": bonds.max(axis=(1, 2)).tolist(),
        "angle_max_series_deg": angles.max(axis=1).tolist(),
        "abnormal_series": abnormal.astype(float).tolist(),
        "msd_O_A2": msd.tolist(),
    }
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["duration_ps", "temperature_K", "kinetic_partition_eV",
                       "bond_max_A", "angle_max_deg", "abnormal_fraction"]}, indent=2))


if __name__ == "__main__":
    main()
