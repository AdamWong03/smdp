"""Audit official TrajCast Water 5 fs vs the project's self-generated SPC/Fw Water.

Read-only.  Official extxyz snapshots are independent; self-generated HDF5 is a
contiguous 0.5 fs NVE trajectory, sampled every 10 steps (5 fs) for labels.
"""

import json
import sys
from pathlib import Path

import ase.io
import h5py
import numpy as np

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from physics.units import KB_EV_PER_K, KINETIC_TO_EV  # noqa: E402
from physics.water_motion import molecular_geometry, motion_partition  # noqa: E402

OFFICIAL = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset")
SELF = Path("/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1/water/raw_nve")


def temperature(v, masses, removed=6):
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    return 2 * ke / ((3 * len(masses) - removed) * KB_EV_PER_K)


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "mean": float(x.mean()), "std": float(x.std()),
        "min": float(x.min()), "max": float(x.max()),
        "p05": float(np.percentile(x, 5)), "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
    }


def official_stats(path, limit=None):
    q, v, d, cells = [], [], [], []
    for i, atoms in enumerate(ase.io.iread(str(path), index=":", format="extxyz")):
        q.append(atoms.positions.copy())
        v.append(atoms.arrays["velocities"].copy())
        d.append(atoms.arrays["displacements"].copy())
        cells.append(np.asarray(atoms.cell))
        if limit and i + 1 >= limit:
            break
    q, v, d = np.asarray(q), np.asarray(v), np.asarray(d)
    z = np.asarray(atoms.get_atomic_numbers())
    masses = np.where(z == 1, 1.008, 15.999)
    mol = np.repeat(np.arange(64), 3)
    motion = motion_partition(q[:200], v[:200], cells[0], z, masses, mol)
    return dict(
        n_frames=int(len(q)), cell=float(cells[0][0, 0]),
        temperature_K=stats(temperature(v, masses)),
        velocity_component_std={"H": stats(v[:, z == 1]), "O": stats(v[:, z == 8])},
        displacement_magnitude_A=stats(np.linalg.norm(d, axis=-1).reshape(-1)),
        displacement_component_std_A={"H": stats(d[:, z == 1]), "O": stats(d[:, z == 8])},
        geometry={"OH_bond_A": stats(motion["bond_lengths_A"]),
                  "HOH_angle_deg": stats(motion["angles_deg"])},
        kinetic_partition_eV={k: stats(x) for k, x in motion.items()
                              if k.endswith("_eV")},
        molecule_ids="inferred as repeating O,H,H (64 molecules)",
    )


def self_stats(path, stride=10, frames=1000):
    with h5py.File(path, "r") as f:
        q = f["positions_unwrapped_A"][::stride][:frames].astype(np.float64)
        v = f["velocities_A_per_fs"][::stride][:frames].astype(np.float64)
        cell = f["cell_A"][0].astype(np.float64)
        z = f["atomic_numbers"][:].astype(int)
        masses = f["masses_u"][:].astype(np.float64)
        mol = f["molecule_ids"][:].astype(int)
        dt = float(f["time_fs"][1] - f["time_fs"][0])
    d = q[1:] - q[:-1]
    motion = motion_partition(q[:200], v[:200], cell, z, masses, mol)
    return dict(
        n_frames=int(len(q)), dt_fs=float(dt * stride), cell=float(cell[0, 0]),
        temperature_K=stats(temperature(v, masses)),
        velocity_component_std={"H": stats(v[:, z == 1]), "O": stats(v[:, z == 8])},
        displacement_magnitude_A=stats(np.linalg.norm(d, axis=-1).reshape(-1)),
        displacement_component_std_A={"H": stats(d[:, z == 1]), "O": stats(d[:, z == 8])},
        geometry={"OH_bond_A": stats(motion["bond_lengths_A"]),
                  "HOH_angle_deg": stats(motion["angles_deg"])},
        kinetic_partition_eV={k: stats(x) for k, x in motion.items()
                              if k.endswith("_eV")},
        molecule_ids="HDF5 molecule_ids",
    )


def main():
    out = {
        "official_train": official_stats(OFFICIAL / "water/train.extxyz", limit=1000),
        "official_val": official_stats(OFFICIAL / "water/val.extxyz", limit=1000),
        "official_test": official_stats(OFFICIAL / "water_test.extxyz"),
        "self_test_SPC_Fw_277K": self_stats(SELF / "test_05/trajectory.h5"),
        "self_train_SPC_Fw_277K": self_stats(SELF / "train_01/trajectory.h5"),
    }
    path = Path("/data2/wyd/research/foundation_mlip_adaptation/experiments/"
                "official_trajcast_port_20261203/results/data_provenance_audit.json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: {kk: v[kk] for kk in
                          ["n_frames", "temperature_K", "displacement_magnitude_A",
                           "kinetic_partition_eV"]}
                      for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
