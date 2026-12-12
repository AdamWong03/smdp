"""Reference MD diagnostics for comparison with the DSRT Water transition."""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from physics.units import KB_EV_PER_K  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402
from analysis_v2 import msd_3d, unwrap_trajectory  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    with h5py.File(args.h5, "r") as h:
        q = h["positions_wrapped_A"][:].astype(np.float64)
        v = h["velocities_A_per_fs"][:].astype(np.float64)
        z = h["atomic_numbers"][:].astype(int)
        masses = h["masses_u"][:].astype(np.float64)
        mol = h["molecule_ids"][:].astype(int) - 1
        cell = h["cell_A"][0].astype(np.float64)
        thermo = {k: h["thermo"][k][:].astype(np.float64)
                  for k in ["temperature_K", "kinetic_energy_eV",
                            "potential_energy_eV", "total_energy_eV"]}
        time_fs = h["time_fs"][:].astype(np.float64)

    # Use a 5 ps production window after equilibration; the file is 50 ps NVE.
    start = int(np.searchsorted(time_fs, 5000.0))
    qp, vp = q[start:], v[start:]
    motion = motion_partition(qp, vp, cell, z, masses, mol)
    bonds = motion["bond_lengths_A"]
    angles = motion["angles_deg"]
    abnormal = ((bonds < 0.75).any(axis=(1, 2)) | (bonds > 1.25).any(axis=(1, 2))
                | (angles < 90).any(axis=1) | (angles > 140).any(axis=1))
    o = z == 8
    o_msd = msd_3d(unwrap_trajectory(qp[:, o, :], cell))
    com = np.stack([
        np.sum(qp[:, mol == m, :] * masses[mol == m][None, :, None], axis=1)
        / masses[mol == m].sum() for m in range(mol.max() + 1)
    ], axis=1)
    com_msd = msd_3d(unwrap_trajectory(com, cell))
    dt_ps = (time_fs[1] - time_fs[0]) / 1000.0
    t = np.arange(len(o_msd)) * dt_ps

    fits = {}
    for name, arr in [("O", o_msd), ("COM", com_msd)]:
        fits[name] = []
        for a, b in [(1, 10), (2, 8), (10, 40)]:
            mask = (t >= a) & (t <= b)
            slope = np.polyfit(t[mask], arr[mask], 1)[0]
            fits[name].append({"start_ps": a, "stop_ps": b,
                               "D_A2_per_ps": float(slope / 6.0)})

    prod = slice(start, None)
    result = {
        "h5": str(args.h5),
        "ensemble": "NVE",
        "frames": int(len(q)),
        "duration_ps": float(time_fs[-1] / 1000.0),
        "production_start_ps": float(time_fs[start] / 1000.0),
        "temperature_K": {
            "mean": float(thermo["temperature_K"][prod].mean()),
            "std": float(thermo["temperature_K"][prod].std()),
        },
        "potential_energy_eV": {
            "mean": float(thermo["potential_energy_eV"][prod].mean()),
            "std": float(thermo["potential_energy_eV"][prod].std()),
            "drift_per_ps": float(np.polyfit(time_fs[prod] / 1000.0,
                                             thermo["potential_energy_eV"][prod], 1)[0]),
        },
        "kinetic_energy_eV": {
            "mean": float(thermo["kinetic_energy_eV"][prod].mean()),
            "std": float(thermo["kinetic_energy_eV"][prod].std()),
        },
        "total_energy_eV": {
            "mean": float(thermo["total_energy_eV"][prod].mean()),
            "std": float(thermo["total_energy_eV"][prod].std()),
            "drift_per_ps": float(np.polyfit(time_fs[prod] / 1000.0,
                                             thermo["total_energy_eV"][prod], 1)[0]),
        },
        "kinetic_partition_eV": {
            key: float(np.mean(motion[key])) for key in
            ["translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"]},
        "bond_length_A": {
            "mean": float(bonds.mean()), "max": float(bonds.max()),
            "p999": float(np.percentile(bonds, 99.9)),
        },
        "angle_deg": {
            "mean": float(angles.mean()), "max": float(angles.max()),
            "p999": float(np.percentile(angles, 99.9)),
        },
        "abnormal_fraction": float(abnormal.mean()),
        "max_atom_speed_A_per_fs": float(np.linalg.norm(vp, axis=-1).max()),
        "msd_fits": fits,
        "msd_at": {
            "O_1ps": float(o_msd[int(round(1 / dt_ps))]),
            "O_10ps": float(o_msd[int(round(10 / dt_ps))]),
            "O_40ps": float(o_msd[int(round(40 / dt_ps))]),
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
