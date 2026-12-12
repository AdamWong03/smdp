"""Time-resolved diagnostics for the Water VAL600 late transition.

Reads a trajectory at a fixed stride and reports molecular geometry, kinetic
partition, COM momentum, local density and RDF by time window.  Potential
energy is not stored by the Forecast output; the report states this explicitly
and uses kinetic/thermostat observables only.
"""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from physics.metrics import rdf  # noqa: E402
from physics.water_motion import minimum_image, molecular_geometry, motion_partition  # noqa: E402
from physics.units import KB_EV_PER_K, KINETIC_TO_EV  # noqa: E402
from analyze_rollout_v2 import rdf_block, rdf_rmse  # noqa: E402

MOL = np.repeat(np.arange(64), 3)


def window_stats(values, mask):
    x = np.asarray(values)[mask]
    if x.size == 0:
        return None
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "p01": float(np.percentile(x, 1)),
        "p99": float(np.percentile(x, 99)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=20)
    p.add_argument("--dt-fs", type=float, default=5.0)
    p.add_argument("--extra-dof", type=int, default=6)
    p.add_argument("--windows", default="0-1000,1000-1500,1500-1700,1700-1900,1900-2200,2200-2500")
    args = p.parse_args()

    q, v = [], []
    z = None
    cell = None
    for i, atoms in enumerate(ase.io.iread(str(args.trajectory), index=f"::{args.stride}",
                                           format="extxyz")):
        if z is None:
            z = atoms.get_atomic_numbers()
            cell = np.asarray(atoms.cell)
        q.append(atoms.positions.copy())
        v.append(atoms.arrays["velocities"].copy())
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    t_ps = np.arange(len(q)) * args.stride * args.dt_fs / 1000.0
    masses = np.where(z == 1, 1.008, 15.999)

    motion = motion_partition(q, v, cell, z, masses, MOL)
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    temperature = 2 * ke / ((3 * len(z) - args.extra_dof) * KB_EV_PER_K)

    # Molecular COM and total linear momentum.
    mol_mass = np.array([masses[MOL == m].sum() for m in range(64)])
    com = np.stack([
        np.sum(q[:, MOL == m, :] * masses[MOL == m][None, :, None], axis=1) / mol_mass[m]
        for m in range(64)
    ], axis=1)
    com_v = np.stack([
        np.sum(v[:, MOL == m, :] * masses[MOL == m][None, :, None], axis=1) / mol_mass[m]
        for m in range(64)
    ], axis=1)
    com_speed = np.linalg.norm(com_v, axis=-1)
    total_p = np.sum(com_v * mol_mass[None, :, None], axis=1)
    total_mass = mol_mass.sum()
    com_velocity = total_p / total_mass

    o = z == 8
    q_o = q[:, o, :]
    min_oo = np.empty(len(q))
    density = np.empty(len(q))
    chunk = 512
    for start in range(0, len(q), chunk):
        stop = min(start + chunk, len(q))
        block = q_o[start:stop]
        d = block[:, :, None, :] - block[:, None, :, :]
        inv = np.linalg.inv(cell)
        frac = d @ inv
        frac -= np.rint(frac)
        d = frac @ cell
        dist = np.linalg.norm(d, axis=-1)
        # Diagonal is zero for each frame; mask it per frame.
        eye = np.eye(dist.shape[1], dtype=bool)[None, :, :]
        dist = np.where(eye, np.inf, dist)
        min_oo[start:stop] = dist.min(axis=(1, 2))
        density[start:stop] = ((dist > 0.1) & (dist < 3.5)).sum(axis=(1, 2)) / (2.0 * dist.shape[1])

    bonds = motion["bond_lengths_A"]
    angles = motion["angles_deg"]
    bond_max = bonds.max(axis=(1, 2))
    angle_max = angles.max(axis=1)
    bond_min = bonds.min(axis=(1, 2))
    angle_min = angles.min(axis=1)
    abnormal_mol = (
        (bonds < 0.75).any(axis=(1, 2)) | (bonds > 1.25).any(axis=(1, 2))
        | (angles < 90).any(axis=1) | (angles > 140).any(axis=1)
    )
    atom_speed = np.linalg.norm(v, axis=-1)

    # Reference RDF from official test snapshots.
    rq = []
    for atoms in ase.io.iread(str(args.reference), index=":", format="extxyz"):
        rq.append(atoms.positions.copy())
    rq = np.asarray(rq)
    rz = np.asarray(atoms.get_atomic_numbers())
    rc = np.asarray(atoms.cell)
    ref_rdf = rdf_block(rq, rc, rz, 6.2, 155, 5)

    windows = []
    for spec in args.windows.split(","):
        a, b = (float(x) for x in spec.split("-"))
        mask = (t_ps >= a) & (t_ps < b)
        if not mask.any():
            continue
        win = {"start_ps": a, "stop_ps": b, "n_frames": int(mask.sum())}
        for key, values in [
            ("temperature_K", temperature),
            ("translation_eV", motion["translation_eV"]),
            ("rotation_eV", motion["rotation_eV"]),
            ("internal_eV", motion["internal_eV"]),
            ("total_KE_eV", motion["total_KE_eV"]),
            ("bond_max_A", bond_max),
            ("bond_min_A", bond_min),
            ("angle_max_deg", angle_max),
            ("angle_min_deg", angle_min),
            ("min_OO_A", min_oo),
            ("O_density_3p5", density),
            ("max_atom_speed_A_per_fs", atom_speed.max(axis=1)),
            ("com_speed_A_per_fs", com_speed),
            ("total_momentum_amu_A_per_fs", np.linalg.norm(total_p, axis=1)),
        ]:
            win[key] = window_stats(values, mask)
        win["abnormal_molecule_fraction"] = float(abnormal_mol[mask].mean())
        win["rdf_rmse"] = rdf_rmse(
            rdf_block(q[mask], cell, z, 6.2, 155, 1), ref_rdf)
        windows.append(win)

    series = {
        "time_ps": t_ps.tolist(),
        "temperature_K": temperature.tolist(),
        "translation_eV": motion["translation_eV"].tolist(),
        "rotation_eV": motion["rotation_eV"].tolist(),
        "internal_eV": motion["internal_eV"].tolist(),
        "bond_max_A": bond_max.tolist(),
        "angle_max_deg": angle_max.tolist(),
        "min_OO_A": min_oo.tolist(),
        "O_density_3p5": density.tolist(),
        "max_atom_speed_A_per_fs": atom_speed.max(axis=1).tolist(),
        "com_speed_A_per_fs": com_speed.tolist(),
        "total_momentum_amu_A_per_fs": np.linalg.norm(total_p, axis=1).tolist(),
        "abnormal_fraction": abnormal_mol.astype(float).tolist(),
    }
    result = {
        "trajectory": str(args.trajectory),
        "stride": args.stride,
        "dt_fs": args.dt_fs,
        "frames": int(len(q)),
        "duration_ps": float(t_ps[-1] if len(t_ps) else 0.0),
        "window_summary": windows,
        "series": series,
        "notes": {
            "potential_energy": "not stored by the Forecast extxyz output",
            "total_energy": "not available without a potential-energy head",
            "thermostat_exchange": "not logged in this legacy trajectory",
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({w["start_ps"]: {
        "T": round(w["temperature_K"]["mean"], 2),
        "bond_max": round(w["bond_max_A"]["max"], 3),
        "angle_max": round(w["angle_max_deg"]["max"], 1),
        "min_OO": round(w["min_OO_A"]["min"], 3),
        "abnormal": round(w["abnormal_molecule_fraction"], 4),
        "RDF_OO": round(w["rdf_rmse"]["O-O"], 4),
    } for w in windows}, indent=2))


if __name__ == "__main__":
    main()
