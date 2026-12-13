"""Corrected long-time physical analysis for water rollouts.

Usage example (0.5 ns, 20 ps thermalization):
  python analyze_rollout_v2.py --trajectory ... --reference ... --output ...
"""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from analysis_v2 import (  # noqa: E402
    block_diffusion, fit_diffusion, minimum_image, molecule_com, msd_3d,
    unwrap_trajectory,
)
from physics.metrics import reference_vdos, rdf, velocity_autocorrelation_fft  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427


def infer_molecules(z):
    z = np.asarray(z)
    if len(z) % 3:
        raise ValueError("expected water triplets")
    triplets = z.reshape(-1, 3)
    if not np.all(triplets[:, 0] == 8) or not np.all(triplets[:, 1:] == 1):
        raise ValueError("expected O,H,H atom order")
    return np.repeat(np.arange(len(triplets)), 3)


def read_trajectory(paths, max_frames=0):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    q, v = [], []
    index = f":{max_frames}" if max_frames else ":"
    for file_index, path in enumerate(paths):
        for i, atoms in enumerate(ase.io.iread(str(path), index=index, format="extxyz")):
            if file_index > 0 and i == 0:
                continue  # duplicated restart boundary frame
            q.append(atoms.positions.astype(np.float64))
            v.append(atoms.arrays["velocities"].astype(np.float64))
            if max_frames and len(q) >= max_frames:
                break
        if max_frames and len(q) >= max_frames:
            break
    return (np.asarray(q), np.asarray(v), np.asarray(atoms.cell, dtype=np.float64),
            np.asarray(atoms.get_atomic_numbers()))


def rdf_block(q, cell, z, rmax, bins, stride):
    out = {}
    for first, second, name in [(8, 8, "O-O"), (8, 1, "O-H"), (1, 1, "H-H")]:
        r, g = rdf(q[::stride], cell, z == first, z == second,
                   r_max=rmax, bins=bins)
        out[name] = {"r_A": r.tolist(), "g": g.tolist()}
    return out


def rdf_rmse(candidate, reference):
    result = {}
    for pair in candidate:
        r = np.asarray(candidate[pair]["r_A"])
        g = np.asarray(candidate[pair]["g"])
        rr = np.asarray(reference[pair]["r_A"])
        rg = np.asarray(reference[pair]["g"])
        mask = (r > 1.2) & (r <= r[-1])
        result[pair] = float(
            np.sqrt(np.mean((g[mask] - np.interp(r, rr, rg)[mask]) ** 2)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", nargs="+", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt-fs", type=float, default=5.0)
    parser.add_argument("--extra-dof", type=int, default=6,
                        help="DOF removed from 3N for the temperature definition")
    parser.add_argument("--thermalization-frames", type=int, default=4000)
    parser.add_argument("--rdf-rmax", type=float, default=6.2)
    parser.add_argument("--rdf-bins", type=int, default=155)
    parser.add_argument("--rdf-stride", type=int, default=20)
    parser.add_argument("--block-ps", type=float, default=50.0)
    parser.add_argument("--motion-stride", type=int, default=1)
    parser.add_argument("--msd-max-ps", type=float, default=0.0,
                        help="0 means use all available lags")
    parser.add_argument("--fit-intervals", default="50-400,100-400,200-400")
    parser.add_argument("--block-fit", default="5-40")
    parser.add_argument("--skip-block-rdf", action="store_true",
                        help="skip the per-block RDF (keeps block T/KE/geometry)")
    parser.add_argument("--skip-vacf", action="store_true",
                        help="skip full-trajectory VACF/VDOS (use vdos_windows.json)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="read only the first N frames (normal-state stats)")
    args = parser.parse_args()

    q, v, cell, z = read_trajectory(args.trajectory, args.max_frames)
    masses = np.where(z == 1, 1.008, 15.999)
    mol = infer_molecules(z)
    n = len(q)
    start = min(args.thermalization_frames, n - 1)
    qp, vp = q[start:], v[start:]

    # Temperature and exact molecular kinetic partition.
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    temperature = 2 * ke / ((3 * len(z) - args.extra_dof) * KB)
    motion_indices = np.arange(start, n, args.motion_stride)
    motion = motion_partition(q[motion_indices], v[motion_indices], cell, z, masses, mol)

    # Corrected RDF range.
    if args.reference is not None:
        rq = []
        for atoms in ase.io.iread(str(args.reference), index=":", format="extxyz"):
            rq.append(atoms.positions)
        rq = np.asarray(rq)
        rz = np.asarray(atoms.get_atomic_numbers())
        rc = np.asarray(atoms.cell)
        reference_rdf = rdf_block(rq, rc, rz, args.rdf_rmax, args.rdf_bins, 1)
    else:
        reference_rdf = None
    production_rdf = rdf_block(qp, cell, z, args.rdf_rmax, args.rdf_bins,
                               args.rdf_stride)
    full_rdf_rmse = (rdf_rmse(production_rdf, reference_rdf)
                     if reference_rdf is not None else None)

    # Oxygen MSD: unwrap each O atom in time.
    o = z == 8
    oxygen = unwrap_trajectory(q[:, o, :], cell)
    oxygen_msd = msd_3d(oxygen[start:])
    if args.msd_max_ps:
        max_lag = int(args.msd_max_ps * 1000 / args.dt_fs)
        oxygen_msd = oxygen_msd[:max_lag + 1]
    intervals = []
    for item in args.fit_intervals.split(","):
        a, b = item.split("-")
        intervals.append((float(a), float(b)))
    oxygen_fits = fit_diffusion(oxygen_msd, args.dt_fs, intervals)
    block_fit = tuple(float(x) for x in args.block_fit.split("-"))
    oxygen_blocks = block_diffusion(
        oxygen[start:], cell, args.dt_fs, args.block_ps, *block_fit)

    # Molecular COM MSD.
    com = molecule_com(q, masses, mol, cell)
    com_unwrapped = unwrap_trajectory(com, cell)
    com_msd = msd_3d(com_unwrapped[start:])
    if args.msd_max_ps:
        com_msd = com_msd[:max_lag + 1]
    com_fits = fit_diffusion(com_msd, args.dt_fs, intervals)
    com_blocks = block_diffusion(
        com_unwrapped[start:], cell, args.dt_fs, args.block_ps, *block_fit)

    # VDOS/VACF with one estimator for every model.
    if args.skip_vacf:
        vacf = None
        vdos = None
    else:
        vacf = velocity_autocorrelation_fft(vp)
        vdos = {}
        for name, mask in [("H", z == 1), ("O", z == 8)]:
            frequency, intensity = reference_vdos(vp[:, mask], args.dt_fs)
            vdos[name] = {"frequency_thz": frequency.tolist(),
                          "intensity": intensity.tolist()}

    # Block-resolved kinetic partition, temperature and RDF.
    block_frames = int(round(args.block_ps * 1000 / args.dt_fs))
    blocks = []
    for begin in range(start, n, block_frames):
        end = min(begin + block_frames, n)
        if end - begin < max(10, block_frames // 4):
            continue
        block = {
            "start_ps": float(begin * args.dt_fs / 1000),
            "stop_ps": float(end * args.dt_fs / 1000),
            "temperature_K": float(temperature[begin:end].mean()),
            "temperature_std_K": float(temperature[begin:end].std()),
        }
        motion_mask = (motion_indices >= begin) & (motion_indices < end)
        for key in ["translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"]:
            block[key] = float(np.mean(motion[key][motion_mask]))
        block["bond_length_A"] = float(np.mean(
            motion["bond_lengths_A"][motion_mask]))
        block["angle_deg"] = float(np.mean(
            motion["angles_deg"][motion_mask]))
        if not args.skip_block_rdf:
            block_rdf = rdf_block(q[begin:end], cell, z, args.rdf_rmax,
                                  args.rdf_bins, args.rdf_stride)
            if reference_rdf is not None:
                block["rdf_rmse"] = rdf_rmse(block_rdf, reference_rdf)
        blocks.append(block)

    result = {
        "trajectory": str(args.trajectory),
        "reference": str(args.reference) if args.reference else None,
        "reference_note": ("official endpoint snapshots, not a contiguous "
                           "trajectory; used for RDF only" if args.reference else None),
        "n_frames": int(n),
        "duration_ps": float((n - 1) * args.dt_fs / 1000),
        "thermalization_frames": int(start),
        "production_duration_ps": float((n - start - 1) * args.dt_fs / 1000),
        "temperature_K": {
            "production_mean": float(temperature[start:].mean()),
            "production_std": float(temperature[start:].std()),
            "production_min": float(temperature[start:].min()),
            "production_max": float(temperature[start:].max()),
            "series": temperature.tolist(),
        },
        "kinetic_partition_eV": {
            key: float(np.mean(value))
            for key, value in motion.items() if key.endswith("_eV")
        },
        "geometry": {
            "bond_length_A": {
                "mean": float(np.mean(motion["bond_lengths_A"])),
                "std": float(np.std(motion["bond_lengths_A"])),
            },
            "angle_deg": {
                "mean": float(np.mean(motion["angles_deg"])),
                "std": float(np.std(motion["angles_deg"])),
            },
        },
        "rdf": {
            "rmax_A": args.rdf_rmax,
            "production": production_rdf,
            "rmse": full_rdf_rmse,
        },
        "vacf": ({
            "lag_fs": (np.arange(len(vacf)) * args.dt_fs).tolist(),
            "value": vacf.tolist(),
        } if vacf is not None else None),
        "vdos": vdos,
        "oxygen_msd": {
            "time_ps": (np.arange(len(oxygen_msd)) * args.dt_fs / 1000).tolist(),
            "msd_A2": oxygen_msd.tolist(),
            "fits": oxygen_fits,
            "blocks": oxygen_blocks,
        },
        "com_msd": {
            "time_ps": (np.arange(len(com_msd)) * args.dt_fs / 1000).tolist(),
            "msd_A2": com_msd.tolist(),
            "fits": com_fits,
            "blocks": com_blocks,
        },
        "blocks": blocks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({
        "trajectory": str(args.trajectory),
        "duration_ps": result["duration_ps"],
        "temperature": {k: result["temperature_K"][k] for k in
                        ["production_mean", "production_std"]},
        "kinetic_partition_eV": result["kinetic_partition_eV"],
        "rdf_rmse": result["rdf"]["rmse"],
        "oxygen_fits": oxygen_fits,
        "com_fits": com_fits,
    }, indent=2))


if __name__ == "__main__":
    main()
