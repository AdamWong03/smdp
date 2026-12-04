"""Analyze an official TrajCast Water rollout: temperature, RDF, kinetic partition,
VACF/VDOS and short-time diffusion.  Reference snapshots are official test extxyz
frames; they are independent, so only ensemble RDF/kinetic statistics are used.
"""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from physics.metrics import rdf, vdos, velocity_autocorrelation_fft  # noqa: E402
from physics.units import KB_EV_PER_K, KINETIC_TO_EV  # noqa: E402
from physics.water_motion import motion_partition  # noqa: E402

MOLECULE_IDS = np.repeat(np.arange(64), 3)


def read_extxyz(path, limit=0, stride=1):
    positions, velocities, cells, numbers = [], [], [], None
    for i, atoms in enumerate(ase.io.iread(str(path), index=":", format="extxyz")):
        if i % stride:
            continue
        positions.append(atoms.positions.copy())
        velocities.append(atoms.arrays["velocities"].copy())
        cells.append(np.asarray(atoms.cell))
        if numbers is None:
            numbers = atoms.get_atomic_numbers()
        if limit and len(positions) >= limit:
            break
    return (np.asarray(positions), np.asarray(velocities), np.asarray(cells),
            np.asarray(numbers))


def kinetic_partition(positions, velocities, cell, numbers, masses):
    return motion_partition(positions, velocities, cell, numbers, masses, MOLECULE_IDS)


def temperature(velocities, masses, removed=6):
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * velocities ** 2, axis=(1, 2))
    return 2.0 * ke / ((3 * len(masses) - removed) * KB_EV_PER_K)


def com_trajectory(positions, cell, masses):
    """Molecular centre-of-mass trajectory, unwrapped by minimum image steps."""
    com = np.zeros((positions.shape[0], 64, 3), dtype=np.float64)
    for frame, q in enumerate(positions):
        for mol in range(64):
            ids = MOLECULE_IDS == mol
            com[frame, mol] = np.average(q[ids], axis=0, weights=masses[ids])
    inverse = np.linalg.inv(cell)
    unwrapped = np.empty_like(com)
    unwrapped[0] = com[0]
    for frame in range(1, len(com)):
        step = com[frame] - com[frame - 1]
        fractional = step @ inverse
        fractional -= np.rint(fractional)
        unwrapped[frame] = unwrapped[frame - 1] + fractional @ cell
    return com, unwrapped


def msd_curve(unwrapped, max_lag):
    n = len(unwrapped)
    max_lag = min(max_lag, n - 1)
    msd = np.empty(max_lag + 1, dtype=np.float64)
    for lag in range(max_lag + 1):
        delta = unwrapped[lag:] - unwrapped[: n - lag]
        msd[lag] = np.mean(np.sum(delta ** 2, axis=-1))
    return msd


def fit_diffusion(msd, dt_fs, start_ps=2.0, stop_ps=None):
    time_ps = np.arange(len(msd)) * dt_fs / 1000.0
    if stop_ps is None:
        stop_ps = time_ps[-1]
    mask = (time_ps >= start_ps) & (time_ps <= stop_ps)
    if mask.sum() < 4:
        return None
    slope, intercept = np.polyfit(time_ps[mask], msd[mask], 1)
    # MSD = 6 D t, with D in A^2/ps when t is ps.
    return {
        "D_A2_per_ps": float(slope / 6.0),
        "slope_A2_per_ps": float(slope),
        "intercept_A2": float(intercept),
        "fit_start_ps": float(time_ps[mask][0]),
        "fit_stop_ps": float(time_ps[mask][-1]),
        "n_points": int(mask.sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=None,
                        help="official test extxyz (independent snapshots)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt-fs", type=float, default=5.0)
    parser.add_argument("--thermalization-frames", type=int, default=200,
                        help="frames dropped from production averages")
    parser.add_argument("--rdf-stride", type=int, default=5)
    parser.add_argument("--reference-stride", type=int, default=5)
    parser.add_argument("--reference-limit", type=int, default=0)
    parser.add_argument("--rdf-rmax", type=float, default=8.0)
    parser.add_argument("--rdf-bins", type=int, default=200)
    parser.add_argument("--msd-max-ps", type=float, default=10.0)
    args = parser.parse_args()

    q, v, cells, z = read_extxyz(args.trajectory)
    cell = cells[0]
    assert np.allclose(cells, cell), "non-constant cell not supported"
    masses = np.where(z == 1, 1.008, 15.999)
    temperature_series = temperature(v, masses)

    production = slice(args.thermalization_frames, None)
    qp, vp = q[production], v[production]
    motion = kinetic_partition(qp, vp, cell, z, masses)

    # RDF, production frames only, subsampled.
    rdf_out = {}
    for first, second, name in [(8, 8, "O-O"), (8, 1, "O-H"), (1, 1, "H-H")]:
        r, g = rdf(qp[:: args.rdf_stride], cell,
                   z == first, z == second,
                   r_max=args.rdf_rmax, bins=args.rdf_bins)
        rdf_out[name] = {"r_A": r.tolist(), "g": g.tolist()}

    # VACF/VDOS from the production segment (uniform 5 fs sampling).
    vacf = velocity_autocorrelation_fft(vp)
    vacf_freq, vacf_spectrum = vdos(vp, args.dt_fs)
    species_vdos = {}
    for name, mask in [("H", z == 1), ("O", z == 8)]:
        freq, intensity = vdos(vp[:, mask], args.dt_fs)
        species_vdos[name] = {"frequency_thz": freq.tolist(), "intensity": intensity.tolist()}

    com, unwrapped = com_trajectory(q, cell, masses)
    max_lag = min(int(args.msd_max_ps * 1000 / args.dt_fs), len(com) - 1)
    msd = msd_curve(unwrapped, max_lag)
    diffusion = fit_diffusion(msd, args.dt_fs, start_ps=min(2.0, args.msd_max_ps * 0.2),
                              stop_ps=args.msd_max_ps)

    reference = None
    if args.reference is not None:
        rq, rv, rcells, rz = read_extxyz(args.reference, limit=args.reference_limit, stride=args.reference_stride)
        rmasses = np.where(rz == 1, 1.008, 15.999)
        rt = temperature(rv, rmasses)
        rmotion = kinetic_partition(rq, rv, rcells[0], rz, rmasses)
        rrdf = {}
        for first, second, name in [(8, 8, "O-O"), (8, 1, "O-H"), (1, 1, "H-H")]:
            r, g = rdf(rq, rcells[0], rz == first, rz == second,
                       r_max=args.rdf_rmax, bins=args.rdf_bins)
            rrdf[name] = {"r_A": r.tolist(), "g": g.tolist()}
        reference = {
            "n_frames": int(len(rq)),
            "temperature_K": {
                "mean": float(rt.mean()), "std": float(rt.std()),
                "min": float(rt.min()), "max": float(rt.max()),
            },
            "kinetic_partition_eV": {
                key: float(np.mean(value)) for key, value in rmotion.items()
                if key.endswith("_eV")
            },
            "rdf": rrdf,
        }

    result = {
        "trajectory": str(args.trajectory),
        "n_frames": int(len(q)),
        "duration_ps": float((len(q) - 1) * args.dt_fs / 1000.0),
        "thermalization_frames": args.thermalization_frames,
        "production_frames": int(len(qp)),
        "dt_fs": args.dt_fs,
        "temperature_K": {
            "all_mean": float(temperature_series.mean()),
            "all_std": float(temperature_series.std()),
            "production_mean": float(temperature_series[production].mean()),
            "production_std": float(temperature_series[production].std()),
            "production_min": float(temperature_series[production].min()),
            "production_max": float(temperature_series[production].max()),
            "series": temperature_series.tolist(),
        },
        "kinetic_partition_eV": {
            key: float(np.mean(value)) for key, value in motion.items()
            if key.endswith("_eV")
        },
        "geometry": {
            "bond_lengths_A": {
                "mean": float(np.mean(motion["bond_lengths_A"])),
                "std": float(np.std(motion["bond_lengths_A"])),
            },
            "angles_deg": {
                "mean": float(np.mean(motion["angles_deg"])),
                "std": float(np.std(motion["angles_deg"])),
            },
        },
        "rdf": rdf_out,
        "vacf": {
            "lag_fs": (np.arange(len(vacf)) * args.dt_fs).tolist(),
            "value": vacf.tolist(),
            "frequency_thz": vacf_freq.tolist(),
            "spectrum": vacf_spectrum.tolist(),
        },
        "vdos_species": species_vdos,
        "diffusion": {
            "msd_A2": msd.tolist(),
            "time_ps": (np.arange(len(msd)) * args.dt_fs / 1000.0).tolist(),
            "fit": diffusion,
            "caveat": "10 ps is short for a converged water diffusion coefficient; report as a screen only.",
        },
        "reference": reference,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["trajectory", "duration_ps", "temperature_K",
                       "kinetic_partition_eV", "geometry", "diffusion"]}, indent=2))


if __name__ == "__main__":
    main()
