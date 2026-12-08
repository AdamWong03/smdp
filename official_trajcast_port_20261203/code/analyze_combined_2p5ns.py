"""Combined 2.5 ns analysis across the continuous and restart segments.

Provenance (5 fs, 192 atoms, 64 water molecules):
  part1          frames 0..286355        1.431780 ns continuous
  continuation2  frame 0 duplicates part1 frame 286355; new frames 1..42546
  continuation4  frame 0 duplicates continuation2 frame 42546; new frames 1..171099

The first 10% of the paper roll-out (50,000 frames = 250 ps) is discarded as
equilibration.  Positions/velocities are strided to 50 fs for MSD/RDF/block
analysis; the exact 5 fs kinetic series is kept for temperature statistics.
"""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

from analysis_v2 import block_diffusion, fit_diffusion, molecule_com, msd_3d, unwrap_trajectory  # noqa: E402
from physics.metrics import (  # noqa: E402
    minimum_image_displacements, reference_vdos, velocity_autocorrelation_fft,
)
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


def rdf_block(q, cell, z, rmax, bins, stride):
    """All three water RDFs from one minimum-image pass per frame."""
    edges = np.linspace(0.0, rmax, bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    shell_volume = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    volume = abs(np.linalg.det(cell))
    pairs = [("O-O", z == 8, z == 8), ("O-H", z == 8, z == 1),
             ("H-H", z == 1, z == 1)]
    hist = {name: np.zeros(bins, dtype=np.float64) for name, _, _ in pairs}
    frames = q[::stride]
    for frame in frames:
        delta = minimum_image_displacements(frame, cell)
        for name, first, second in pairs:
            selected = np.linalg.norm(delta[first][:, second], axis=-1)
            if name in ("O-O", "H-H"):
                selected = selected[np.triu_indices(selected.shape[0], k=1)]
                pair_factor = 2.0
            else:
                selected = selected.reshape(-1)
                pair_factor = 1.0
            hist[name] += np.histogram(selected, bins=edges)[0] * pair_factor
    out = {}
    for name, first, second in pairs:
        n_first = int(first.sum())
        n_second = int(second.sum())
        density = (n_second - (1 if name in ("O-O", "H-H") else 0)) / volume
        norm = len(frames) * n_first * density * shell_volume
        out[name] = {"r_A": centers.tolist(),
                     "g": (hist[name] / np.maximum(norm, np.finfo(float).tiny)).tolist()}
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


def stream_files(paths, skip_first, stride):
    """Yield (global_index, atoms) with duplicate first frames removed."""
    g = 0
    for path in paths:
        for i, atoms in enumerate(ase.io.iread(str(path), index=":", format="extxyz")):
            if skip_first and i == 0:
                continue
            if g % stride == 0:
                yield g, atoms
            g += 1
    return g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part1", type=Path, required=True)
    parser.add_argument("--continuation2", type=Path, default=None)
    parser.add_argument("--continuation4", type=Path, default=None)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--equilibration-frames", type=int, default=50000)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--motion-stride", type=int, default=50)
    parser.add_argument("--rdf-stride", type=int, default=50)
    parser.add_argument("--block-ps", type=float, default=100.0)
    parser.add_argument("--vdos-window-frames", type=int, default=20000)
    args = parser.parse_args()

    paths = [args.part1]
    if args.continuation2 is not None:
        paths.append(args.continuation2)
    if args.continuation4 is not None:
        paths.append(args.continuation4)
    # Read the first frame once for cell/masses/species.
    first = ase.io.read(str(args.part1), index=0, format="extxyz")
    cell = np.asarray(first.cell, dtype=np.float64)
    z = np.asarray(first.get_atomic_numbers())
    masses = np.where(z == 1, 1.008, 15.999)
    mol = infer_molecules(z)
    n_atoms = len(z)
    dt_fs = 5.0
    stride_dt = dt_fs * args.stride

    qs, vs, gidx = [], [], []
    t_series = []
    file_ends = []
    g = 0
    raw_frames = 0
    for path_i, path in enumerate(paths):
        skip_first = path_i > 0
        for i, atoms in enumerate(ase.io.iread(str(path), index=":", format="extxyz")):
            raw_frames += 1
            if skip_first and i == 0:
                continue
            v = np.asarray(atoms.arrays["velocities"], dtype=np.float64)
            ke_frame = 0.5 * KINETIC_TO_EV * np.sum(masses[:, None] * v ** 2)
            t_series.append(2.0 * ke_frame / ((3 * n_atoms - 6) * KB))
            if g % args.stride == 0:
                qs.append(np.asarray(atoms.positions, dtype=np.float64))
                vs.append(v)
                gidx.append(g)
            g += 1
        file_ends.append(g)
    q = np.asarray(qs)
    v = np.asarray(vs)
    gidx = np.asarray(gidx)
    t_series = np.asarray(t_series)
    n_total = g
    start_g = args.equilibration_frames
    keep = gidx >= start_g
    qp, vp, gp = q[keep], v[keep], gidx[keep]
    t_prod = t_series[start_g:]

    result = {
        "files": [str(p) for p in paths],
        "stride_frames": args.stride,
        "stride_fs": stride_dt,
        "n_frames_including_duplicates": int(raw_frames),
        "n_unique_frames": int(n_total),
        "equilibration_frames": args.equilibration_frames,
        "equilibration_ps": args.equilibration_frames * dt_fs / 1000.0,
        "production_frames": int(len(qp)),
        "production_duration_ps": float((len(gp) - 1) * stride_dt / 1000.0),
        "restart_global_frames": [int(x) for x in file_ends[:-1]],
        "temperature_K_3Nminus6": {
            "mean": float(np.mean(t_prod)),
            "std": float(np.std(t_prod)),
            "min": float(np.min(t_prod)),
            "max": float(np.max(t_prod)),
        },
        "temperature_K_3Nminus3_reference": float(
            np.mean(t_prod) * (3 * n_atoms - 6) / (3 * n_atoms - 3)),
    }

    # Molecular kinetic partition on strided frames.
    ms = max(1, args.motion_stride)
    motion = motion_partition(qp[::ms], vp[::ms], cell, z, masses, mol)
    result["kinetic_partition_eV"] = {
        key: float(np.mean(val)) for key, val in motion.items() if key.endswith("_eV")
    }
    result["bond_length_A"] = {
        "mean": float(np.mean(motion["bond_lengths_A"])),
        "std": float(np.std(motion["bond_lengths_A"])),
    }
    result["angle_deg"] = {
        "mean": float(np.mean(motion["angles_deg"])),
        "std": float(np.std(motion["angles_deg"])),
    }

    # Reference RDF (official endpoint ensemble).
    rq = []
    for atoms in ase.io.iread(str(args.reference), index=":", format="extxyz"):
        rq.append(np.asarray(atoms.positions))
    rq = np.asarray(rq)
    rz = np.asarray(atoms.get_atomic_numbers())
    rc = np.asarray(atoms.cell)
    reference_rdf = rdf_block(rq, rc, rz, 6.2, 155, 1)
    production_rdf = rdf_block(qp, cell, z, 6.2, 155, args.rdf_stride)
    result["rdf"] = {
        "rmax_A": 6.2,
        "production": production_rdf,
        "rmse_vs_official_test_ensemble": rdf_rmse(production_rdf, reference_rdf),
    }

    # Corrected 3D MSD and COM MSD.
    o = z == 8
    oxygen = unwrap_trajectory(qp[:, o, :], cell)
    oxygen_msd = msd_3d(oxygen)
    com = molecule_com(qp, masses, mol, cell)
    com_msd = msd_3d(unwrap_trajectory(com, cell))
    intervals = [(1, 10), (2, 8), (50, 400), (100, 1000), (500, 2000), (1000, 2250)]
    for name, msd in [("oxygen_msd", oxygen_msd), ("com_msd", com_msd)]:
        result[name] = {
            "time_ps": (np.arange(len(msd)) * stride_dt / 1000.0).tolist(),
            "msd_A2": msd.tolist(),
            "fits": fit_diffusion(msd, stride_dt, intervals),
            "blocks": block_diffusion(
                oxygen if name == "oxygen_msd" else unwrap_trajectory(com, cell),
                cell, stride_dt, args.block_ps, 10, 90),
        }

    # 100 ps blocks, exact 5 fs temperature and 50 fs structure/motion.
    block_frames = int(round(args.block_ps * 1000.0 / stride_dt))
    motion_local = np.arange(0, len(qp), ms)
    motion_global = gp[motion_local]
    blocks = []
    for begin_g in range(start_g, n_total, block_frames * args.stride):
        end_g = min(begin_g + block_frames * args.stride, n_total)
        sel = (gp >= begin_g) & (gp < end_g)
        sel_m = (motion_global >= begin_g) & (motion_global < end_g)
        if sel.sum() < 10 or sel_m.sum() == 0:
            continue
        block = {
            "start_ps": float(begin_g * dt_fs / 1000.0),
            "stop_ps": float(end_g * dt_fs / 1000.0),
            "temperature_K": float(np.mean(t_series[begin_g:end_g])),
            "temperature_std_K": float(np.std(t_series[begin_g:end_g])),
        }
        for key in ["translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"]:
            block[key] = float(np.mean(motion[key][sel_m]))
        block["rdf_rmse_vs_official_test_ensemble"] = rdf_rmse(
            rdf_block(qp[sel], cell, z, 6.2, 155, 50),
            reference_rdf)
        blocks.append(block)
    result["blocks"] = blocks

    # VDOS from a contiguous 5 fs window of the continuous part only.
    vdos_v = []
    for i, atoms in enumerate(ase.io.iread(str(args.part1), index=":", format="extxyz")):
        if args.equilibration_frames <= i < args.equilibration_frames + args.vdos_window_frames:
            vdos_v.append(np.asarray(atoms.arrays["velocities"], dtype=np.float64))
        if i >= args.equilibration_frames + args.vdos_window_frames:
            break
    vdos_v = np.asarray(vdos_v)
    vacf = velocity_autocorrelation_fft(vdos_v)
    vdos = {}
    for name, mask in [("H", z == 1), ("O", z == 8)]:
        frequency, intensity = reference_vdos(vdos_v[:, mask], dt_fs)
        vdos[name] = {"frequency_thz": frequency.tolist(),
                      "intensity": intensity.tolist()}
    result["vacf"] = {"lag_fs": (np.arange(len(vacf)) * dt_fs).tolist(),
                      "value": vacf.tolist()}
    result["vdos"] = vdos
    result["vdos_window_frames"] = int(len(vdos_v))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({
        "n_frames": n_total,
        "production_ps": result["production_duration_ps"],
        "temperature_K": result["temperature_K_3Nminus6"],
        "kinetic_partition_eV": result["kinetic_partition_eV"],
        "rdf_rmse": result["rdf"]["rmse_vs_official_test_ensemble"],
        "oxygen_fits": result["oxygen_msd"]["fits"],
        "com_fits": result["com_msd"]["fits"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
