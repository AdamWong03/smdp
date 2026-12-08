"""Physical analysis for Quartz rollouts (RDF, MSD, VDOS, stability)."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analysis_v2 import msd_3d, unwrap_trajectory  # noqa: E402
from physics.metrics import minimum_image_displacements, reference_vdos  # noqa: E402

KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427


def rdf_pairs(frames, cell, z, rmax, bins, pairs, stride=1):
    edges = np.linspace(0.0, rmax, bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    volume = abs(np.linalg.det(cell))
    hist = {name: np.zeros(bins) for name, _, _ in pairs}
    frames = frames[::stride]
    for frame in frames:
        delta = minimum_image_displacements(frame, cell)
        for name, a, b in pairs:
            d = np.linalg.norm(delta[a][:, b], axis=-1)
            if name in ("O-O", "Si-Si"):
                d = d[np.triu_indices(d.shape[0], k=1)]
                factor = 2.0
            else:
                d = d.reshape(-1)
                factor = 1.0
            hist[name] += np.histogram(d, bins=edges)[0] * factor
    out = {}
    for name, a, b in pairs:
        density = ((int(b.sum()) - (1 if name in ("O-O", "Si-Si") else 0))
                   / volume)
        norm = len(frames) * int(a.sum()) * density * shell
        out[name] = {"r_A": centers.tolist(),
                     "g": (hist[name] / np.maximum(norm, 1e-300)).tolist()}
    return out


def rdf_rmse(candidate, reference):
    out = {}
    for name in candidate:
        r = np.asarray(candidate[name]["r_A"])
        g = np.asarray(candidate[name]["g"])
        rr = np.asarray(reference[name]["r_A"])
        rg = np.asarray(reference[name]["g"])
        mask = (r >= 1.2) & (r <= r[-1])
        out[name] = float(np.sqrt(np.mean((g[mask] - np.interp(r, rr, rg)[mask]) ** 2)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--reference-rdf", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dt-fs", type=float, default=30.0)
    p.add_argument("--thermalization-frames", type=int, default=5000)
    p.add_argument("--rmax", type=float, default=4.2)
    p.add_argument("--bins", type=int, default=84)
    p.add_argument("--block-ps", type=float, default=1000.0)
    p.add_argument("--vdos-window-frames", type=int, default=4096)
    args = p.parse_args()

    q, v = [], []
    for atoms in ase.io.iread(str(args.trajectory), index=":", format="extxyz"):
        q.append(np.asarray(atoms.positions, dtype=np.float64))
        v.append(np.asarray(atoms.arrays["velocities"], dtype=np.float64))
    q = np.asarray(q); v = np.asarray(v)
    z = np.asarray(atoms.get_atomic_numbers())
    cell = np.asarray(atoms.cell, dtype=np.float64)
    masses = atoms.get_masses()
    n = len(q)
    start = min(args.thermalization_frames, n - 1)
    qp, vp = q[start:], v[start:]
    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    temperature = 2.0 * ke / ((3 * len(z) - 3) * KB)

    ref = json.loads(args.reference_rdf.read_text())["rdf"]
    pairs = [("Si-O", z == 14, z == 8), ("O-O", z == 8, z == 8),
             ("Si-Si", z == 14, z == 14)]
    production_rdf = rdf_pairs(qp, cell, z, args.rmax, args.bins, pairs,
                               stride=max(1, len(qp) // 500))
    result = {
        "trajectory": str(args.trajectory),
        "n_frames": int(n),
        "duration_ps": float((n - 1) * args.dt_fs / 1000.0),
        "thermalization_frames": int(start),
        "temperature_K": {
            "mean": float(temperature[start:].mean()),
            "std": float(temperature[start:].std()),
            "min": float(temperature[start:].min()),
            "max": float(temperature[start:].max()),
        },
        "rdf": {
            "rmax_A": args.rmax,
            "production": production_rdf,
            "rmse_vs_reference": rdf_rmse(production_rdf, ref),
        },
    }

    # Species MSD (solid plateau) and total MSD.
    for name, mask in [("all", np.ones(len(z), bool)), ("O", z == 8), ("Si", z == 14)]:
        unwrapped = unwrap_trajectory(qp[:, mask, :], cell)
        msd = msd_3d(unwrapped)
        result[f"msd_{name}"] = {
            "time_ps": (np.arange(len(msd)) * args.dt_fs / 1000.0).tolist(),
            "msd_A2": msd.tolist(),
        }

    # VDOS from one contiguous production window at native sampling.
    w0 = start
    w1 = min(n, w0 + args.vdos_window_frames)
    window_v = v[w0:w1]
    vdos = {}
    for name, mask in [("Si", z == 14), ("O", z == 8)]:
        freq, intensity = reference_vdos(window_v[:, mask], args.dt_fs)
        vdos[name] = {"frequency_thz": freq.tolist(),
                      "intensity": intensity.tolist()}
    result["vdos"] = vdos
    result["vdos_window_frames"] = int(w1 - w0)

    # 1 ns blocks: T and RDF.
    block_frames = int(round(args.block_ps * 1000.0 / args.dt_fs))
    blocks = []
    for begin in range(start, n, block_frames):
        end = min(begin + block_frames, n)
        if end - begin < max(10, block_frames // 4):
            continue
        block_rdf = rdf_pairs(q[begin:end], cell, z, args.rmax, args.bins,
                              pairs, stride=max(1, (end - begin) // 200))
        blocks.append({
            "start_ps": float(begin * args.dt_fs / 1000.0),
            "stop_ps": float(end * args.dt_fs / 1000.0),
            "temperature_K": float(temperature[begin:end].mean()),
            "temperature_std_K": float(temperature[begin:end].std()),
            "rdf_rmse": rdf_rmse(block_rdf, ref),
        })
    result["blocks"] = blocks
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({"n": n, "T": result["temperature_K"],
                      "rdf_rmse": result["rdf"]["rmse_vs_reference"]}, indent=2))


if __name__ == "__main__":
    main()
