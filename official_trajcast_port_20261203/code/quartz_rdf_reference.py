"""Reference RDF and geometry for the official Quartz test ensemble."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from physics.metrics import minimum_image_displacements  # noqa: E402


def rdf_pairs(frames, cell, z, rmax, bins, pairs):
    edges = np.linspace(0.0, rmax, bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    volume = abs(np.linalg.det(cell))
    hist = {name: np.zeros(bins) for name, _, _ in pairs}
    for frame in frames:
        delta = minimum_image_displacements(frame, cell)
        for name, a, b in pairs:
            d = np.linalg.norm(delta[a][:, b], axis=-1)
            if name in ("O-O", "Si-Si"):
                d = d[np.triu_indices(d.shape[0], k=1)]
                factor = 2.0
                density = (int(b.sum()) - 1) / volume
            else:
                d = d.reshape(-1)
                factor = 1.0
                density = int(b.sum()) / volume
            hist[name] += np.histogram(d, bins=edges)[0] * factor
    out = {}
    for name, a, b in pairs:
        density = ((int(b.sum()) - (1 if name in ("O-O", "Si-Si") else 0))
                   / volume)
        norm = len(frames) * int(a.sum()) * density * shell
        out[name] = {"r_A": centers.tolist(),
                     "g": (hist[name] / np.maximum(norm, 1e-300)).tolist()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--rmax", type=float, default=4.2)
    p.add_argument("--bins", type=int, default=84)
    args = p.parse_args()
    frames = []
    for i, atoms in enumerate(ase.io.iread(str(args.input), index=":", format="extxyz")):
        if i % args.stride == 0:
            frames.append(np.asarray(atoms.positions, dtype=np.float64))
        if i == 0:
            z = np.asarray(atoms.get_atomic_numbers())
            cell = np.asarray(atoms.cell, dtype=np.float64)
    frames = np.asarray(frames)
    pairs = [("Si-O", z == 14, z == 8), ("O-O", z == 8, z == 8),
             ("Si-Si", z == 14, z == 14)]
    out = {"n_frames": int(len(frames)), "stride": args.stride,
           "rmax_A": args.rmax, "bins": args.bins,
           "cell": cell.tolist(), "rdf": rdf_pairs(frames, cell, z, args.rmax,
                                                   args.bins, pairs)}
    args.output.write_text(json.dumps(out) + "\n")
    print(json.dumps({k: len(v["g"]) for k, v in out["rdf"].items()}))


if __name__ == "__main__":
    main()
