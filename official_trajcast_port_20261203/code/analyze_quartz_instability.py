"""Quartz instability diagnostics: neighbor persistence, tetrahedral orientation and structure factor."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_v2 import minimum_image, unwrap_trajectory  # noqa: E402


def mic_dists(pos, cell):
    d = pos[:, None, :] - pos[None, :, :]
    return np.linalg.norm(minimum_image(d.reshape(-1, 3), cell).reshape(d.shape), axis=-1)


def kabsch_angle(a, b):
    # a,b: [n,3] centered vectors; rotation angle of best alignment
    h = a.T @ b
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    c = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def structure_factor(pos, cell, species_mask, gvecs):
    out = []
    for g in gvecs:
        phase = np.exp(1j * (pos[species_mask] @ g))
        out.append(float(np.abs(phase.sum()) ** 2 / max(1, species_mask.sum())))
    return float(np.mean(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=100)
    p.add_argument("--times-ns", default="0,5,8.5,8.7,8.9,9,12,15")
    p.add_argument("--start-ps", type=float, default=0.0)
    args = p.parse_args()
    want = [float(x) * 1000.0 for x in args.times_ns.split(",")]
    frames = []
    for i, atoms in enumerate(ase.io.iread(str(args.trajectory), index="::%d" % args.stride,
                                           format="extxyz")):
        t_ps = args.start_ps + i * args.stride * 30.0 / 1000.0
        if any(abs(t_ps - w) <= args.stride * 30.0 / 1000.0 for w in want):
            frames.append((t_ps, atoms.positions.copy(), atoms.get_atomic_numbers()))
        if t_ps > max(want):
            break
    z = frames[0][2]
    cell = np.asarray(ase.io.read(str(args.trajectory), index=0, format="extxyz").cell)
    si = z == 14
    ox = z == 8
    # initial Si-O neighbor identities within 2.2 A
    d0 = mic_dists(frames[0][1], cell)
    neigh0 = {}
    for i in np.where(si)[0]:
        idx = np.where((d0[i] < 2.2) & ox)[0]
        neigh0[i] = sorted(idx.tolist(), key=lambda j: d0[i, j])

    # low-order reciprocal vectors
    rec = 2 * np.pi * np.linalg.inv(cell).T
    gvecs = [rec @ np.array(v, dtype=float) for v in
             [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1),
              (0, 1, 1), (1, -1, 0), (2, 0, 0)]]
    out = []
    for t, q, _ in frames:
        d = mic_dists(q, cell)
        persistence = []
        angles = []
        for i, n0 in neigh0.items():
            still = [j for j in n0 if d[i, j] < 2.2]
            persistence.append(len(still) / 4.0)
            if len(still) == 4:
                a = frames[0][1][n0] - frames[0][1][i]
                b = q[n0] - q[i]
                a -= a.mean(0); b -= b.mean(0)
                angles.append(kabsch_angle(a, b))
        out.append({
            "time_ps": float(t),
            "neighbor_persistence": float(np.mean(persistence)),
            "frac_tetrahedra_intact": float(np.mean(np.array(persistence) == 1.0)),
            "tetrahedral_rotation_deg_mean": float(np.mean(angles)) if angles else None,
            "tetrahedral_rotation_deg_std": float(np.std(angles)) if angles else None,
            "structure_factor_Si": structure_factor(q, cell, si, gvecs),
            "structure_factor_O": structure_factor(q, cell, ox, gvecs),
            "structure_factor_all": structure_factor(q, cell, np.ones(len(z), bool), gvecs),
        })
    args.output.write_text(json.dumps({"trajectory": str(args.trajectory),
                                       "stride": args.stride,
                                       "frames": out}, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
