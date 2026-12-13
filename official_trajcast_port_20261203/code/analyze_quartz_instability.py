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


def mic_vector(vec, cell):
    return minimum_image(vec.reshape(-1, 3), cell).reshape(vec.shape)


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
        out.append(float(np.abs(phase.sum()) ** 2 /
                         max(1, species_mask.sum()) ** 2))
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
            frames.append((t_ps, atoms.positions.copy(),
                           atoms.get_atomic_numbers(),
                           atoms.arrays["velocities"].copy()))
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
    # Reciprocal vectors must satisfy g . a_j = 2 pi n_j.  With row-vector
    # cells this is g = 2 pi inv(cell) @ n (columns of inv(cell)), not
    # inv(cell).T @ n; the transposed form breaks translation invariance for
    # non-orthogonal cells and produced drift-correlated structure factors.
    rec = 2 * np.pi * np.linalg.inv(cell)
    # Strong allowed quartz reflections for this hexagonal cell.  The
    # previous (1,0,0)-type set is systematically absent for quartz and the
    # old normalization hid that.
    gvecs = [rec @ np.array(v, dtype=float) for v in
             [(0, 2, 0), (0, 2, 3), (3, 0, 0), (3, 0, 3), (3, 2, 0), (3, 2, 3)]]
    out = []
    masses = np.where(frames[0][2] == 14, 28.0855, 15.999)
    for t, q, _, vel in frames:
        com_v = float(np.linalg.norm(
            (masses[:, None] * vel).sum(0) / masses.sum()))
        d = mic_dists(q, cell)
        persistence = []
        angles = []
        for i, n0 in neigh0.items():
            still = [j for j in n0 if d[i, j] < 2.2]
            persistence.append(len(still) / 4.0)
            if len(still) == 4:
                a = mic_vector(frames[0][1][n0] - frames[0][1][i], cell)
                b = mic_vector(q[n0] - q[i], cell)
                a -= a.mean(0); b -= b.mean(0)
                angles.append(kabsch_angle(a, b))
        out.append({
            "time_ps": float(t),
            "com_velocity_A_per_fs": com_v,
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
