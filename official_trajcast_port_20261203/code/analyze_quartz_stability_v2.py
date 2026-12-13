"""Corrected Quartz stability audit (COM-drift aware).

Two analysis bugs in the Round-3/4 instability script are fixed here:

1. reciprocal vectors for the non-orthogonal hexagonal cell must be
   ``g = 2*pi*inv(cell) @ n``; the transposed construction did not satisfy
   ``g . a_j = 2*pi*n_j`` and made the structure factor depend on the
   (wrapped) absolute position.
2. tetrahedral Kabsch vectors must use minimum-image displacements; otherwise
   a rigid COM drift wraps the vectors and reports spurious 100 deg rotations.

The audit therefore separates:
* internal structure (COM-subtracted MSD, MIC tetrahedral rotation, Si
  structure factor on strong allowed reflections, neighbor persistence);
* total linear momentum (COM velocity), which is a physical conservation
  defect, not a structural collapse.
"""

import argparse
import json
from pathlib import Path

import ase.io
import numpy as np

from analysis_v2 import minimum_image, unwrap_trajectory
from analyze_quartz_instability import kabsch_angle

REFLECTIONS = [(0, 2, 0), (0, 2, 3), (3, 0, 0),
               (3, 0, 3), (3, 2, 0), (3, 2, 3)]
MASS_SI, MASS_O = 28.0855, 15.999
KB = 8.617333262e-5
KINETIC_TO_EV = 103.6427


def tetra_rotation(q_ref, q, z, cell):
    si = np.where(z == 14)[0]
    ox = np.where(z == 8)[0]
    angles = []
    persistence = []
    for i in si:
        d = np.linalg.norm(
            minimum_image(q[ox] - q[i], cell), axis=1)
        keep = d < 2.2
        persistence.append(keep.sum() / 4.0)
        if keep.sum() != 4:
            continue
        n0_idx = np.argsort(d)[:4]
        n0 = ox[n0_idx]
        a = minimum_image(q_ref[n0] - q_ref[i], cell)
        b = minimum_image(q[n0] - q[i], cell)
        a = a - a.mean(0)
        b = b - b.mean(0)
        angles.append(kabsch_angle(a, b))
    return (float(np.mean(angles)) if angles else None,
            float(np.mean(persistence)),
            float(np.mean(np.asarray(persistence) == 1.0)))


def structure_factor_si(q, z, cell):
    si = z == 14
    b = np.linalg.inv(cell)
    vals = []
    for n in REFLECTIONS:
        g = 2 * np.pi * (b @ np.array(n, dtype=float))
        phase = np.exp(1j * (q[si] @ g))
        vals.append(float(np.abs(phase.sum()) ** 2 / si.sum() ** 2))
    return float(np.mean(vals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--dt-fs", type=float, default=30.0)
    p.add_argument("--equilibration-ps", type=float, default=100.0)
    p.add_argument("--metric-times-ns", default="0,0.5,1.0")
    p.add_argument("--msd-fit-ps", default="100-1000")
    args = p.parse_args()

    frames = []
    for atoms in ase.io.iread(str(args.trajectory), index=f"::{args.stride}",
                               format="extxyz"):
        frames.append((atoms.positions.astype(np.float64),
                       atoms.arrays["velocities"].astype(np.float64)))
    q = np.asarray([f[0] for f in frames])
    v = np.asarray([f[1] for f in frames])
    sample = ase.io.read(str(args.trajectory), index=0, format="extxyz")
    z = sample.get_atomic_numbers()
    cell = np.asarray(sample.cell)
    masses = np.where(z == 14, MASS_SI, MASS_O)
    mtot = masses.sum()
    dt_ps = args.stride * args.dt_fs / 1000.0
    time_ps = np.arange(len(q)) * dt_ps

    u = unwrap_trajectory(q, cell)
    com = (masses[None, :, None] * u).sum(1) / mtot
    internal = u - com[:, None, :]
    com_v = (masses[None, :, None] * v).sum(1) / mtot

    start = int(np.searchsorted(time_ps, args.equilibration_ps))
    start = min(start, len(q) - 2)
    d = internal[start:] - internal[start]
    msd = np.mean(np.sum(d ** 2, axis=2), axis=1)
    t_prod = time_ps[start:] - time_ps[start]
    a, b = (float(x) for x in args.msd_fit_ps.split("-"))
    mask = (t_prod >= a) & (t_prod <= b)
    slope = float(np.polyfit(t_prod[mask], msd[mask], 1)[0]) if mask.sum() > 3 else None
    d_internal = slope / 6.0 if slope is not None else None

    metric_frames = []
    targets = [float(x) * 1000.0 for x in args.metric_times_ns.split(",")]
    for target in targets:
        idx = int(np.argmin(np.abs(time_ps - target)))
        rot, persistence, intact = tetra_rotation(internal[0], internal[idx], z, cell)
        metric_frames.append({
            "time_ps": float(time_ps[idx]),
            "tetrahedral_rotation_deg_mean": rot,
            "neighbor_persistence": persistence,
            "frac_tetrahedra_intact": intact,
            "structure_factor_Si": structure_factor_si(internal[idx], z, cell),
            "com_velocity_A_per_fs": float(np.linalg.norm(com_v[idx])),
            "internal_msd_A2": float(np.mean(np.sum(
                (internal[idx] - internal[start]) ** 2, axis=1))),
        })

    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    temperature = 2 * ke / ((3 * len(z) - 3) * KB)
    result = {
        "trajectory": str(args.trajectory),
        "n_frames": int(len(q)),
        "stride": args.stride,
        "duration_ps": float(time_ps[-1]),
        "equilibration_ps": float(time_ps[start]),
        "temperature_K": {"mean": float(temperature.mean()),
                          "std": float(temperature.std())},
        "internal_msd": {
            "fit_ps": [a, b],
            "D_A2_per_ps": d_internal,
            "msd_end_A2": float(msd[-1]),
            "max_A2": float(msd.max()),
        },
        "com_velocity": {
            "mean_A_per_fs": float(np.linalg.norm(com_v, axis=1).mean()),
            "max_A_per_fs": float(np.linalg.norm(com_v, axis=1).max()),
            "end_A_per_fs": float(np.linalg.norm(com_v[-1])),
        },
        "metrics": metric_frames,
        "max_tetrahedral_rotation_deg": float(max(
            m["tetrahedral_rotation_deg_mean"] for m in metric_frames
            if m["tetrahedral_rotation_deg_mean"] is not None)),
        "min_structure_factor_Si": float(min(
            m["structure_factor_Si"] for m in metric_frames)),
        "min_neighbor_persistence": float(min(
            m["neighbor_persistence"] for m in metric_frames)),
        "max_com_velocity_A_per_fs": float(
            max(m["com_velocity_A_per_fs"] for m in metric_frames)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["duration_ps", "temperature_K", "internal_msd",
                       "com_velocity", "max_tetrahedral_rotation_deg",
                       "min_structure_factor_Si", "min_neighbor_persistence"]},
                     indent=2))


if __name__ == "__main__":
    main()
